"""Do Mottled's exported states equal circuit-tracer's own, hook for hook?

Two independent paths over one prompt, run as separate processes so the
peak memory is one model at a time (Qwen-3 0.6B in float32 on CPU):

  ct       circuit-tracer ReplacementModel (TransformerLens backend, the
           library default) + the published transcoders -> run_with_cache,
           and the token ids circuit-tracer itself chose
  mottled  HF transformers + Mottled forward hooks (capture.py)
           -> trajectory .mtj (statefile) -> ctexport.export -> hook arrays
  xfer     circuit-tracer's transcoders encode Mottled's states, and a
           splice writes Mottled's resid_post into circuit-tracer's pass
  compare  per-layer max-abs / relative error at every shared hook, the
           transcoder activations each path's states produce, and a splice:
           write Mottled's resid_post into circuit-tracer's forward and
           compare the logits it produces to circuit-tracer's own.

Nothing here is synthetic: every number is from the two real passes. The
token ids both paths run on are circuit-tracer's (`ensure_tokenized`, which
prepends a special token Mottled's default capture does not), and the
mismatch a default capture would have is measured and reported too.

    python scripts/ct_agreement.py --out /tmp/ct  # all three stages
    python scripts/ct_agreement.py --out /tmp/ct --stage compare

Needs: torch, transformers, circuit-tracer (pip install -e circuit-tracer),
~1.5 GB model + ~19 GB transcoders from the HF hub (encoders are read
lazily, one layer at a time).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = "Qwen/Qwen3-0.6B"
TRANSCODERS = "mwhanna/qwen3-0.6b-transcoders-lowl0"
PROMPT = "Fact: the capital of the state containing Dallas is"
TOL_ABS = 1e-3     # float32, two different attention/matmul implementations
TOL_REL = 1e-4     # max|a-b| / max|b| per layer


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def ct_token_ids(tokenizer, prompt, model_name):
    """circuit-tracer's own tokenisation (its ensure_tokenized, called on a
    stand-in self) without loading its model."""
    import torch
    from circuit_tracer.replacement_model.replacement_model_transformerlens import (
        TransformerLensReplacementModel as RM)
    stub = SimpleNamespace(tokenizer=tokenizer,
                           cfg=SimpleNamespace(device=torch.device("cpu"),
                                               model_name=model_name))
    return RM.ensure_tokenized(stub, prompt).tolist()


# ----------------------------------------------------------------- stage 1
def stage_mottled(out: Path, args):
    import torch

    import ctexport
    import statefile
    from capture import capture, load_model

    torch.set_grad_enabled(False)
    log(f"mottled: loading {args.model} float32 (HF transformers)")
    model, tok = load_model(args.model, device="cpu", dtype="float32")
    # circuit-tracer's ids, as its own model tokenised them (stage ct ran
    # first). Re-deriving them here with ensure_tokenized on the HF tokenizer
    # is NOT equivalent: TransformerLens configures its tokenizer's special
    # tokens differently, so the prepended token differs (measured; see
    # the report's "stub_ids").
    ids = json.loads((out / "ct_meta.json").read_text())["token_ids"]
    stub_ids = ct_token_ids(tok, args.prompt, args.model)
    default_ids = tok(args.prompt, return_tensors="pt")["input_ids"][0].tolist()

    traj = capture(model, args.prompt, tokenizer=tok, capture_components=True,
                   input_ids=torch.tensor([ids]), keep_logits=False)
    statefile.save(traj, out / "mottled.mtj", include_embeddings=False)
    # default tokenisation too: what `mottled capture` writes with no flags
    traj_d = capture(model, args.prompt, tokenizer=tok, capture_components=False,
                     keep_logits=False)
    statefile.save(traj_d, out / "mottled_default.mtj", include_embeddings=False)

    exp = ctexport.export(out / "mottled.mtj")     # read back from the file
    hooks = dict(exp.hooks)
    # the Qwen-3 transcoders read mlp.hook_in = RMSNorm(resid_mid): derived
    # here, with the model's own post_attention_layernorm, and labelled so
    blocks = model.model.layers
    for l in range(exp.n_layers):
        mid = torch.from_numpy(hooks[f"blocks.{l}.hook_resid_mid"])[None]
        hooks[f"blocks.{l}.mlp.hook_in"] = blocks[l].post_attention_layernorm(mid)[0].numpy()
    np.savez(out / "mottled_hooks.npz", **hooks)
    meta = exp.metadata()
    meta["derived_here"] = ["blocks.*.mlp.hook_in = HF post_attention_layernorm"
                            "(exported hook_resid_mid)"]
    meta["default_capture_token_ids"] = default_ids
    meta["stub_ids"] = stub_ids
    meta["transformers"] = __import__("transformers").__version__
    meta["torch"] = torch.__version__
    (out / "mottled_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"mottled: {exp.n_layers} blocks, T={exp.n_tokens}, ids={ids}")


# ----------------------------------------------------------------- stage 2
def stage_ct(out: Path, args):
    import torch

    from circuit_tracer import ReplacementModel

    torch.set_grad_enabled(False)
    log(f"ct: ReplacementModel.from_pretrained({args.model}, {args.transcoders}, "
        "backend=transformerlens, float32, lazy encoder+decoder)")
    rm = ReplacementModel.from_pretrained(args.model, args.transcoders,
                                          backend="transformerlens", device="cpu",
                                          dtype=torch.float32, lazy_encoder=True,
                                          lazy_decoder=True)
    ids = rm.ensure_tokenized(args.prompt)
    names = []
    for l in range(rm.cfg.n_layers):
        names += [f"blocks.{l}.{h}" for h in
                  ("hook_resid_pre", "hook_resid_mid", "hook_resid_post",
                   "hook_attn_out", "hook_mlp_out", "mlp.hook_in", "mlp.hook_out")]
    logits, cache = rm.run_with_cache(ids[None], names_filter=lambda n: n in names)
    hooks = {n: cache[n][0].float().cpu().numpy() for n in names if n in cache}
    np.savez(out / "ct_hooks.npz", **hooks)
    np.save(out / "ct_logits.npy", logits[0].float().cpu().numpy())

    # transcoder activations on circuit-tracer's own states (its public API)
    _, acts = rm.get_activations(ids)
    np.save(out / "ct_acts_dense_shape.npy", np.array(acts.shape))
    torch.save(acts.to_sparse(), out / "ct_acts.pt")

    k = rm.cfg.n_layers // 2

    meta = {"token_ids": ids.tolist(), "n_layers": rm.cfg.n_layers,
            "d_model": rm.cfg.d_model, "model_name": rm.cfg.model_name,
            "feature_input_hook": rm.feature_input_hook,
            "feature_output_hook": rm.original_feature_output_hook,
            "scan": rm.scan_name if isinstance(rm.scan_name, str) else str(rm.scan_name),
            "zero_positions": str(rm.zero_positions), "splice_layer": k,
            "dtype": str(rm.cfg.dtype),
            "tokenizer_special_ids": {"bos": rm.tokenizer.bos_token_id,
                                      "pad": rm.tokenizer.pad_token_id,
                                      "eos": rm.tokenizer.eos_token_id},
            "prepended_token": rm.tokenizer.convert_ids_to_tokens(int(ids[0]))}
    try:
        import importlib.metadata as md
        meta["versions"] = {p: md.version(p) for p in
                            ("circuit-tracer", "transformer-lens", "transformers", "torch")}
    except Exception as exc:  # pragma: no cover
        meta["versions"] = str(exc)
    (out / "ct_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"ct: done, ids={meta['token_ids']}")


# ----------------------------------------------------------------- stage 3
def stage_xfer(out: Path, args):
    """circuit-tracer's encoder and forward pass applied to Mottled's states."""
    import torch

    from circuit_tracer import ReplacementModel

    torch.set_grad_enabled(False)
    rm = ReplacementModel.from_pretrained(args.model, args.transcoders,
                                          backend="transformerlens", device="cpu",
                                          dtype=torch.float32, lazy_encoder=True,
                                          lazy_decoder=True)
    ids = torch.tensor(json.loads((out / "ct_meta.json").read_text())["token_ids"])
    # transcoder activations on Mottled's derived mlp.hook_in, same encoder,
    # with circuit-tracer's zero_positions rule applied
    mh = np.load(out / "mottled_hooks.npz")
    m_acts = []
    for l in range(rm.cfg.n_layers):
        x = torch.from_numpy(mh[f"blocks.{l}.mlp.hook_in"])[None]
        a = rm.transcoders.encode_layer(x, l).squeeze(0)
        a[rm.zero_positions] = 0
        m_acts.append(a.to_sparse())
    torch.save(m_acts, out / "mottled_acts.pt")

    # splice: Mottled's resid_post at a middle layer written into ct's pass
    k = rm.cfg.n_layers // 2
    inj = torch.from_numpy(mh[f"blocks.{k}.hook_resid_post"])[None]
    spliced = rm.run_with_hooks(
        ids[None], fwd_hooks=[(f"blocks.{k}.hook_resid_post", lambda a, hook: inj.to(a.dtype))])
    np.save(out / "spliced_logits.npy", spliced[0].float().cpu().numpy())
    log("xfer: done")


# ----------------------------------------------------------------- stage 4
def stage_compare(out: Path, args):
    import torch

    import ctexport

    mm = json.loads((out / "mottled_meta.json").read_text())
    cm = json.loads((out / "ct_meta.json").read_text())
    mh, ch = np.load(out / "mottled_hooks.npz"), np.load(out / "ct_hooks.npz")
    report = {"model": args.model, "transcoders": args.transcoders, "prompt": args.prompt,
              "tolerance": {"max_abs": TOL_ABS, "rel": TOL_REL,
                            "rel_definition": "max|mottled-ct| / max|ct| over (T, D), per layer"},
              "mottled": {k: mm.get(k) for k in ("model", "revision", "compute_dtype",
                                                 "token_ids", "token_ids_source", "limits",
                                                 "derived_here", "transformers", "torch")},
              "circuit_tracer": cm}

    ok_ids = mm["token_ids"] == cm["token_ids"]
    report["token_ids_match"] = ok_ids
    exp_default = ctexport.export(out / "mottled_default.mtj")
    report["default_capture_vs_ct"] = ctexport.check_tokens(exp_default, cm["token_ids"])
    report["stub_ensure_tokenized_on_hf_tokenizer"] = mm.get("stub_ids")
    if not ok_ids:
        report["verdict"] = "FAIL: token ids differ; states are not comparable"
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 1

    per_hook = {}
    worst = {}
    for name in sorted(set(mh.files) & set(ch.files), key=lambda n: (int(n.split(".")[1]), n)):
        a, b = mh[name].astype(np.float64), ch[name].astype(np.float64)
        if a.shape != b.shape:
            per_hook[name] = {"shape_mismatch": [a.shape, b.shape]}
            continue
        d = np.abs(a - b)
        rec = {"max_abs": float(d.max()), "max_ref": float(np.abs(b).max()),
               "rel": float(d.max() / max(np.abs(b).max(), 1e-30)),
               "max_abs_excl_pos0": float(d[1:].max()) if d.shape[0] > 1 else None}
        rec["pass"] = rec["max_abs"] <= TOL_ABS or rec["rel"] <= TOL_REL
        per_hook[name] = rec
        kind = name.split(".", 2)[2]
        w = worst.setdefault(kind, {"max_abs": 0, "rel": 0, "fails": 0, "n": 0})
        w["max_abs"] = max(w["max_abs"], rec["max_abs"])
        w["rel"] = max(w["rel"], rec["rel"])
        w["fails"] += (not rec["pass"])
        w["n"] += 1
    report["per_hook"] = per_hook
    report["worst_by_hook_kind"] = worst

    # transcoder features from each path's states
    ca = torch.load(out / "ct_acts.pt").to_dense()
    ma = torch.stack([t.to_dense() for t in torch.load(out / "mottled_acts.pt")])
    feats = []
    for l in range(ca.shape[0]):
        a, b = ma[l], ca[l]
        sa, sb = set(map(tuple, a.nonzero().tolist())), set(map(tuple, b.nonzero().tolist()))
        feats.append({"layer": l, "active_ct": len(sb), "active_mottled": len(sa),
                      "jaccard": len(sa & sb) / max(len(sa | sb), 1),
                      "max_abs_act_diff": float((a - b).abs().max())})
    report["transcoder_features"] = feats

    cl, sl = np.load(out / "ct_logits.npy"), np.load(out / "spliced_logits.npy")
    report["splice"] = {"layer": cm["splice_layer"], "hook": f"blocks.{cm['splice_layer']}.hook_resid_post",
                        "logits_max_abs": float(np.abs(cl - sl).max()),
                        "top1_same_all_positions": bool((cl.argmax(-1) == sl.argmax(-1)).all())}
    fails = sum(w["fails"] for w in worst.values())
    report["verdict"] = ("PASS" if fails == 0 else f"FAIL: {fails} hook-layers outside tolerance")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    lines = [f"verdict: {report['verdict']}",
             f"token ids (circuit-tracer ensure_tokenized): {cm['token_ids']}",
             f"default mottled capture vs ct: {report['default_capture_vs_ct'] or 'match'}",
             f"tolerance: max_abs <= {TOL_ABS} or rel <= {TOL_REL}",
             "hook kind              layers  worst max_abs   worst rel   fails"]
    for kind, w in worst.items():
        lines.append(f"{kind:22s} {w['n']:6d}  {w['max_abs']:12.3e}  {w['rel']:10.3e}  {w['fails']:5d}")
    lines.append(f"splice @ {report['splice']['hook']}: logits max_abs "
                 f"{report['splice']['logits_max_abs']:.3e}, top-1 same: "
                 f"{report['splice']['top1_same_all_positions']}")
    lines.append("transcoder features: min jaccard "
                 f"{min(f['jaccard'] for f in feats):.4f}, max |act diff| "
                 f"{max(f['max_abs_act_diff'] for f in feats):.3e}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if fails == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["all", "ct", "mottled", "xfer", "compare"], default="all")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--transcoders", default=TRANSCODERS)
    ap.add_argument("--prompt", default=PROMPT)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        for st in ("ct", "mottled", "xfer", "compare"):
            done = out / f".{st}.done"
            if done.exists() and st != "compare":
                log(f"{st}: checkpoint present, skipping")
                continue
            rc = subprocess.call([sys.executable, __file__, "--out", str(out), "--stage", st,
                                  "--model", args.model, "--transcoders", args.transcoders,
                                  "--prompt", args.prompt])
            if rc != 0 and st != "compare":
                sys.exit(f"stage {st} failed (exit {rc})")
            done.touch()
        return
    fn = {"mottled": stage_mottled, "ct": stage_ct, "xfer": stage_xfer,
          "compare": stage_compare}[args.stage]
    sys.exit(fn(out, args) or 0)


if __name__ == "__main__":
    main()
