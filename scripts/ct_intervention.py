"""A Mottled intervention, spliced into circuit-tracer, vs the same
intervention run inside circuit-tracer. Pre-registered in
docs/ct-agreement/intervention/PREREG.md -- read that first; the rule and
tolerances here are copied from it and must not drift.

Stages (separate processes, one model in memory at a time, each writes its
outputs to --out so a rerun resumes):

  ct0      circuit-tracer: token ids for both prompts, clean logits/features
  mottled  HF + Mottled: clean captures, deltas d_k, intervened captures ->
           .mtj -> `mottled export-ct --inspect` -> hooks (+ derived mlp.hook_in)
  ct1      circuit-tracer: the same Perturb as a hook, splices of Mottled's
           states, the off-by-one negative control, transcoders on Mottled's
           states
  compare  the pre-registered rule -> report.json, summary.txt

    python scripts/ct_intervention.py --out /tmp/ctint
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = "Qwen/Qwen3-0.6B"
TRANSCODERS = "mwhanna/qwen3-0.6b-transcoders-lowl0"
CLEAN = "Fact: the capital of the state containing Dallas is"
SOURCE = "Fact: the capital of the state containing Seattle is"
POS = 9            # the city, counting circuit-tracer's prepended token
LAYERS = (14, 6)   # Mottled state indices: k = output of block k-1
N_BLOCKS = 28

# --- pre-registered (PREREG.md) ---
C0_LOGIT_MOVE, C0_FEAT_MOVE = 0.5, 0.1
C2_ABS, C2_REL = 1e-3, 1e-3
C3_ABS, C3_REL = 2e-3, 1e-3
C4_JACCARD, C4_ABS, C4_REL = 0.99, 5e-3, 1e-3


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def sha(v: np.ndarray) -> str:
    """Exactly intervene.Intervention.record's hash."""
    v = np.ascontiguousarray(v, dtype="<f4")
    return hashlib.sha256(repr(v.shape).encode("ascii") + v.tobytes()).hexdigest()


def load_rm():
    import torch

    from circuit_tracer import ReplacementModel
    return ReplacementModel.from_pretrained(MODEL, TRANSCODERS, backend="transformerlens",
                                            device="cpu", dtype=torch.float32,
                                            lazy_encoder=True, lazy_decoder=True)


# ------------------------------------------------------------------- ct0
def stage_ct0(out: Path):
    import torch
    torch.set_grad_enabled(False)
    rm = load_rm()
    ids_c, ids_s = rm.ensure_tokenized(CLEAN), rm.ensure_tokenized(SOURCE)
    assert len(ids_c) == len(ids_s), "prompts must tokenise to the same length"
    logits = rm(ids_c[None])[0]
    _, acts = rm.get_activations(ids_c)
    np.save(out / "L_ct0.npy", logits.float().numpy())
    torch.save(acts.to_sparse(), out / "A_ct0.pt")
    toks = rm.tokenizer.convert_ids_to_tokens(ids_c.tolist())
    (out / "ct0.json").write_text(json.dumps({
        "ids_clean": ids_c.tolist(), "ids_source": ids_s.tolist(), "tokens_clean": toks,
        "pos_token": toks[POS]}, indent=2))
    log(f"ct0: ids {ids_c.tolist()}, pos {POS} = {toks[POS]!r}")


# --------------------------------------------------------------- mottled
def stage_mottled(out: Path):
    import torch

    import ctexport
    import statefile
    from capture import capture, load_model
    from intervene import Perturb, intervene

    torch.set_grad_enabled(False)
    meta = json.loads((out / "ct0.json").read_text())
    ids_c = torch.tensor([meta["ids_clean"]])
    ids_s = torch.tensor([meta["ids_source"]])
    model, tok = load_model(MODEL, device="cpu", dtype="float32")
    kw = dict(tokenizer=tok, capture_components=True, keep_logits=False)
    clean = capture(model, CLEAN, input_ids=ids_c, **kw)
    source = capture(model, SOURCE, input_ids=ids_s, **kw)
    statefile.save(clean, out / "clean.mtj", include_embeddings=False)
    norms = [b.post_attention_layernorm for b in model.model.layers]

    def export(name, inspect):
        args = ["export-ct", str(out / f"{name}.mtj"), "-o", str(out / f"{name}.ct.npz"),
                "-f", "-q"] + (["--inspect"] if inspect else [])
        rc = subprocess.call([sys.executable, "-c",
                              f"import sys, cli; sys.exit(cli.main({args!r}))"], cwd=ROOT)
        return rc

    def derive(name):
        hooks, m = ctexport.load_npz(out / f"{name}.ct.npz")
        keep = {f"blocks.{l}.hook_resid_post": hooks[f"blocks.{l}.hook_resid_post"]
                for l in range(N_BLOCKS)}
        for l in range(N_BLOCKS):
            mid = torch.from_numpy(hooks[f"blocks.{l}.hook_resid_mid"])[None]
            keep[f"blocks.{l}.mlp.hook_in"] = norms[l](mid)[0].numpy()
        np.savez(out / f"{name}.hooks.npz", **keep)
        return m

    assert export("clean", inspect=False) == 0
    derive("clean")
    info = {}
    for k in LAYERS:
        d = (source.hidden[k, POS] - clean.hidden[k, POS]).astype(np.float32)
        np.save(out / f"delta_{k}.npy", d)
        branch = intervene(model, CLEAN, [Perturb(layer=k, delta=d, token=POS)],
                           input_ids=ids_c, **kw)
        statefile.save(branch, out / f"int_{k}.mtj", include_embeddings=False)
        strict_rc = export(f"int_{k}", inspect=False)
        assert export(f"int_{k}", inspect=True) == 0
        m = derive(f"int_{k}")
        rec = branch.meta["interventions"][0]
        info[str(k)] = {
            "delta_norm": float(np.linalg.norm(d)),
            "meta_intervention": rec,
            "strict_export_exit": strict_rc,
            "export_limits": m["limits"],
            "prefix_bit_identical": bool(np.array_equal(branch.hidden[:k], clean.hidden[:k])),
            "state_k_changed_at_pos_only": bool(
                np.array_equal(np.delete(branch.hidden[k], POS, 0),
                               np.delete(clean.hidden[k], POS, 0))),
        }
        log(f"mottled: k={k} |d|={info[str(k)]['delta_norm']:.3f}")
    info["clean_revision"] = clean.meta.get("revision")
    info["clean_token_ids"] = clean.meta.get("token_ids")
    (out / "mottled.json").write_text(json.dumps(info, indent=2, default=str))


# ------------------------------------------------------------------- ct1
def stage_ct1(out: Path):
    import torch
    torch.set_grad_enabled(False)
    rm = load_rm()
    ids = torch.tensor(json.loads((out / "ct0.json").read_text())["ids_clean"])

    def encode(name):
        h = np.load(out / f"{name}.hooks.npz")
        acts = []
        for l in range(N_BLOCKS):
            a = rm.transcoders.encode_layer(torch.from_numpy(h[f"blocks.{l}.mlp.hook_in"])[None],
                                            l).squeeze(0)
            a[rm.zero_positions] = 0
            acts.append(a)
        return torch.stack(acts).to_sparse()

    def add_at(d):
        def fn(act, hook):
            act = act.clone()
            act[:, POS] += d.to(act.dtype)
            return act
        return fn

    def put(x):
        return lambda act, hook: x.to(act.dtype)

    torch.save(encode("clean"), out / "A_m0.pt")
    used = {}
    for k in LAYERS:
        d_np = np.load(out / f"delta_{k}.npy")
        used[str(k)] = sha(d_np)
        d = torch.from_numpy(d_np)
        hook = (f"blocks.{k - 1}.hook_resid_post", add_at(d))
        np.save(out / f"L_ct1_{k}.npy", rm.run_with_hooks(ids[None], fwd_hooks=[hook])[0].numpy())
        with rm.hooks(fwd_hooks=[hook]):
            _, a = rm.get_activations(ids)
        torch.save(a.to_sparse(), out / f"A_ct1_{k}.pt")
        h = np.load(out / f"int_{k}.hooks.npz")
        spl = torch.from_numpy(h[f"blocks.{k - 1}.hook_resid_post"])[None]
        fin = torch.from_numpy(h[f"blocks.{N_BLOCKS - 1}.hook_resid_post"])[None]
        np.save(out / f"L_spl_{k}.npy", rm.run_with_hooks(
            ids[None], fwd_hooks=[(f"blocks.{k - 1}.hook_resid_post", put(spl))])[0].numpy())
        np.save(out / f"L_fin_{k}.npy", rm.run_with_hooks(
            ids[None], fwd_hooks=[(f"blocks.{N_BLOCKS - 1}.hook_resid_post", put(fin))])[0].numpy())
        np.save(out / f"L_neg_{k}.npy", rm.run_with_hooks(
            ids[None], fwd_hooks=[(f"blocks.{k - 1}.hook_resid_pre", add_at(d))])[0].numpy())
        torch.save(encode(f"int_{k}"), out / f"A_m1_{k}.pt")
        log(f"ct1: k={k} done")
    (out / "ct1.json").write_text(json.dumps({"delta_sha256_used": used}, indent=2))


# --------------------------------------------------------------- compare
def logit_rule(dl, ref, la, lb, abs_tol, rel_tol):
    diff = float(np.abs(dl - ref).max())
    scale = float(np.abs(ref).max())
    top1 = bool((la.argmax(-1) == lb.argmax(-1)).all())
    ok = (diff <= abs_tol or diff <= rel_tol * scale) and top1
    return {"max_abs_diff_of_movement": diff, "max_abs_movement_ct": scale,
            "rel": diff / scale if scale else None, "top1_identical": top1, "pass": ok}


def stage_compare(out: Path):
    import torch

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    ct0 = json.loads((out / "ct0.json").read_text())
    mj = json.loads((out / "mottled.json").read_text())
    c1 = json.loads((out / "ct1.json").read_text())
    L0 = np.load(out / "L_ct0.npy").astype(np.float64)
    A_ct0 = torch.load(out / "A_ct0.pt").to_dense().double()
    A_m0 = torch.load(out / "A_m0.pt").to_dense().double()
    report = {"prereg": "docs/ct-agreement/intervention/PREREG.md",
              "prompts": {"clean": CLEAN, "source": SOURCE}, "pos": POS,
              "pos_token": ct0["pos_token"], "ids": ct0["ids_clean"],
              "mottled_revision": mj["clean_revision"],
              "token_ids_match": mj["clean_token_ids"] == ct0["ids_clean"],
              "baseline_feature_max_abs_diff": float((A_m0 - A_ct0).abs().max()),
              "interventions": {}}
    names = lambda ids: [tok.convert_ids_to_tokens(int(i)) for i in ids]
    all_pass, control_passed = True, False
    for k in LAYERS:
        K = str(k)
        L1 = np.load(out / f"L_ct1_{k}.npy").astype(np.float64)
        Ls = np.load(out / f"L_spl_{k}.npy").astype(np.float64)
        Lf = np.load(out / f"L_fin_{k}.npy").astype(np.float64)
        Ln = np.load(out / f"L_neg_{k}.npy").astype(np.float64)
        dct, dsp, dfi, dng = L1 - L0, Ls - L0, Lf - L0, Ln - L0
        A_ct1 = torch.load(out / f"A_ct1_{k}.pt").to_dense().double()
        A_m1 = torch.load(out / f"A_m1_{k}.pt").to_dense().double()
        dA_ct, dA_m = A_ct1 - A_ct0, A_m1 - A_m0
        r = {"hook": f"blocks.{k - 1}.hook_resid_post", "delta_norm": mj[K]["delta_norm"]}
        # state k = output of block k-1, so it first reaches mlp.hook_in of block k
        feat_move_ok = bool((dA_ct[k:].abs() >= C0_FEAT_MOVE).any())
        r["C0"] = {"max_abs_logit_move_ct": float(np.abs(dct).max()),
                   "max_abs_feature_move_ct_at_layers_ge_k": float(dA_ct[k:].abs().max()),
                   "pass": bool(np.abs(dct).max() >= C0_LOGIT_MOVE and feat_move_ok)}
        rec = mj[K]["meta_intervention"]
        r["C1"] = {"sha_meta": rec.get("sha256"), "sha_used_in_ct": c1["delta_sha256_used"][K],
                   "prefix_bit_identical": mj[K]["prefix_bit_identical"],
                   "state_k_changed_at_pos_only": mj[K]["state_k_changed_at_pos_only"],
                   "strict_export_refused": mj[K]["strict_export_exit"] != 0,
                   "not_a_clean_pass_listed": any(s.startswith("NOT A CLEAN PASS")
                                                  for s in mj[K]["export_limits"])}
        r["C1"]["pass"] = bool(r["C1"]["sha_meta"] == r["C1"]["sha_used_in_ct"]
                               and r["C1"]["prefix_bit_identical"]
                               and r["C1"]["strict_export_refused"]
                               and r["C1"]["not_a_clean_pass_listed"])
        r["C2_splice_at_edit"] = logit_rule(dsp, dct, Ls, L1, C2_ABS, C2_REL)
        r["C3_splice_at_end"] = logit_rule(dfi, dct, Lf, L1, C3_ABS, C3_REL)
        layers, c4 = [], True
        for l in range(N_BLOCKS):
            sa = set(map(tuple, A_m1[l].nonzero().tolist()))
            sb = set(map(tuple, A_ct1[l].nonzero().tolist()))
            jac = len(sa & sb) / max(len(sa | sb), 1)
            diff = float((dA_m[l] - dA_ct[l]).abs().max())
            scale = float(dA_ct[l].abs().max())
            ok = jac >= C4_JACCARD and (diff <= C4_ABS or (scale > 0 and diff <= C4_REL * scale))
            c4 &= ok
            layers.append({"layer": l, "jaccard_active_intervened": jac,
                           "max_abs_diff_of_movement": diff, "max_abs_movement_ct": scale,
                           "n_features_moved_ge_0.1_ct": int((dA_ct[l].abs() >= 0.1).sum()),
                           "n_features_moved_ge_0.1_m": int((dA_m[l].abs() >= 0.1).sum()),
                           "pass": ok})
        r["C4_features"] = {"pass": bool(c4), "per_layer": layers}
        neg = logit_rule(dsp, dng, Ls, Ln, C2_ABS, C2_REL)
        r["negative_control_off_by_one"] = {**neg, "expected": "FAIL",
                                            "hook": f"blocks.{k - 1}.hook_resid_pre"}
        control_passed |= neg["pass"]
        last = -1
        r["last_position_readout"] = {
            "top5_ct_clean": names(np.argsort(-L0[last])[:5]),
            "top5_ct_intervened": names(np.argsort(-L1[last])[:5]),
            "top5_mottled_splice": names(np.argsort(-Ls[last])[:5]),
            "logit_move_Austin_ct": float(dct[last, tok.convert_tokens_to_ids("ĠAustin")]),
            "logit_move_Austin_spl": float(dsp[last, tok.convert_tokens_to_ids("ĠAustin")]),
            "logit_move_Olympia_ct": float(dct[last, tok.convert_tokens_to_ids("ĠOlympia")]),
            "logit_move_Olympia_spl": float(dsp[last, tok.convert_tokens_to_ids("ĠOlympia")])}
        r["pass"] = all(r[c]["pass"] for c in ("C0", "C1", "C2_splice_at_edit",
                                                "C3_splice_at_end", "C4_features"))
        all_pass &= r["pass"]
        report["interventions"][K] = r
    if control_passed:
        report["verdict"] = "INCONCLUSIVE: the off-by-one negative control passed C2"
    elif not all(report["interventions"][str(k)]["C0"]["pass"] for k in LAYERS):
        report["verdict"] = "INCONCLUSIVE: an intervention did not move the model enough (C0)"
    else:
        report["verdict"] = "PASS" if all_pass else "FAIL"
    (out / "report.json").write_text(json.dumps(report, indent=2))
    lines = [f"verdict: {report['verdict']}",
             f"token ids match: {report['token_ids_match']}; baseline feature max|diff| "
             f"{report['baseline_feature_max_abs_diff']:.3e}"]
    for K, r in report["interventions"].items():
        f = r["C4_features"]["per_layer"]
        lines += [
            f"k={K} ({r['hook']}, |d|={r['delta_norm']:.2f}): {'PASS' if r['pass'] else 'FAIL'}",
            f"  C0 logit move {r['C0']['max_abs_logit_move_ct']:.3f}, feature move "
            f"{r['C0']['max_abs_feature_move_ct_at_layers_ge_k']:.3f}: {r['C0']['pass']}",
            f"  C1 provenance: {r['C1']['pass']} (sha match "
            f"{r['C1']['sha_meta'] == r['C1']['sha_used_in_ct']}, prefix identical "
            f"{r['C1']['prefix_bit_identical']}, strict refused {r['C1']['strict_export_refused']})",
            f"  C2 splice@edit: max|dL diff| {r['C2_splice_at_edit']['max_abs_diff_of_movement']:.3e}"
            f" of {r['C2_splice_at_edit']['max_abs_movement_ct']:.3f}, top1 "
            f"{r['C2_splice_at_edit']['top1_identical']}: {r['C2_splice_at_edit']['pass']}",
            f"  C3 splice@end: max|dL diff| {r['C3_splice_at_end']['max_abs_diff_of_movement']:.3e}"
            f", top1 {r['C3_splice_at_end']['top1_identical']}: {r['C3_splice_at_end']['pass']}",
            f"  C4 features: min jaccard {min(x['jaccard_active_intervened'] for x in f):.4f}, "
            f"max|dA diff| {max(x['max_abs_diff_of_movement'] for x in f):.3e}, "
            f"failing layers {[x['layer'] for x in f if not x['pass']]}: {r['C4_features']['pass']}",
            f"  negative control (off-by-one): max|dL diff| "
            f"{r['negative_control_off_by_one']['max_abs_diff_of_movement']:.3e}, top1 "
            f"{r['negative_control_off_by_one']['top1_identical']}, passed C2 = "
            f"{r['negative_control_off_by_one']['pass']} (expected False)",
            f"  last position top5: clean {r['last_position_readout']['top5_ct_clean']}, "
            f"ct-intervened {r['last_position_readout']['top5_ct_intervened']}, "
            f"mottled-splice {r['last_position_readout']['top5_mottled_splice']}"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["all", "ct0", "mottled", "ct1", "compare"], default="all")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = {"ct0": stage_ct0, "mottled": stage_mottled, "ct1": stage_ct1,
              "compare": stage_compare}
    if args.stage != "all":
        stages[args.stage](out)
        return
    for st in stages:
        done = out / f".{st}.done"
        if done.exists():
            log(f"{st}: checkpoint present, skipping")
            continue
        rc = subprocess.call([sys.executable, __file__, "--out", str(out), "--stage", st])
        if rc != 0:
            sys.exit(f"stage {st} failed (exit {rc})")
        done.touch()


if __name__ == "__main__":
    main()
