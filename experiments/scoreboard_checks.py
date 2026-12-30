"""Two fit checks for a scoreboard built on lens_patch_predictiveness.

Not part of the registered experiment, which this file does not change. It
asks whether that experiment's primary score (pooled Spearman rho, donor
patch, clean top-1 target, layers 1..11, test documents) can grade outside
lenses: does a dummy lens score below the raw lens, and below the tuned lens?

    python -m experiments.scoreboard_checks --out checks.json

Pass marks, fixed before any run:
- Dummy lens: 10 random affine lenses (seed s: per layer a Gaussian matrix
  scaled to the tuned translator's Frobenius norm, bias 0). PASS if in at
  least 9 of 10 seeds pooled rho_dummy < pooled rho_raw (point estimate) and
  the paired 95% interval of rho_dummy - rho_tuned lies entirely below 0.
- Shuffled predictions (a null on the scorer, not a lens): the tuned lens's
  predictions moved to other items, 10 seeds. PASS if the mean pooled rho
  over seeds is within [-0.1, 0.1] and every seed's pooled rho < raw's.
- Consistency: tuned predictions recomputed here must match the
  experiment's own to 1e-9, or the run is void.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments import lens_patch_predictiveness as lpp
from experiments import patching
from intervene import _norm_matched_random

LENS_REVISION = "1ac7285852a22309f571c2555efc37375d0c4cda"
N_SEEDS = 10


def reads(model, items: list[dict]) -> list[np.ndarray]:
    """The (L, 3, D) states the experiment's lenses read, rebuilt exactly as
    `lpp.measure` builds them: clean, donor, norm-matched random."""
    site = lpp.WINDOW_TOKENS - 1
    states = [patching.clean(model, it["input_ids"], readout=site).hidden[:, site]
              for it in items]
    n_layers = states[0].shape[0]
    out = []
    for i, it in enumerate(items):
        h, hd = states[i], states[it["partner"]]
        rnd = np.stack([h[k] + _norm_matched_random(hd[k] - h[k], seed=lpp.SEED + i * n_layers + k)
                        for k in range(n_layers)])
        out.append(np.stack([h, hd, rnd], axis=1))
    return out


def predict(model, read: np.ndarray, lens, targets: dict) -> dict:
    """Same arithmetic as the prediction step in `lpp.measure`."""
    z = patching.lens_logits(model, read, lens)
    lo = {t: patching.log_odds(z, y) for t, y in targets.items()}
    return {c: {t: (lo[t][:, col] - lo[t][:, 0]).tolist() for t in lpp.TARGETS}
            for col, c in ((1, "donor"), (2, "random"))}


def dummy_lens(tuned, seed: int):
    rng = np.random.default_rng(1000 + seed)
    w = rng.normal(size=tuned.weight.shape).astype(np.float32)
    for k in range(w.shape[0]):
        w[k] *= np.linalg.norm(tuned.weight[k]) / np.linalg.norm(w[k])
    return dataclasses.replace(tuned, weight=w, bias=np.zeros_like(tuned.bias),
                               source=f"dummy-random-affine-seed{seed}", revision=None)


def primary(items, slot_raw: list, slot_tuned: list, n_layers: int) -> dict:
    """The registered primary cell with `slot_raw` in the raw lens's place and
    `slot_tuned` in the tuned lens's: same split, same bootstrap draws."""
    swapped = []
    for it, a, b in zip(items, slot_raw, slot_tuned):
        s = dict(it)
        s["predicted"] = {"raw": a, "tuned": b}
        swapped.append(s)
    p = lpp.analyse(swapped, n_layers)["primary"]
    return {"pooled_a": float(np.mean(p["spearman_raw"])),
            "pooled_b": float(np.mean(p["spearman_tuned"])),
            "pooled_diff": p["pooled"]["spearman_diff"], "pooled_ci": p["pooled"]["ci"],
            "verdict": p["pooled"]["verdict"]}


def main(argv=None) -> int:
    import torch
    import tuned_lens

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-start", type=int, default=0, help="first dummy-lens seed")
    args = ap.parse_args(argv)

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    torch.set_num_threads(lpp.THREADS)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()
    docs, corpus_sha = lpp.load_corpus(lpp.CORPUS)
    if corpus_sha != lpp.CORPUS_SHA256:
        log(f"error: corpus sha256 {corpus_sha} is not the registered one")
        return 1
    model, tokenizer = patching.load_model(lpp.MODEL, lpp.MODEL_REVISION)
    tuned = tuned_lens.from_hub(lpp.MODEL, revision=LENS_REVISION)
    items = lpp.make_items(docs, tokenizer)
    lpp.measure(model, tuned, items, log)
    n_layers = len(items[0]["observed"]["self"]["clean_top1"])
    controls = lpp.controls(items, n_layers)

    states = reads(model, items)
    re_tuned = [predict(model, r, tuned, it["targets"]) for r, it in zip(states, items)]
    mismatch = max(abs(a - b) for it, rt in zip(items, re_tuned) for c in lpp.SCORED
                   for t in lpp.TARGETS
                   for a, b in zip(it["predicted"]["tuned"][c][t], rt[c][t]))
    log(f"consistency: max |recomputed - experiment| tuned prediction = {mismatch:.3e}")

    raw = [it["predicted"]["raw"] for it in items]
    tun = [it["predicted"]["tuned"] for it in items]
    baseline = primary(items, raw, tun, n_layers)
    log(f"baseline pooled rho raw {baseline['pooled_a']:.4f} tuned {baseline['pooled_b']:.4f}")

    dummies = []
    for s in range(args.seed_start, args.seed_start + N_SEEDS):
        lens = dummy_lens(tuned, s)
        pred = [predict(model, r, lens, it["targets"]) for r, it in zip(states, items)]
        vs_raw = primary(items, raw, pred, n_layers)
        vs_tuned = primary(items, tun, pred, n_layers)
        ci = vs_tuned["pooled_ci"]
        ok = vs_raw["pooled_b"] < vs_raw["pooled_a"] and ci is not None and ci[1] < 0
        # entry rule: counts only if the paired interval against raw lies above 0
        counts = vs_raw["pooled_ci"] is not None and vs_raw["pooled_ci"][0] > 0
        dummies.append({"seed": s, "pooled_rho": vs_raw["pooled_b"], "vs_raw": vs_raw,
                        "vs_tuned": vs_tuned, "meets_mark": bool(ok),
                        "counts_under_rule": bool(counts)})
        log(f"dummy seed {s}: minus raw {vs_raw['pooled_diff']:+.4f} {vs_raw['pooled_ci']}; "
            f"counts under rule: {counts}")
        log(f"dummy seed {s}: pooled rho {vs_raw['pooled_b']:+.4f}; minus tuned "
            f"{vs_tuned['pooled_diff']:+.4f} {vs_tuned['pooled_ci']}; mark {'met' if ok else 'missed'}")

    shuffles = []
    for s in range(N_SEEDS):
        perm = np.random.default_rng(2000 + s).permutation(len(items))
        res = primary(items, raw, [copy.deepcopy(tun[j]) for j in perm], n_layers)
        shuffles.append({"seed": s, "pooled_rho": res["pooled_b"]})
        log(f"shuffle seed {s}: pooled rho {res['pooled_b']:+.4f}")

    n_met = sum(d["meets_mark"] for d in dummies)
    mean_shuffle = float(np.mean([s["pooled_rho"] for s in shuffles]))
    out = {
        "schema": "mottled-scoreboard-checks/1",
        "lens_revision": LENS_REVISION,
        "controls": controls,
        "consistency_max_abs": mismatch,
        "void": bool(mismatch > 1e-9 or not controls["passed"]),
        "baseline": baseline,
        "dummy": {"seeds": dummies, "n_meeting_mark": n_met, "pass": n_met >= 9},
        "shuffle": {"seeds": shuffles, "mean_pooled_rho": mean_shuffle,
                    "pass": bool(-0.1 <= mean_shuffle <= 0.1 and all(
                        s["pooled_rho"] < baseline["pooled_a"] for s in shuffles))},
        "seconds": time.perf_counter() - t0,
    }
    data = json.dumps(out, indent=1, sort_keys=True).encode()
    Path(args.out).write_bytes(data)
    log(json.dumps({k: out[k] for k in ("void", "consistency_max_abs")}))
    log(f"dummy: {n_met}/10 meet the mark -> {'PASS' if out['dummy']['pass'] else 'FAIL'}")
    log(f"shuffle: mean pooled rho {mean_shuffle:+.4f} -> {'PASS' if out['shuffle']['pass'] else 'FAIL'}")
    log(f"sha256 {hashlib.sha256(data).hexdigest()}  {args.out}")
    return 1 if out["void"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
