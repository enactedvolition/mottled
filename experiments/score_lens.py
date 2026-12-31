"""Score one lens the way the Mottled scoreboard does.

    python -m experiments.score_lens --lens tuned --out score.json
    python -m experiments.score_lens --lens DIR --round mottled-round-0 \\
        --package SOTU/package --out score.json

`--lens` is a tuned-lens-format directory (config.json + params.pt, one
affine translator per layer, GPT-2 small at the pinned revision), or
"tuned" for the published lens. Without `--round` it scores the public split
of experiments/sotu_corpus.jsonl, which anyone can train on, so that number
is never ranked. With `--round SEED` it scores a held-out round: 80 State of
the Union addresses outside the committed 80, chosen and cut under SEED
(needs the extracted @stdlib/datasets-sotu@0.2.3 tarball).

The score is the registered primary cell of lens_patch_predictiveness: mean
Spearman rho over layers 1..11 between the lens's predicted and GPT-2's
observed change in log-odds of the clean top-1 token under a donor patch,
on test documents, with a paired 95% cluster-bootstrap interval. An entry
counts only if its interval against the raw lens lies entirely above 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from experiments import lens_patch_predictiveness as lpp
from experiments import make_sotu_corpus as msc
from experiments import patching
from experiments.scoreboard_checks import LENS_REVISION, predict, primary, reads

N_ROUND = 80
SPAN = 1000


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def sotu_round(package: Path, seed: str, exclude: set[str]) -> list[dict]:
    """80 addresses outside `exclude`, chosen and excerpted under `seed`."""
    meta = json.loads((package / "package.json").read_text(encoding="utf-8"))
    assert (meta["name"], meta["version"]) == (msc.PACKAGE, msc.VERSION), meta
    files = [f for f in sorted((package / "data").glob("*.json")) if f.stem not in exclude]
    saved, msc.SEED = msc.SEED, seed           # msc._h and msc.excerpt read it at call time
    try:
        docs = []
        for f in sorted(files, key=lambda f: msc._h("doc", f.stem)):
            doc = json.loads(f.read_text(encoding="utf-8"))
            try:
                _, text = msc.excerpt(f.stem, doc["text"])
            except ValueError as e:
                log(f"skipped {e}")
                continue
            docs.append({"id": f.stem, "text": text})
            if len(docs) == N_ROUND:
                break
    finally:
        msc.SEED = saved
    log(f"round {seed}: {len(docs)} of {len(files)} addresses")
    return docs


def gutenberg_round(path: Path, seed: str, tag: str) -> list[dict]:
    """80 excerpts of a Project Gutenberg plain-text book, cut under `seed`."""
    raw = path.read_text(encoding="utf-8-sig")
    body = re.split(r"\*\*\* ?START OF TH(?:E|IS) PROJECT GUTENBERG EBOOK[^\n]*\n", raw)[1]
    body = re.split(r"\*\*\* ?END OF TH(?:E|IS) PROJECT GUTENBERG EBOOK", body)[0]
    text = " ".join(body.split())
    docs = []
    for i in range(N_ROUND):
        h = int(hashlib.sha256(f"{seed}:{tag}:{i}".encode()).hexdigest(), 16)
        start = text.find(". ", h % (len(text) - 2 * SPAN)) + 2
        chunk = text[start:start + SPAN]
        docs.append({"id": f"{tag}-{i:02d}", "text": chunk[:chunk.rfind(" ")]})
    log(f"round {seed} ({tag}): {len(docs)} excerpts from {len(text)} characters")
    return docs


def score_items(model, items, lens, tuned) -> dict:
    """Entry vs raw (the rule) and vs tuned (reported), on measured items."""
    n_layers = len(items[0]["observed"]["self"]["clean_top1"])
    states = reads(model, items)
    raw = [it["predicted"]["raw"] for it in items]
    tun = [it["predicted"]["tuned"] for it in items]
    ent = tun if lens is tuned else [predict(model, r, lens, it["targets"])
                                     for r, it in zip(states, items)]
    vs_raw = primary(items, raw, ent, n_layers)
    vs_tuned = primary(items, tun, ent, n_layers)
    ci = vs_raw["pooled_ci"]
    return {"pooled_rho": vs_raw["pooled_b"], "pooled_rho_raw": vs_raw["pooled_a"],
            "pooled_rho_tuned": vs_tuned["pooled_a"],
            "vs_raw": {"diff": vs_raw["pooled_diff"], "ci": ci},
            "vs_tuned": {"diff": vs_tuned["pooled_diff"], "ci": vs_tuned["pooled_ci"]},
            "counts": bool(ci is not None and ci[0] > 0),
            "controls": lpp.controls(items, n_layers), "n_items": len(items)}


def lens_sha(lens) -> str:
    return hashlib.sha256(lens.weight.tobytes() + lens.bias.tobytes()).hexdigest()


def main(argv=None) -> int:
    import torch
    import tuned_lens

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lens", required=True, help='lens directory, or "tuned"')
    ap.add_argument("--round", default=None, help="held-out round seed (omit: public split)")
    ap.add_argument("--package", default=None, help="extracted SOTU package/ dir, for --round")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(lpp.THREADS)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()

    public, sha = lpp.load_corpus(lpp.CORPUS)
    assert sha == lpp.CORPUS_SHA256, sha
    model, tokenizer = patching.load_model(lpp.MODEL, lpp.MODEL_REVISION)
    tuned = tuned_lens.from_hub(lpp.MODEL, revision=LENS_REVISION)
    lens = tuned if args.lens == "tuned" else tuned_lens.from_dir(args.lens)
    if args.round is None:
        docs = public
    else:
        if not args.package:
            ap.error("--round needs --package")
        docs = sotu_round(Path(args.package), args.round, {d["id"] for d in public})
    items = lpp.make_items(docs, tokenizer)
    lpp.measure(model, tuned, items, log)
    res = score_items(model, items, lens, tuned)
    out = {"schema": "mottled-scoreboard-score/1", "lens": args.lens, "lens_sha256": lens_sha(lens),
           "round": args.round or "public split (not ranked)", "doc_ids": [d["id"] for d in docs],
           **res, "seconds": time.perf_counter() - t0}
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    log(json.dumps({k: out[k] for k in ("round", "pooled_rho", "pooled_rho_raw", "pooled_rho_tuned",
                                         "vs_raw", "vs_tuned", "counts", "controls")}))
    return 0 if res["controls"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
