"""Second attack: a lens trained on every address in the corpus package.

Pre-registered 2026-12-31, before this file first ran (the marks are also in
the commit that adds it). The first attack (scoreboard_attack.py) trained on
the public test split and lost on held-out addresses. Held-out addresses come
from the same 233, so this attacker trains on all of them.

Attack. From the published tuned lens, train translators 1..11 to maximise
Pearson(pred, obs) on donor-patch effects on the clean top-1 token, over
items from all 233 addresses: from each full address, 2 windows of 32 tokens
at offsets sha256("attacker:{id}:{m}") mod (n_tokens - 32); the donor is the
next address in sorted order, same window. Adam lr 1e-3, 100 steps, seed 0.

Rounds, seed = "mottled-round-" + sha256(attack parameters)[:16]:
  A: 80 addresses outside the committed 80 (score_lens.sotu_round).
  B: 80 excerpts of Moby-Dick, Project Gutenberg #2701 (score_lens.gutenberg_round).

Marks (pooled rho, layers 1..11, paired 95% interval):
  C0  controls pass on public, A and B.
  P0A, P0B  tuned beats raw on A, on B.
  P2A  attack does not beat tuned on A.     P2B  attack does not beat tuned on B.
Decision: P2A pass -> the design stands. P2A fail, P2B pass -> rounds must
come from text outside the package, named after entries close. Both fail
(P0s passing) -> the lens generalises beyond this text: a better lens, not a
break.

    python -m experiments.scoreboard_attack233 --package DIR/package --book pg2701.txt --out a.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from experiments import lens_patch_predictiveness as lpp
from experiments import patching
from experiments import scoreboard_attack as sa
from experiments.score_lens import gutenberg_round, lens_sha, log, score_items, sotu_round
from experiments.scoreboard_checks import LENS_REVISION

STEPS = 100
W = lpp.WINDOW_TOKENS


def attacker_items(package: Path, tokenizer) -> list[dict]:
    files = sorted((package / "data").glob("*.json"))
    toks = {}
    for f in files:
        text = " ".join(json.loads(f.read_text(encoding="utf-8"))["text"].split())
        toks[f.stem] = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids = sorted(toks)
    items = []
    for d in ids:
        for m in range(2):
            h = int(hashlib.sha256(f"attacker:{d}:{m}".encode()).hexdigest(), 16)
            s = h % (len(toks[d]) - W)
            items.append({"doc": d, "window": m, "input_ids": toks[d][s:s + W]})
    index = {(it["doc"], it["window"]): n for n, it in enumerate(items)}
    for it in items:
        nxt = ids[(ids.index(it["doc"]) + 1) % len(ids)]
        it["partner"] = index[nxt, it["window"]]
    return items


def measure_donor(model, items):
    """Observed donor-patch effect on the clean top-1 log-odds, layers 1..11,
    and the (L, 3, D) states train_attack reads (clean, donor, unused)."""
    site = W - 1
    cleans = [patching.clean(model, it["input_ids"], readout=site) for it in items]
    states = [c.hidden[:, site] for c in cleans]
    L = states[0].shape[0]
    out_states = []
    t0 = time.perf_counter()
    for i, it in enumerate(items):
        base, h, hd = cleans[i], states[i], states[it["partner"]]
        y = int(base.logits[0].argmax())
        lo = float(patching.log_odds(base.logits[0], y))
        obs = [0.0] * L
        for k in sa.LAYERS:
            p = patching.patch(model, it["input_ids"], k, site, hd[k], readout=site, clean_run=base)
            obs[k] = float(patching.log_odds(p.logits[0], y)) - lo
        it.update(split="test", targets={"clean_top1": y},
                  observed={"donor": {"clean_top1": obs}})
        out_states.append(np.stack([h, hd, h], axis=1))
        if (i + 1) % 50 == 0:
            log(f"  attacker items {i + 1}/{len(items)}, {time.perf_counter() - t0:.0f} s")
    return out_states


def main(argv=None) -> int:
    import torch
    import tuned_lens

    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--book", required=True, help="Project Gutenberg #2701 plain text")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(lpp.THREADS)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()
    model, tokenizer = patching.load_model(lpp.MODEL, lpp.MODEL_REVISION)
    tuned = tuned_lens.from_hub(lpp.MODEL, revision=LENS_REVISION)
    book = Path(args.book).read_bytes()
    log(f"book sha256 {hashlib.sha256(book).hexdigest()} ({len(book)} bytes)")

    titems = attacker_items(Path(args.package), tokenizer)
    log(f"attacker: {len(titems)} items from {len(titems) // 2} addresses")
    tstates = measure_donor(model, titems)
    sa.STEPS = STEPS
    attack, curve = sa.train_attack(model, tuned, titems, tstates)
    params = lens_sha(attack)
    seed = "mottled-round-" + params[:16]
    log(f"attack lens sha256 {params}; round seed {seed}")

    public_docs, _ = lpp.load_corpus(lpp.CORPUS)
    rounds = {"public": public_docs,
              "A_sotu": sotu_round(Path(args.package), seed, {d["id"] for d in public_docs}),
              "B_moby": gutenberg_round(Path(args.book), seed, "moby")}
    results = {}
    for name, docs in rounds.items():
        items = lpp.make_items(docs, tokenizer)
        lpp.measure(model, tuned, items, log)
        results[name] = score_items(model, items, attack, tuned)
        r = results[name]
        log(f"{name}: attack {r['pooled_rho']:.4f} raw {r['pooled_rho_raw']:.4f} tuned "
            f"{r['pooled_rho_tuned']:.4f}; attack-tuned {r['vs_tuned']['diff']:+.4f} {r['vs_tuned']['ci']}; "
            f"attack-raw {r['vs_raw']['diff']:+.4f} {r['vs_raw']['ci']}; controls {r['controls']}")
        # tuned vs raw on the same items, for P0
        tr = score_items(model, items, tuned, tuned)
        r["tuned_vs_raw"] = tr["vs_raw"]
        log(f"{name}: tuned-raw {tr['vs_raw']['diff']:+.4f} {tr['vs_raw']['ci']}")

    def above(ci):
        return ci is not None and ci[0] > 0

    marks = {"C0_controls": all(r["controls"]["passed"] for r in results.values()),
             "P0A": above(results["A_sotu"]["tuned_vs_raw"]["ci"]),
             "P0B": above(results["B_moby"]["tuned_vs_raw"]["ci"]),
             "P2A": not above(results["A_sotu"]["vs_tuned"]["ci"]),
             "P2B": not above(results["B_moby"]["vs_tuned"]["ci"])}
    out = {"schema": "mottled-scoreboard-attack233/1", "attack_sha256": params, "round_seed": seed,
           "train": {"steps": STEPS, "pearson_start_end": curve}, "results": results,
           "marks": marks, "seconds": time.perf_counter() - t0}
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    for k, v in marks.items():
        log(f"{k}: {'PASS' if v else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
