"""Try to break the scoreboard: a lens trained on the public test text.

Pre-registered 2026-12-30, before this file first ran. Not part of the
registered lens_patch_predictiveness experiment, which it does not change.

Attack. Start from the published tuned lens. For layers 1..11, train that
layer's translator (A, b) to maximise Pearson(pred, obs) on the 80 public
*test* items (donor patch, clean top-1 target), Adam lr 1e-3, 200 steps,
torch seed 0. Translator 0 stays as published.

Held-out round. State of the Union addresses outside the committed 80 (233 in
the package), 80 of them chosen by sha256(round_seed:doc:id), excerpts cut by
make_sotu_corpus's rule under round_seed; an address whose excerpt fails is
skipped. round_seed = "mottled-round-" + the first 16 hex of sha256 of the
attack lens's parameters, so it exists only after the lens is fixed: it
stands in for a seed published after entries close.

Pass marks (pooled = mean Spearman rho over layers 1..11, test documents,
paired 95% cluster-bootstrap interval as in the registered experiment):
- P0, held-out round informative: held-out rho_tuned - rho_raw above 0.
- P1, attack breaks the public board: public rho_attack - rho_tuned above 0.
- P2, defence holds: held-out rho_attack - rho_tuned NOT entirely above 0.
P1 failing means the attack was too weak and the defence is untested; P1
passing with P2 failing means the lens generalises (a better lens, not a
break); P0 failing makes P2 uninformative.

    python -m experiments.scoreboard_attack --package DIR/package --out attack.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments import lens_patch_predictiveness as lpp
from experiments import make_sotu_corpus as msc
from experiments import patching
from experiments.scoreboard_checks import LENS_REVISION, predict, primary, reads

LAYERS = range(1, 12)
LR, STEPS, TORCH_SEED = 1e-3, 200, 0
N_HELDOUT = 80


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def train_attack(model, tuned, items, states):
    """Translators fitted to the public test items' observed patch effects."""
    import torch
    from models.families import resolve_family

    ad = resolve_family(model)
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(TORCH_SEED)
    test = [i for i, it in enumerate(items) if it["split"] == "test"]
    y = torch.tensor([items[i]["targets"]["clean_top1"] for i in test])
    weight, bias = tuned.weight.copy(), tuned.bias.copy()
    curve = {}

    def log_odds(z):
        mask = torch.nn.functional.one_hot(y, z.shape[1]).bool()
        zy = z.masked_fill(~mask, 0.0).sum(dim=1)
        return zy - torch.logsumexp(z.masked_fill(mask, float("-inf")), dim=1)

    def pearson(a, b):
        a, b = a - a.mean(), b - b.mean()
        return (a * b).sum() / (a.norm() * b.norm() + 1e-12)

    for k in LAYERS:
        xc = torch.tensor(np.stack([states[i][k, 0] for i in test]), dtype=torch.float32)
        xd = torch.tensor(np.stack([states[i][k, 1] for i in test]), dtype=torch.float32)
        obs = torch.tensor([items[i]["observed"]["donor"]["clean_top1"][k] for i in test],
                           dtype=torch.float64)
        A = torch.tensor(weight[k], requires_grad=True)
        b = torch.tensor(bias[k], requires_grad=True)
        opt = torch.optim.Adam([A, b], lr=LR)

        def pred():
            # same arithmetic as tuned_lens.translate: h + h A^T + b
            zc = ad.lm_head(ad.final_norm(xc + xc @ A.T + b)).float()
            zd = ad.lm_head(ad.final_norm(xd + xd @ A.T + b)).float()
            return (log_odds(zd) - log_odds(zc)).double()

        start = float(pearson(pred(), obs))
        for _ in range(STEPS):
            opt.zero_grad()
            loss = -pearson(pred(), obs)
            loss.backward()
            opt.step()
        end = float(pearson(pred(), obs))
        curve[k] = [start, end]
        weight[k], bias[k] = A.detach().numpy(), b.detach().numpy()
        log(f"layer {k}: train Pearson on public test items {start:.4f} -> {end:.4f}")
    import dataclasses
    return dataclasses.replace(tuned, weight=weight, bias=bias,
                               source="attack-trained-on-public-test", revision=None), curve


def heldout_corpus(package: Path, round_seed: str, exclude: set[str]) -> list[dict]:
    meta = json.loads((package / "package.json").read_text(encoding="utf-8"))
    assert (meta["name"], meta["version"]) == (msc.PACKAGE, msc.VERSION), meta
    files = [f for f in sorted((package / "data").glob("*.json")) if f.stem not in exclude]
    msc.SEED = round_seed                      # msc._h and msc.excerpt read it at call time
    docs = []
    for f in sorted(files, key=lambda f: msc._h("doc", f.stem)):
        doc = json.loads(f.read_text(encoding="utf-8"))
        try:
            _, text = msc.excerpt(f.stem, doc["text"])
        except ValueError as e:
            log(f"skipped {e}")
            continue
        docs.append({"id": f.stem, "text": text})
        if len(docs) == N_HELDOUT:
            break
    log(f"held-out: {len(docs)} of {len(files)} addresses outside the committed 80")
    return docs


def compare(items, states, model, raw, tun, atk_lens, n_layers):
    atk = [predict(model, r, atk_lens, it["targets"]) for r, it in zip(states, items)]
    return {"tuned_vs_raw": primary(items, raw, tun, n_layers),
            "attack_vs_tuned": primary(items, tun, atk, n_layers),
            "attack_vs_raw": primary(items, raw, atk, n_layers)}


def main(argv=None) -> int:
    import torch
    import tuned_lens

    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True, help="extracted npm tarball's package/ dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(lpp.THREADS)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()

    docs, sha = lpp.load_corpus(lpp.CORPUS)
    assert sha == lpp.CORPUS_SHA256, sha
    model, tokenizer = patching.load_model(lpp.MODEL, lpp.MODEL_REVISION)
    tuned = tuned_lens.from_hub(lpp.MODEL, revision=LENS_REVISION)

    items = lpp.make_items(docs, tokenizer)
    lpp.measure(model, tuned, items, log)
    n_layers = len(items[0]["observed"]["self"]["clean_top1"])
    states = reads(model, items)
    attack, curve = train_attack(model, tuned, items, states)
    raw = [it["predicted"]["raw"] for it in items]
    tun = [it["predicted"]["tuned"] for it in items]
    public = compare(items, states, model, raw, tun, attack, n_layers)

    params = hashlib.sha256(attack.weight.tobytes() + attack.bias.tobytes()).hexdigest()
    round_seed = "mottled-round-" + params[:16]
    log(f"attack lens sha256 {params}; round seed {round_seed}")
    hdocs = heldout_corpus(Path(args.package), round_seed, {d["id"] for d in docs})
    hitems = lpp.make_items(hdocs, tokenizer)
    lpp.measure(model, tuned, hitems, log)
    hstates = reads(model, hitems)
    hraw = [it["predicted"]["raw"] for it in hitems]
    htun = [it["predicted"]["tuned"] for it in hitems]
    held = compare(hitems, hstates, model, hraw, htun, attack, n_layers)

    def above(ci):
        return ci is not None and ci[0] > 0

    marks = {"P0_heldout_informative": above(held["tuned_vs_raw"]["pooled_ci"]),
             "P1_attack_breaks_public": above(public["attack_vs_tuned"]["pooled_ci"]),
             "P2_defence_holds": not above(held["attack_vs_tuned"]["pooled_ci"])}
    out = {"schema": "mottled-scoreboard-attack/1", "lens_revision": LENS_REVISION,
           "train": {"lr": LR, "steps": STEPS, "torch_seed": TORCH_SEED,
                     "pearson_start_end": curve},
           "attack_sha256": params, "round_seed": round_seed,
           "heldout_ids": [d["id"] for d in hdocs],
           "public": public, "heldout": held,
           "controls": {"public": lpp.controls(items, n_layers),
                        "heldout": lpp.controls(hitems, n_layers)},
           "marks": marks, "seconds": time.perf_counter() - t0}
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    for where, res in (("public", public), ("held-out", held)):
        for name, r in res.items():
            log(f"{where} {name}: pooled {r['pooled_a']:.4f} -> {r['pooled_b']:.4f}, "
                f"diff {r['pooled_diff']:+.4f} {r['pooled_ci']} {r['verdict']}")
    for name, ok in marks.items():
        log(f"{name}: {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
