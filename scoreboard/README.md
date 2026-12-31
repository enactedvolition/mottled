# Mottled lens scoreboard: entry kit

Draft. Nothing here is public yet, and no round is open.

## What an entry is

A lens for GPT-2 small (revision `607a30d7`) in the tuned-lens format: a
directory with `config.json` and `params.pt`, one affine translator per layer
0 to 11, width 768. `python -m tuned_lens train` from the `tuned-lens` package
writes this format, and so does `experiments/jacobian_lens.py`. Affine only: a
free-form lens could win by running the rest of GPT-2.

## How it is scored

The score is the registered primary cell of
`experiments/lens_patch_predictiveness.py`. Each item's residual state is
replaced at one layer by another passage's state. The score is the Spearman
rho between the change the lens reads off that state and the change GPT-2's
own output shows, in log-odds of the clean top-1 token. It is averaged over
layers 1 to 11 on test documents, with a paired 95% cluster-bootstrap interval.

**An entry counts only if its interval against the raw logit lens lies
entirely above 0.** Entries that count are ranked by pooled rho. Two entries
share a rank unless the interval of their difference excludes 0.

## Rounds

The committed corpus (`experiments/sotu_corpus.jsonl`) is public, so a score
on it is never ranked: a lens trained on its test split scored a perfect 1.000
there and lost to the tuned lens on held-out text. Ranked scores come from a
held-out round. Its seed is published only after entries close, and it picks
80 addresses outside the committed 80 and cuts them with that seed.

## Score a lens yourself

```bash
pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu
python -m experiments.score_lens --lens path/to/lens --out score.json            # public split
python -m experiments.score_lens --lens path/to/lens --round SEED \
    --package path/to/datasets-sotu/package --out score.json                     # a round
```

The SOTU package is `@stdlib/datasets-sotu@0.2.3` from the npm registry,
tarball sha256 `ab03f909e80b99afe2aa74474f7ca53e976982efa9f8c77f2bf3c34f179c85c9`.
Extract it into an empty directory; only its `data/*.json` and
`package.json` are read. A run takes about 8 to 10 minutes on a 4-core CPU.
It exits 1 if the experiment's controls fail. Two runs of the same lens agree to
about 1e-5 in pooled rho, not exactly, so a tie at that level is a tie.

`score.json` holds the entry's pooled rho, the raw and tuned lenses' on the same
items, its difference from each with intervals, `counts` (the rule above),
the controls, and the lens's sha256.
