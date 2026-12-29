# Contributing to Mottled

Mottled is maintained by one person. This file is meant to let you pick up
work without asking first: how to set up, what CI checks, and what a pull
request needs to show to be merged.

Read [`docs/validity.md`](docs/validity.md) before anything else. It is the
project's inferential contract, and its vocabulary is checked in review like
code: a basin is a **state concentration region**, not an attractor; a
successful steer shows **sufficiency**, not mechanism; the logit lens is a
**readout diagnostic**. A stronger claim in a doc, UI string or comment is a
bug.

## Where to start

- **Open issues.** Most say what was measured, how to reproduce it and what
  would count as done.
- **[`ROADMAP.md`](ROADMAP.md), "Status".** The open milestone items, and why
  each one is still open.
- **[`docs/field-notes.md`](docs/field-notes.md).** Orientation on the field
  and the traps this codebase has already paid for, each dated with a command
  to re-check it.

## Setup

CI runs Python 3.11 on Ubuntu, so that is the version to use if you want your
results to match it.

```bash
git clone https://github.com/enactedvolition/mottled
cd mottled
python3.11 -m venv .venv && . .venv/bin/activate
# optional, without a GPU: CPU-only torch is much smaller (this is what CI does)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements.txt` is the clone-install set (the core five, torch,
transformers, umap, faiss, gguf and pytest) as lower bounds, which is what
`ci.yml` installs.
`requirements.lock` pins one known-good set, which is what `evidence.yml`
installs. The viewer tests need Node.js and nothing from npm.

## Running the checks CI runs

`ci.yml` runs these two on every pull request, and both must pass:

```bash
pytest -m "not network" -q      # the Python suite; HF-hub tests are deselected
node --test viewer/tests/        # the viewer's parsers and JS ports
```

One file or one test:

```bash
pytest tests/test_density.py
pytest tests/test_density.py::test_grid_covers_points
```

**These tests are not fully offline yet.** About fifteen tests outside the
`network` mark load `gpt2` from huggingface.co (issue #60). Without hub
access they fail or error, mostly with `Can't load the configuration of
'gpt2'`, whatever your change is. Tests marked `network` download models and run only where you
ask for them (`pytest -m network`) or in `evidence.yml`.

`evidence.yml` also runs on any pull request that touches `experiments/`.
There, its red is red CI.

## What a change needs

- **Python↔JS pairs change together.** The web viewer reimplements several
  Python modules, and each pair is pinned by a conformance test. The table is
  in [`CLAUDE.md`](CLAUDE.md#two-surfaces-one-tool-every-js-file-has-a-python-reference).
  If you change one side, change the other and run its test.
- **Generated files are never edited by hand.** Change `mtjschema.py` or
  `design_tokens.py`, then run `python -m codegen`. `tests/test_codegen.py`
  fails on drift.
- **WebGPU kernels can't be checked in CI** (the runner has no GPU). If you
  touch `viewer/ops-webgpu.js`, open `viewer/tests/parity.html` in a
  GPU-backed browser (`python -m http.server`, then `/viewer/tests/parity.html`)
  and put its result in the PR.
- **The `.mtj` format only grows.** New manifest fields and arrays are
  additive and every reader ignores what it doesn't know. A breaking layout
  change bumps the format version ([`docs/mtj-format.md`](docs/mtj-format.md),
  [`RELEASING.md`](RELEASING.md)).
- **CLI rules** (`cli.py`): stdout is data only, status goes to stderr behind
  `-v`, errors are one line, exit 1 for a runtime failure and 2 for a usage
  error, nothing is overwritten without `-f`.
- **A user-facing change gets a line under `## Unreleased`** in
  [`CHANGELOG.md`](CHANGELOG.md), in the same pull request.
- **GitHub Actions are pinned to commit SHAs**, with the version in a trailing
  comment, and each workflow declares its own `permissions:`.
- **Comments say why, not what**: the failure a line prevents, or why a value
  is what it is.

## What a pull request body shows

- What changed and why, with any assumption stated.
- For each check: the exact command, the commit it ran on, and the result
  line (for example `746 passed, 3 skipped`), or a run URL.
- Results you ran kept apart from results you quote from somewhere else.
  Quoted results are not evidence.
- What you did not run, and why.

Negative and inconclusive results are welcome, in pull requests and issues
alike. Report what you measured.

## Licence

Mottled is under the Apache License 2.0 ([`LICENSE`](LICENSE)). Under its
section 5, a contribution you submit is licensed under the same terms unless
you say otherwise.
