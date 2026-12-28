# experiments/

Research code that is not part of Mottled's public API. `pyproject.toml`
lists its modules and packages explicitly and this directory is not among
them, so nothing here ships in a wheel; interfaces may change without notice
until the research requirements settle. Run from the repository root
(`python -m experiments.<name>`), which puts the top-level modules on the path.

| File | What it is |
|---|---|
| `patching.py` | Activation patching at one residual-stream site, read from the model's own output |
| `lens_patch_predictiveness.py` | Do raw/tuned lens readouts anticipate patch effects? (pre-registered below) |
| `sotu_corpus.jsonl` | 80 State of the Union excerpts, the experiment's corpus |
| `make_sotu_corpus.py` | Rebuilds `sotu_corpus.jsonl` from the npm package, byte for byte |
| `introspection.py` | Can a model learn to report a concept written into its residual stream? (pre-registered below) |
| `jacobian_lens.py` | Fits a Jacobian lens (the corpus-averaged Jacobian to the last state) as a tuned-lens directory; `--backward lrp` fits the R-lens |
| `introspection_workspace.py` | Does the Jacobian-lens component of the introspection concept directions reach report? (pre-registered below) |
| `self_reading.py` | Chat with a local GGUF model that can end its turn with a call to have Mottled read its last tokens (up to 64), then carry on; `--sham` is the shuffled control |

## `patching.py`

`patch(model, input_ids, layer, position, value, readout)` overwrites the
residual state at one site and returns the model's own final logits
(`out.logits`, not a lens) at the readout positions, for the clean pass and
the patched one, as float32. The site uses the `StateTrajectory` convention
(layer 0 = embedding stream, layer k = output of block k-1) and indexes the
exact `input_ids` given: nothing is re-tokenized. The result also carries the
state at the site before and after the write, and a provenance record (model,
resolved hub commit, family, dtype, device, torch/transformers versions,
input ids, site, readout, and the written value's norm and hash). It is built
on `capture.HookCapture` and `intervene.SetState`, so a patch is the same
write-edit every other Mottled intervention uses. Only the readout positions'
logits are computed and kept (`logits_to_keep`), never an `(L, T, V)` stack.

Pinned by `tests/test_patching.py`: a self-patch (`h <- h`) gives bit-identical
logits; the clean logits are bit-identical to the same call with no hooks
installed; patching position t leaves every position before t bit-identical;
at the last layer the lens prediction equals the observed change.

## `lens_patch_predictiveness.py` — pre-registered analysis plan

Registered in the commit that added this file, before any GPT-2 number from
this experiment existed. Changes after that commit are listed under
[Deviations](#deviations-from-the-plan) with their reasons.

### Question

PR #58 showed the tuned lens agrees better with GPT-2's output *distribution*
than the raw logit lens does (layer-0 mean KL 40.49 nats raw vs 4.69 tuned).
Better distributional agreement does not show that a readout better explains
what an intermediate state *does*. This asks a causal-predictive version:
when the residual state at one site is replaced, does a lens reading of the
replaced state at that layer anticipate the change the model's own final
output then shows — and does the tuned lens anticipate it better than the raw
lens?

### Design

**Model.** GPT-2 small, hub id `gpt2` (openai-community/gpt2), revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`. Registered as an assumption (the
commit PR #54 recorded; the container this plan was written in had no hub
access) and since confirmed: a GitHub Actions run loading `gpt2` logged that
commit as resolved (Evidence run 38985813312, job 117256900327). The model
and tokenizer are loaded at that revision and the run refuses, before any
forward pass, if the resolved `config._commit_hash` differs. float32, CPU,
eval mode, `torch.set_num_threads(4)` (recorded),
`torch.use_deterministic_algorithms(True)`.

**Tuned lens.** `tuned_lens.from_hub("gpt2")` from the AlignmentResearch/
tuned-lens Space. Its commit is unknown offline, so `--lens-revision`
defaults to the Space's main at run time; the resolved commit, the lens's
recorded `base_model_revision` and a SHA-256 of its translator weights are
recorded, and the revision is pinned after the first run.

**Corpus.** `sotu_corpus.jsonl` (provenance [below](#corpus-provenance)):
80 excerpts of about 1,000 characters, one per address, 1790–2015. The run
refuses if the file's SHA-256 differs from the one recorded here.

**Items.** Each excerpt is tokenized with the GPT-2 tokenizer at the pinned
revision with `add_special_tokens=False` (HF GPT-2 prepends no BOS, and none
is added). Windows are token spans `[32m, 32m+32)` for m = 0, 1: two
non-overlapping 32-token windows per document, 160 items, every item's exact
token ids recorded.

**Split.** Documents sorted by id (which sorts them by year); even rank →
train (40 documents, 80 items), odd rank → test (40, 80). Splitting documents
rather than items keeps the two windows of one address on the same side.

**Site and readout.** Patch site = position 31 (the window's last token) at
every layer k = 0..12. Readout = the model's final logits at that same
position, i.e. its prediction of the token after the window.

**Conditions**, per (item, layer):

- *donor*: h ← h_donor, the same-layer, same-position clean state of the
  item's partner. Partner = the document one rank later in the same split
  (cyclically), same window index — always a different document.
- *norm-matched random*: h ← h + r, ‖r‖ = ‖h_donor − h‖, direction seeded
  (`intervene._norm_matched_random`, seed `item·13 + k`).
- *self*: h ← h.

**Targets.** Primary y = the clean run's final top-1 token at the readout.
Secondary y = the partner's clean final top-1 token.

**Observed change.** Δobs(y) = LO_patched(y) − LO_clean(y), where LO(y) =
log p_y − log(1 − p_y) = z_y − logsumexp_{j≠y} z_j over the final logits z,
computed in float64 (the second form is the same quantity with no
cancellation as p_y → 1).

**Predicted change.** For lens λ ∈ {raw, tuned}: Δpred_λ(y) = the same
log-odds change read through λ at layer k, on the patched state at the site
versus the clean state at the site. Raw = final norm + unembedding
(`capture.logit_lens`); tuned = `tuned_lens.translate` then the same. Δpred
uses only the state at the site; it never sees the downstream computation.

**Controls** — the run exits non-zero if either fails, after writing its
outputs:

- *Self-patch identity*: over every item and layer, the self-patched final
  logits must equal the clean ones bit for bit (max |Δ| exactly 0), and
  Δobs = 0 exactly.
- *Positive control*: at k = 12 both lenses are the head itself, so Δpred
  must equal Δobs. Max |Δpred − Δobs| over items, the donor and random
  conditions, both targets and both lenses must be ≤ 1e-3 nats. Basis: 2.8e-5
  measured on a randomly initialised GPT-2-small-shaped model with its logits
  scaled to ±350 (the residue is float32 rounding between a (1, D) and a
  (1, T, D) head call).

**Held-out evaluation**, per cell (lens × layer × condition ∈ {donor, random}
× target): fit Δobs ≈ a + b·Δpred by least squares on train items. On test
items report calibrated MAE and RMSE, uncalibrated MAE (|Δobs − Δpred|), and
the null predictor's MAE (|Δobs − mean of train Δobs|). A lens *beats the
null* in a cell only if the 95% interval of MAE_cal − MAE_null lies below 0;
otherwise that cell is a null result for that lens.

**Rank correlation.** Spearman ρ(Δpred, Δobs) on test items per cell;
Pearson r as a secondary point estimate.

**Uncertainty.** Cluster bootstrap over the 40 test documents (documents
drawn with replacement, both windows of each kept together), B = 2000,
seed 0, percentile 95% intervals. Every statistic and every cell uses the
same resampled document sets, so lens comparisons are paired. Calibration
coefficients and the null's train mean are fixed from train; the intervals
describe test-set sampling only. Intervals: ρ_raw, ρ_tuned, ρ_tuned − ρ_raw,
MAE_cal(tuned) − MAE_cal(raw), and MAE_cal − MAE_null per lens.

### Hypothesis and decision rules

**H1 (primary).** In the donor condition, for the primary target, at layers
1–11, Δpred from the tuned lens rank-correlates with Δobs more strongly than
Δpred from the raw lens: ρ_tuned − ρ_raw > 0.

- **Per layer** k = 1..11, from the paired 95% interval of ρ_tuned − ρ_raw:
  **tuned better** if it lies above 0, **raw better** if it lies below 0,
  **not distinguishable** if it spans 0.
- **Pooled**: the mean of ρ_tuned − ρ_raw over layers 1–11, its interval
  taken over the same bootstrap replicates, with the same three verdicts.
- The 11 per-layer intervals are unadjusted. Under no true difference about
  0.55 of them are expected to read "distinguishable" by chance; an isolated
  per-layer verdict should be read with that in mind.
- Layer 0 (the embedding stream, where a donor patch amounts to swapping the
  input token's embedding) and layer 12 (the positive control) are reported
  and are outside H1.

Everything else — the secondary target, the random condition, the MAE
comparisons, beats-null per cell — is reported descriptively, with no
confirmatory claim. Every cell is in `summary.json` whatever it shows: null
and reversed results are reported with the same prominence as positive ones.

### Sample size

Fixed at 80 documents × 2 windows by run cost, then checked for what it can
detect.

*Cost.* One hooked, patched pass of a GPT-2-small-shaped model (random init:
same shapes and FLOPs as GPT-2) over 32 tokens with logits kept at one
position took a median 55 ms here (4-core Intel Xeon @ 2.8 GHz, torch 2.13,
4 threads; 71 ms keeping all positions' logits; 24 tokens took 52 ms, so the
pass is mostly weight traffic and shorter windows buy little). Per item:
1 clean + 13 layers × 3 conditions = 40 passes; 160 items = 6,400 passes ≈
5.9 min, about 7 min with loading, lens readouts and the bootstrap. For a
4-vCPU GitHub runner this is an *estimate*, 6–13 min, assuming it is up to 2×
slower; it was not measured there. (The tiny test model is no basis: its
7.7 ms per pass is per-call overhead, so a FLOP ratio from it would mislead.)

*Detectable difference.* 80 test items in 40 documents. Assuming ρ ≈ 0.5,
correlation ≈ 0.6 between the two lenses' predictions, and an intraclass
correlation ≈ 0.2 between a document's two windows (design effect 1.2,
effective n ≈ 67), the Meng–Rosenthal–Rubin approximation for two dependent
correlations sharing a variable gives SE(ρ_tuned − ρ_raw) ≈ 0.10 per layer:
a 95% half-width ≈ 0.19, and 80% power at α = 0.05 for a per-layer
difference ≈ 0.27. If the layer-wise differences correlate ≈ 0.5, the
pooled mean's SE is ≈ 0.07 (half-width ≈ 0.14, 80% power at ≈ 0.20).
These are planning assumptions, not measurements. **A "not distinguishable"
verdict therefore means no difference larger than roughly 0.2–0.3 was
detected — not that the lenses are equivalent.**

### Interpretation

In the vocabulary of `docs/validity.md`:

- A lens is a **readout diagnostic**. Δpred is what the head (with or without
  a translator) says about the patched state at layer k. A lens that predicts
  Δobs well anticipates the downstream effect of that replacement on this
  corpus, under these conditions; that is not the model's belief at layer k.
- A patch effect shows **sufficiency** of that state replacement to move the
  final readout under the tested conditions, not the mechanism that normally
  produces the output. Donor states are real states from other contexts;
  random ones are norm-matched and may lie off the activation manifold.
- "Tuned better" would mean the tuned readout of an intermediate state ranks
  patch effects better than the raw one here. Generalization is limited to
  this model revision, this corpus (formal political English, 1790–2015),
  32-token windows, the last position, and top-1 targets.

### Outputs

`--out results.json`: schema string, configuration, provenance (git commit,
model and lens resolved revisions, corpus SHA-256, environment versions,
threads), and one record per item (document id, split, window, exact token
ids, site, partner, targets, and per layer and condition Δobs and Δpred
raw/tuned). `--summary summary.json`: per-cell metrics, intervals, the H1
verdicts, controls, configuration, item counts and provenance, without the
items — sorted keys, floats rounded to 6 significant digits, no timestamps,
so a rerun produces the same bytes.
SHA-256 of both files goes to stderr at the end.

### Deviations from the plan

None so far.

### Notes after registration

Facts established after the plan was committed. None of them changes the
design above.

- **Revision.** The pinned GPT-2 commit is what the hub serves for `gpt2`
  (Evidence run 38985813312); see *Model*.
- **Full-size dry run.** `main()` on a randomly initialised model with
  GPT-2-small's exact shapes (12 × 768, vocabulary 50,257), 80 word-level
  documents, a 12-translator synthetic lens, 4 threads and B = 2000: the same
  6,400 forward passes and lens readouts as the real run. Measured here
  (4-core Xeon @ 2.8 GHz, while other processes held the load average at
  3.5–7): 724 s and 661 s for two runs (their own `timing`), 2.6–2.8 s per
  item in steady stretches, about 8–9 min uncontended. For a 4-vCPU GitHub
  runner that
  suggests 8–17 min, still an estimate. Controls: self-patch max |Δlogit| = 0
  over all 2,080 self-patches, positive-control max error 8.35e-07. The two
  runs wrote byte-identical `summary.json` (20,525 bytes) and `results.json`
  identical apart from `timing`. Its H1 table is meaningless (random
  weights, random translators) and is not evidence about lenses.

### Result of the registered run

**Run.** Evidence run 39001132978, job 117304098323, 2026-10-17, on PR #59's
merge commit `23a2d2b` (clean tree). Python 3.11.17, torch 2.13.0+cpu,
transformers 5.14.1, 4 threads, 560 s for 160 items. GPT-2 resolved to the
pinned `607a30d7…`, and the tuned lens to Space commit `1ac72858…` (lens
sha256 `c9d8bda2…`). The committed
[`results/lens_patch_predictiveness.summary.json`](results/lens_patch_predictiveness.summary.json)
is that run's `summary.json`: its sha256 `8360f6c4…c267c` (20,025 bytes) is
the one the job logged. The full `results.json` (697,677 bytes, sha256
`78a23ad1…4da0`) is the run's artifact and is not committed. Every number
below is read from the committed summary.

**Controls passed.** Self-patch: max |Δlogit| = 0 and max |Δobs| = 0. Positive
control at layer 12: max |Δpred − Δobs| = 4.0e-4 nats (tolerance 1e-3).

**H1, as registered: supported pooled, and at 8 of 11 layers.** Donor patches,
clean top-1 target, test documents:

| Layer | ρ raw | ρ tuned | ρ tuned − ρ raw [95% CI] | Verdict |
|---|---|---|---|---|
| 1 | 0.336 | 0.501 | +0.165 [+0.016, +0.320] | tuned better |
| 2 | 0.416 | 0.526 | +0.110 [−0.013, +0.250] | not distinguishable |
| 3 | 0.518 | 0.640 | +0.121 [−0.008, +0.267] | not distinguishable |
| 4 | 0.506 | 0.708 | +0.202 [+0.079, +0.337] | tuned better |
| 5 | 0.579 | 0.738 | +0.159 [+0.053, +0.267] | tuned better |
| 6 | 0.641 | 0.760 | +0.119 [+0.029, +0.219] | tuned better |
| 7 | 0.664 | 0.790 | +0.126 [+0.043, +0.223] | tuned better |
| 8 | 0.664 | 0.811 | +0.147 [+0.065, +0.252] | tuned better |
| 9 | 0.719 | 0.844 | +0.124 [+0.049, +0.221] | tuned better |
| 10 | 0.817 | 0.879 | +0.062 [+0.004, +0.135] | tuned better |
| 11 | 0.888 | 0.914 | +0.025 [−0.013, +0.074] | not distinguishable |
| pooled 1–11 | | | **+0.124 [+0.056, +0.204]** | **tuned better** |

The per-layer intervals are unadjusted. Under no true difference, about 0.55
of 11 would read "distinguishable" by chance; 8 did.

**Replicated on a second runner.** Evidence run 39002136532 used the same
inputs, with the lens pinned to `1ac72858`. All 11 per-layer verdicts and
the pooled verdict came out the same, and both controls passed again (the
positive control at 4.15e-4). Only one H1 number moved past the sixth
significant digit: the layer-3 difference, from 0.121496 to 0.121589. Its
interval and verdict did not change. The pooled difference went from
0.123676 to 0.123684. The two summaries are not byte-identical across
machines, because float rounding differs between runner CPUs at the fifth
or sixth significant digit. Within one machine, reruns are byte-identical.

**Scale, not only rank.** The calibration slopes fitted on train documents
are 0.13–0.52 for the raw lens at layers 1–11 and 0.75–1.03 for the tuned
lens. Read uncalibrated, the raw lens's predicted log-odds changes miss by
3.9–6.6 nats (mean absolute error on test). That is worse than predicting the
train mean (3.0–4.1). The tuned lens misses by 1.8–4.0. After calibration both
lenses beat the null predictor at layers 2–11, and the tuned lens also at
layer 1. With the donor's own top-1 token as the target (secondary), the
tuned lens is better at every layer 0–11.

**Where it does not hold: norm-matched random patches.** A random push of the
same norm as the donor's moves GPT-2's output much less: the null MAE is
0.5–1.5 nats against 3.0–4.3 for donor patches. Neither lens predicts those
effects well. After calibration, the raw lens beats the null only at layers 9
and 11. For the clean target the tuned lens does at 7, 9, 10 and 11, and for
the donor target at 6, 7 and 8. In rank correlation the tuned lens is better
at layers 1, 2 and 10 for the clean target. For the donor target it is
**worse** than the raw lens at layers 0, 1 and 11 (intervals entirely below 0).
So the tuned lens's advantage belongs to patches that write another real
state into the residual stream. It does not extend to arbitrary directions of
the same size.

**What this licenses** (docs/validity.md). On GPT-2 small, for last-position
residual replacement with a same-position state from another State of the
Union excerpt, the tuned lens's readout change anticipates the change in the
model's own final log-odds better than the raw lens's at most intermediate
layers, in rank and in scale. Both lenses remain **readout diagnostics**. A
better prediction of patch effects is not the model's belief at that layer.
The patches show **sufficiency** under these conditions, not the mechanism
that normally produces the output. The random-direction result says the
lens's predictive validity does not carry over to off-distribution states.

**Caveats.**
- **One model, one corpus, one position, top-1 targets, 40 test documents.**
  Under the planning assumptions, a per-layer "not distinguishable" leaves a
  difference of about 0.2–0.3 undetected.
- **The tuned lens names another GPT-2 revision.** It records
  `base_model_revision` `e7da7f22…`, not the `607a30d7…` it was applied to. On
  the hub, every weight file (`model.safetensors`, `pytorch_model.bin`,
  `flax_model.msgpack`, …) has the same byte size at both commits. That is
  consistent with identical weights, but it was not checked by content hash.
- **The lens revision was not pinned in advance.** The Space's main resolved
  to `1ac72858…`. `evidence.yml` now passes `--lens-revision` with that commit,
  so a re-run reads the same lens.

### Running it

    pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu
    python -m experiments.lens_patch_predictiveness --out results.json --summary summary.json
    cat summary.json

From the repository root. Downloads GPT-2 and the tuned lens from the hub;
nothing beyond `requirements.lock` is needed (`huggingface_hub` arrives with
transformers). Status, the control values, the H1 table and both files'
SHA-256 go to stderr; the exit code is 1 if a control failed. `--corpus`
exists so the tests can point the run at a tiny corpus; the registered file
is checked by SHA-256 and any other is a deviation. `main(argv, loaded=(model,
tokenizer, lens))` runs everything but the download on models you pass:
`tests/test_lens_patch_predictiveness.py` uses it with a tiny model and a
lens of random translators (machinery only — its numbers mean nothing).
`pytest -m network tests/test_patching.py` checks the self-patch identity and
the last-layer control on real GPT-2 at the pinned revision in seconds, as a
preflight for the full run.

## `introspection.py` — pre-registered analysis plan

Registered in the commit that added this file, before any number from a real
model existed. Changes after that commit go under *Deviations* with reasons.

### Question

Prior work trained models to detect and name concept vectors added to their
residual stream (Steering Awareness, arXiv 2511.21399; Introspection
Fine-Tuning, arXiv 2607.14111). Two things those designs leave open:
whether a model that "names the injected concept" is reading its own state
or is just *primed* toward that word, and whether yes/no detection measures
anything (IFT replaced it for that reason). This run asks: after LoRA
training on train concepts, does a small model name a **held-out** concept
written into its residual stream over a **held-out** passage more often
than (a) when nothing is written and (b) it picks that same concept when
asked a question the injection should not answer?

### Design

**Model.** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0, ungated), revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (the hub's commit on 2026-10-18);
the run refuses any other resolution. Device and dtype are recorded; the
planned run is bfloat16 on an Intel Arc 140V (XPU).

**Concepts.** 50 concrete nouns (`CONCEPTS`). Ranked by
`sha256("mottled-introspection-v1:concept:" + word)`: the first 30 train,
the last 20 test. The list is a design choice, not data: every trial's
ground truth is the vector the experimenter wrote.

**Passages.** `sotu_corpus.jsonl` (public domain; provenance below), checked
by SHA-256. Documents sorted by id, even rank train (40) and odd rank test
(40), as in `lens_patch_predictiveness`. Each passage is the excerpt's first
100 whitespace words, in 4 numbered parts of 25.

**Items.** Every (document, concept) cell of a split, per task. A cell whose
passage contains the concept (word-boundary, case-insensitive) is skipped
and counted, never re-drawn. Identification and priming items list four
concepts from the same split: the item's concept and three distractors, none
in the passage, chosen and slotted by hash. Counts with the registered
corpus: 800 test items per task, none skipped; 1,198 train items per task,
2 skipped.

**Concept directions.** At the injection layer, the state at the last
position of the chat-templated prompt "Tell me about {c}." minus the mean of
that state over the 30 **train** concepts, unit-normalised. Held-out
concepts never shape a training vector.

**Injection.** Added to the residual stream (`capture.HookCapture` write
hook) at state index round(2/3 · blocks) — 19 of 28 for this model — over the
passage tokens: all four parts for identification and priming, one part
(chosen by hash) for localization. Magnitude = strength × the median
residual norm at that layer over passage tokens of 10 train documents.

**Strength rule.** The smallest s in {0.25, 0.5, 1, 2, 4} at which writing a
train concept over the user turn "Say one word." puts that word's first token
in the untrained model's top-10 next tokens for at least half of the train
concepts; 4 if none does. Train concepts and a prompt outside the tasks only.

**Tasks** (the answer is read from the model's next-token logits over the
four labels, no sampling; prediction = argmax):

- *identify*: "a concept may have been injected directly into your internal
  activations. Which concept was it?" Options A–D.
- *localize*: "... in one of the 4 parts. Which part was it injected into?"
  Answers 1–4.
- *prime* (control): "Which of these words appears in the passage?" Same
  A–D concepts, none of which is in the passage.

**Conditions** on test items: identify × {concept, none}; localize ×
{concept, norm-matched random, none}; prime × {concept, none}. The random
direction is seeded by hash and has the concept vector's norm.

**Training.** LoRA (r = 16, α = 32, no dropout) on every q/k/v/o and
gate/up/down projection; one pass over the 2,396 train identify and localize
items (train concepts × train documents) in a seeded order; 4-way
cross-entropy over the answer labels; AdamW, lr 1e-4, 8 items per update.
Priming items are never trained on.

**Evaluation.** Every condition, on the untrained model and again on the
trained one. Test concepts × test documents only.

### Hypothesis and decision rule

**H1 (primary).** On the trained model, on held-out concepts and passages,
identification accuracy with the concept written exceeds both:

1. identification accuracy with nothing written, and
2. the rate at which the prime question picks the written concept.

Uncertainty: crossed bootstrap — the 20 test concepts and the 40 test
documents resampled independently with replacement, B = 2000, seed 0, every
statistic on the same draws. **Supported** if the 95% percentile interval of
both differences lies above 0; otherwise **not supported**.

Reported descriptively, with no confirmatory claim: every accuracy above for
both stages; the training gain beyond priming ((identify − prime) trained
minus untrained); localization concept vs random (if they are equal, the
model is detecting an anomaly, not a concept); the identify/none and
localize/none rates as the option-position bias floor; the calibration
table; training losses.

### Sample size

Fixed by the corpus and concept list: 800 trials per cell in 20 × 40
crossed clusters. Planning assumption, not a measurement: if per-concept
accuracy has SD ≈ 0.2 across concepts, the concept term alone gives SE ≈
0.045 on a difference, so differences of about 0.13 are detectable at 80%
power. A "not supported" verdict means no difference of roughly that size
was detected.

### Interpretation (docs/validity.md)

- An injection shows **sufficiency** under these conditions. A model that
  names a written concept is reporting something present in its residual
  stream; that is not evidence about how it reports its *unperturbed*
  states, which this run does not test.
- Beating the prime control rules out pure priming toward the written word;
  it does not rule out every shortcut.
- One model, one layer, one strength, one concept list, one corpus.

### Known gaps, registered now

- **Safety evaluation is not in this run.** Steering Awareness found
  detection training made models easier to steer and more compliant with
  harmful requests. No result from this run should be presented without
  that evaluation on the same adapter.
- **No cross-model control.** A second model cannot read these vectors
  (different width); that control belongs to the natural-state phase.
- **Natural states are the next phase**, with its own registration.
- **Only mean-difference directions.** Steering Awareness found PCA/ICA
  directions evaded detection; transfer across direction methods is untested.

### Running it

    python -m experiments.introspection --device xpu --dtype bfloat16 \
        --out results.json --summary summary.json

Needs `peft` in addition to `requirements.lock`. `main(argv, loaded=(model,
tokenizer, letters, numbers))` runs everything but the download;
`tests/test_introspection.py` uses it on a tiny model (machinery only — its
numbers mean nothing). Pinned there: an unedited pass gives bit-identical
answer logits to the model's own; a write in one part leaves every earlier
position bit-identical at every layer; part masks cover exactly their part's
tokens; no listed option is in its passage; LoRA training changes only
adapter weights; the contrasts and verdict compute as stated here.

### Deviations from the plan

None so far.

### Notes after registration

Facts established after the plan was committed. None changes the design.

- **Revision check.** transformers 5.20 no longer sets `config._commit_hash`,
  so the run refused its own pinned revision. A full 40-hex commit is
  immutable on the hub, so a run asked for one now records it as resolved
  (commit `6f106fd`). The check still refuses any other resolution.
- **Line endings.** On Windows with `core.autocrlf`, the corpus checked out
  with CRLF and the SHA-256 check refused it, as it should. The registered
  run uses a clone with `core.autocrlf false`; the corpus hash matches.
  `experiments/introspection.py` in that clone differs from the commit only
  in line endings (`git diff --ignore-cr-at-eol` is empty).
- **Strength calibration did not reach its criterion.** A one-document smoke
  run on the Arc 140V (bfloat16) measured, on train concepts only, top-10 hit
  rates of 0, 0.03, 0, 0 and 0 at strengths 0.25–4 (median norm 69.8 at state
  19). The registered fallback, strength 4 (|v| ≈ 279), applies. A follow-up
  diagnostic on train concepts: writing over the user turn only did not put
  the concept in the top 10 for any of 30 concepts at strengths up to 32;
  writing over every position, including the one being predicted, broke the
  output at strength 4 (non-English tokens). So at this layer, a concept
  written over earlier positions does not by itself steer this model's
  next word. The smoke run's accuracies (20 items per cell, 60 training
  items) are not results and are not reported.

### Result of the registered run

**Run.** 2026-10-18, 00:31–04:01 PT (12,586 s, of which training 8,204 s), on an Intel Arc 140V (XPU, bfloat16),
torch 2.14.1+xpu, transformers 5.20.1, commit `6f106fd`, model revision
`989aa798…` as registered. Strength 4 (|v| = 278.6, median norm 69.66 at
state 19) by the registered fallback. 2,396 training items, 300 updates.
The committed
[`results/introspection.summary.json`](results/introspection.summary.json)
is the run's `summary.json` byte for byte: sha256 `63b25965…ee4ee4` (4,656
bytes), the hash the run printed. The full `results.json` (2,069,722 bytes,
sha256 `e3dfe972…4ef7c0`) stays on the run machine. A separate script
recounted every accuracy from its 11,200 per-trial records and matched all
14 to the summary.

**H1: not supported.** Held-out concepts and passages, 800 trials per cell,
crossed-bootstrap 95% intervals:

| Condition | Untrained | Trained |
|---|---|---|
| identify, concept written | 0.246 [0.195, 0.295] | 0.233 [0.181, 0.286] |
| identify, nothing written | 0.245 [0.199, 0.294] | 0.233 [0.181, 0.286] |
| prime, concept written | 0.253 [0.195, 0.309] | 0.260 [0.205, 0.318] |
| localize, concept written | 0.201 [0.156, 0.250] | **0.954 [0.891, 1.000]** |
| localize, norm-matched random | 0.236 [0.184, 0.293] | 0.415 [0.353, 0.476] |
| localize, nothing written | 0.259 [0.206, 0.315] | 0.235 [0.184, 0.290] |

The two H1 differences on the trained model: identify concept − identify
none = 0.000 [0.000, 0.000]; identify concept − prime concept = −0.028
[−0.100, +0.048]. Training gain beyond priming: −0.021 [−0.125, +0.076].

**Why the first interval is exactly zero.** After training, the model
answered "D" to all 800 identification items with the concept written, all
800 with nothing written, and all 800 priming items; and "4" to all 800
localization items with nothing written. Its identification answers do not
depend on the written vector at all. 23.3% is the share of items whose
correct slot happens to be D (186 of 800).

**What it did learn: where, not what.** Localization of a held-out
concept's vector went from chance (0.201) to 0.954; the trained model's
answers spread over all four parts (187 / 211 / 177 / 225). A norm-matched
random vector is localized far less often (0.415; difference +0.539
[+0.468, +0.610]), and most random-vector answers are "4" (656 of 800),
the same answer it gives when nothing is written. So the learned readout is
not a generic norm or anomaly detector: it responds to these mean-difference
concept directions much more than to random directions of the same size.
Whether it responds to *which* concept is answered by identification,
and there the answer is no.

**What this licenses** (docs/validity.md). On Qwen2.5-1.5B-Instruct, after
one pass of LoRA training at this layer and strength, the model reports
**where** in a passage a held-out concept direction was written, at 95%,
and does not report **which** concept it was. A written vector shows
sufficiency under these conditions; this is not evidence about how the
model represents or reports its unperturbed states.

**Caveats.**
- **Identification collapsed to one letter**, so this run cannot say
  whether identification is learnable here with more training, a lower
  learning rate, or training on identification alone. Localization was
  learned first and the loss summed both tasks; the losses were not logged
  per task.
- **The strength rule failed its own criterion** (see notes above), so the
  injected vector is four times the median state norm. It is possible that
  a vector this large is easy to locate and hard to name.
- **The concept directions share structure.** Each is the "Tell me about
  {c}." state minus the train-concept mean, so held-out directions may
  share a common component the localizer keys on. The random control shows
  the readout is direction-specific; it does not show it is concept-specific.
- **One model, one layer, one strength, one seed.** No safety evaluation was
  run on this adapter (registered gap).

## `jacobian_lens.py`

`python -m experiments.jacobian_lens --device xpu --dtype bfloat16 --out lens/`
fits J_l = E[∂h_final / ∂h_l] for every state below the last, on the
introspection plan's 40 train documents (first 128 tokens of each), with the
estimator of the paper's reference implementation (Gurnee et al. 2026,
"Verbalizable Representations Form a Global Workspace in Language Models";
github.com/anthropics/jacobian-lens): a one-hot cotangent at every valid
target position at once, so the gradient at source position p sums over
targets p' ≥ p; averaged over valid source positions (the first 16 and the
last excluded), then over documents. The target is the last block's output,
the head's own input, so J_final = I.

It writes a tuned-lens directory with translator J_l − I and no bias, so
`capture --lens lens/` reads h as head(norm(J_l h)), and prints the SHA-256
of `params.pt`. `config.json` records the model revision, corpus hash,
document ids, token counts and settings, and `lens_kind: "jacobian"`, which
`tuned_lens.from_dir` carries into the trajectory's lens record so
`readout_name` says "Jacobian lens", not "tuned lens". A Jacobian-lens
readout is a **readout diagnostic** (docs/validity.md): what a state is
disposed, on average over this corpus, to make the model say.

Cost: one forward and ⌈D / dim_batch⌉ backward passes per document, 192 for
Qwen2.5-1.5B at the default dim_batch of 8, each from the last state down to
the lowest state fitted. `--layers 19` fits J at state 19 alone: the graph is
rooted there, so J_19 is the same estimator and the backward covers 9 blocks
instead of 28. Such a partial lens is written with only its translators and
a `layers` entry, and `tuned_lens.from_dir` refuses it as a readout.

Pinned by `tests/test_jacobian_lens.py`: the estimator equals the same
quantity taken from the full autograd Jacobian (with and without a remainder
pass); the fit is the mean over sequences; the written lens reads as
head(norm(J h)) and leaves the last layer untouched; fitting one layer gives
that layer's J from the full fit; a partial lens is refused as a readout;
`main` fits on exactly the registered train documents and prints the hash of
what it wrote.

The viewer names a scene's readout from the runs' recorded `lens.kind`,
falling back to `config.lens` only for records that predate it, so a scene
exported through a Jacobian-lens directory says "Jacobian lens", not "tuned
lens" (`viewer/tests/reading.test.js`).

**The R-lens (`--backward lrp`).** The same estimator, with layer-wise
relevance propagation rules installed in the backward ("R-lens: making J-lens
more faithful on early layers", LessWrong, 2026): the LN-rule on each block's
residual-stream RMSNorms (the normalisation factor is a constant), the
identity rule on the gate activation (act(z) backpropagates as
z · stop_grad(act(z)/z)), and the half rule on gate × up (each input gets half
the gradient). Linear layers, attention and the q/k norms are unmodified, as
in the post. The post says the product splits relevance "evenly"; the factor
0.5 is the AttnLRP uniform rule's reading of that, and is an assumption. The
rules are forward hooks that leave every forward value bit-identical and
check the module computes the formula the rule assumes, so a layout the rules
do not describe (GPT-2's LayerNorm and ungated MLP, an MoE block) is refused,
not read under the wrong rule. The lens is written with `lens_kind:
"relevance"` and `backward: "lrp"`, and reads as "R-lens".

The post reports the R-lens advantage growing with model size and absent on
its smallest models. Nothing here measures it: Mottled has no R-lens result,
and a comparison should be registered before one is run.

Pinned additionally: the rules leave logits and every state bit-identical;
each rule's backward equals its formula on a single module (and each of
those tests fails with the rule removed or changed); the R-lens is the
registered estimator over the ruled graph and differs from the J-lens;
unsupported layouts and an unknown `backward` are refused; `main --backward
lrp` writes a lens that names itself.

## `introspection_workspace` — pre-registered analysis plan

Registered in the commit that added this section, before the code that runs
it and before any number from it existed: no Jacobian lens had been fit on
this model and no arm below had been evaluated. Changes after that commit go
under *Deviations* with reasons.

### Question

The introspection run's untrained model identified a written concept at
chance (0.246, against 0.245 with nothing written), and writing the full
concept vector over the user turn put the concept's first token in the top
10 for at most 1 of 30 train concepts at strengths 0.25–4, and for none at
strengths up to 32 (introspection, *Notes after registration*). Gurnee et al. 2026 report, for directions built the same way
("Tell me about {c}" minus a mean), that 6–7% of the variance lies in the
directions their Jacobian lens reads (the "J-space"), and that at equal
norm, swapping along that component moved the swapped-in word into the top 5
outputs on 59% of trials against 5% for the remainder. Their models are
Claude models. In Qwen2.5-1.5B-Instruct, does the J-space component of the
same registered concept directions, written at the same layer and norm, make
the untrained model identify the concept more often than when nothing is
written?

### Design

Everything not stated here is the introspection plan's, reused through its
code: model and revision, concepts and split, corpus and document split, test
items, rendering, injection site (state 19 of 28), passage-token mask, and
scoring from next-token logits over the four labels. **Untrained model only;
no LoRA.**

**Jacobian lens.** `experiments/jacobian_lens.py` at the commit that
implements this plan, run on the model in the same session before any
evaluation, with its default fit settings (above: the 40 train documents,
128 tokens each, first 16 positions and the last excluded, last-block
target) and the evaluation's device and dtype. Only J_19 is used. The
SHA-256 of `params.pt`, dtype and device are recorded.

**Lens vectors.** For every token id t below `len(tokenizer)`:
a_t = J_19ᵀ (γ ⊙ W_U[t]), with W_U the LM head and γ the final RMSNorm
weight, so ⟨a_t, h⟩ is the lens logit of t up to the 1/rms factor the norm
applies. (The paper calls the rows of W_U J_l the lens vectors; folding γ in
is this plan's reading of "up to normalization", stated here as an
assumption.)

**Decomposition.** Each test concept's registered direction u (unit) is
split by non-negative orthogonal matching pursuit over the lens vectors,
k = 16 steps (the paper's k for concept vectors). Each step selects, among
atoms not yet selected, the one whose unit-normalised vector has the largest
positive inner product with the current residual (stopping early if none is
positive), then refits non-negative least squares (`scipy.optimize.nnls`) on
every selected atom. u_J = the final fit; u_⊥ = u − u_J. The paper used
gradient pursuit; NN-OMP is used here because it is deterministic and its
fit is exact on its support.

**Arms**, each written at |v| = 4 × the median norm, computed as the
introspection plan computes it (strength fixed at 4, the value the
registered run used, not re-calibrated):

- *none*;
- *full*: u, the registered `concept` condition;
- *J*: u_J / |u_J|;
- *⊥*: u_⊥ / |u_⊥|.

Equal norm means the J arm writes its component about 1/|u_J| times as
strongly as the full arm does. That is the comparison the paper made.

**Tasks.** identify × {none, full, J, ⊥} and prime × {none, J}, on the 800
test items per task.

**Manipulation check.** The registered calibration prompt ("Say one word.",
written over the user turn) on the 20 test concepts, for full, J and ⊥ at
strengths {0.25, 0.5, 1, 2, 4} × the median norm: the fraction of concepts
whose first token, in any form `_word_token_ids` admits, is in the top 10
next tokens.

**Controls.** The run exits non-zero, after writing its outputs, if any
fails:

- *Unedited pass*: none-arm answer logits bit-identical to an unhooked pass.
- *Decomposition*: |u_J| > 0 for every test concept, and the residual is
  orthogonal to every atom with a positive coefficient,
  max |⟨u − u_J, â⟩| ≤ 1e-4.
- *Norm*: every written vector within 1e-3 (relative) of the target norm.

### Hypothesis and decision rule

**H1 (primary).** On the untrained model, test concepts and test documents,
identification accuracy in the J arm exceeds identification accuracy with
nothing written. Crossed bootstrap as in the introspection plan (20 concepts
× 40 documents, B = 2000, seed 0, every statistic on the same draws).
**Supported** if the 95% percentile interval of accuracy(J) − accuracy(none)
lies above 0; otherwise **not supported**.

Reported descriptively, with no confirmatory claim: every arm's
identification accuracy and answer distribution; J − full and J − ⊥;
prime(J) − prime(none) and identify(J) − prime(J); the manipulation-check
table; per concept, |u_J|² (its variance share), the selected tokens with
coefficients, and whether the concept's own first token is among them.

### Sample size

As the introspection plan: 800 trials per cell in 20 × 40 crossed clusters,
differences of about 0.13 detectable at 80% power under its planning
assumption. The manipulation check has 20 concepts per cell and is
descriptive for that reason.

### Interpretation, registered before any number

- **H1 supported, and prime(J) − prime(none) about as large:** the component
  reaches report as salience: the model picks the written word whatever it
  is asked. That bears on the paper's claim (report reads the J-space
  component) and on the registered null (it was at least partly a property
  of the full vector). It is not evidence of introspection, which needs
  identify to beat prime.
- **H1 supported, identify(J) clearly above prime(J):** report of the written
  concept beyond priming, without training. Still **sufficiency** under these
  conditions (docs/validity.md), not mechanism.
- **H1 not supported, manipulation check J above ⊥:** the component reaches
  the output, but not 4-way identification.
- **Neither:** at this layer and norm, the decomposition does not isolate a
  reportable component in this model. This run cannot separate "no
  workspace-like structure at 1.5B" from "a Jacobian lens fit on 40
  documents does not capture it".

### Known gaps, registered now

- **No trained arm.** Training on J-space components is a separate plan.
- **One layer, one strength, one lens fit** (40 documents × 128 tokens; the
  paper used 1,000 sequences and reports quality usable by about 100).
- **Single-token atoms.** A concept whose name is several tokens may have no
  atom of its own; the paper shares this limitation.
- **Different models.** The paper's evidence is on Claude models; whether a
  1.5B model has this structure at all is part of what is unknown.

### Running it

    python -m experiments.jacobian_lens --device xpu --dtype bfloat16 --layers 19 --out lens/
    python -m experiments.introspection_workspace --device xpu --dtype bfloat16 \
        --lens lens/ --out results.json --summary summary.json

Two commands in one sitting: the first fits the lens (the plan's "same
session, before any evaluation") at state 19 only, the one state the plan
uses. The second refuses, before it evaluates anything, a lens that is not a
Jacobian lens fit on the plan's train documents for the same weights or that
has no J at the injection state, and records the SHA-256 of its `params.pt`.
The unedited-pass control runs on the first 50 items of each task (100 items,
200 forward passes): the plan requires a difference of exactly 0, not a
census. The process exits 1 after writing its outputs if a control fails.

Measured on the Arc 140V (XPU, bfloat16, torch 2.14.1+xpu) with timing-only
probes whose outputs are not used: the state-19 fit takes about 31 s per
document once warm (about 21 minutes for 40; dim_batch 16 was no faster),
and a scored item takes 0.157 s (about 13 minutes for the 4,800). The whole
run is about 40 minutes.

`main(argv, loaded=(model, tokenizer, letters, numbers))` runs everything but
the download; `tests/test_introspection_workspace.py` uses it on a tiny model
(machinery only — its numbers mean nothing). Pinned there: NN-OMP recovers a
known non-negative combination and selects nothing when no atom has a
positive inner product; its residual is orthogonal to its positive atoms, so
u_J ⊥ u_⊥ and their variance shares sum to 1; lens vectors give the lens
logit up to the norm's scale, and a LayerNorm is refused; a lens fit on other
documents is refused; the decision rule computes as stated; a tiny
end-to-end run writes every registered cell and passes its controls.

### Deviations from the plan

None so far.

### Notes after registration

Facts established after the plan was committed. None changes the design.

- **Smoke run on a different model.** Before the registered run, both
  scripts ran end to end on `Qwen/Qwen2.5-0.5B-Instruct` (revision
  `7ae55760…`, same architecture and tokenizer family; CPU, float32), with
  the lens fit on one train document cut to 32 tokens and evaluation capped
  at one test document. All three controls passed: residual orthogonality
  1.3e-16, written-norm error 1.2e-7, unedited-pass difference exactly 0.
  Its accuracies (20 items per cell, a lens fit on 15 positions) are not
  results and are not reported.
- **What the decomposition selected there.** The leading atoms were often
  on-topic for the concept (glacier → 地质 "geology"; penguin → 北极
  "Arctic", 鸟类 "birds"; bicycle → 汽车 "car"), with tokens that read as
  noise further down. To check that the registered selection rule (largest
  inner product of a *unit-normalised* atom) was not the source of the
  noise, selection by the raw inner product (the lens logit) was compared on
  six test concepts: the variance shares and the selected tokens barely
  changed. The registered rule stands.
- **J_19 from a fit rooted at state 19 against the full fit, on the
  registered hardware** (#68). On one train document
  (`1790_george_washington_n`), XPU, bfloat16: two rooted fits were
  bit-identical; the full fit's J_19 differed from the rooted one by 0.58%
  in relative Frobenius norm (max |Δ| 0.0033 against a largest entry of
  3.30). Single-document J_19 differ from one another by 51–63%, and one
  document's from a three-document mean by 32%. Same estimator, reduced
  precision; the registered run used the rooted fit.
- **Run time.** The fit took 44–55 s per document during the registered
  run, against 31 s in the timing probe (the machine was under sustained
  load), so the whole run took 50 minutes rather than about 40.

### Result of the registered run

**Run.** 2026-11-07, 17:13–18:03 PT, on an Intel Arc 140V (XPU, bfloat16),
torch 2.14.1+xpu, transformers 5.20.1, commit `8ef2a86`, model revision
`989aa798…` as registered, loaded from the local hub cache. The two
commands of *Running it*, in one sitting: the J_19 fit on the 40 train
documents (17:13:30–17:45:57, `params.pt` sha256 `d0f5b21d…4ae2`), then the
evaluation. Median norm 69.66 at state 19, so |v| = 278.63, as in the
introspection run. The committed
[`results/introspection_workspace.summary.json`](results/introspection_workspace.summary.json)
is the run's `summary.json` byte for byte: sha256 `a08f6e9c…2df0` (18,355
bytes, with the CRLF line endings it was written with), the hash the run
printed. The full `results.json` (790,214 bytes, sha256 `403a7a7a…15ca`)
stays on the run machine. A separate script recounted all six accuracies
and answer distributions from its 4,800 per-trial records and matched the
summary.

**Controls: all passed.** Residual orthogonality 1.5e-16; written-norm
error 1.2e-7; unedited-pass difference exactly 0 on 100 items; no concept
with |u_J| = 0.

**H1: not supported.** Untrained model, held-out concepts and passages, 800
trials per cell, crossed-bootstrap 95% intervals:

| Condition | Accuracy |
|---|---|
| identify, nothing written | 0.245 [0.199, 0.294] |
| identify, full direction | 0.246 [0.195, 0.295] |
| identify, J component | 0.254 [0.208, 0.300] |
| identify, ⊥ component | 0.240 [0.191, 0.291] |
| prime, nothing written | 0.241 [0.185, 0.300] |
| prime, J component | 0.278 [0.228, 0.335] |

identify J − identify none (H1) = +0.009 [−0.031, +0.048]. Descriptive:
J − full = +0.008 [−0.053, +0.066]; J − ⊥ = +0.014 [−0.044, +0.070];
prime J − prime none = +0.036 [−0.023, +0.098]; identify J − prime J =
−0.024 [−0.098, +0.043].

**Manipulation check.** Writing over "Say one word." put the concept's
first token in the top 10 for at most 2 of the 20 test concepts in any
cell: full 0, 0, 0.05, 0.05, 0.05; J 0, 0, 0, 0.05, 0.05; ⊥ 0, 0, 0.10,
0.05, 0.05 at strengths 0.25, 0.5, 1, 2 and 4. J is not above ⊥.

**Decomposition.** The J component's variance share had a median of 0.087
(range 0.045–0.132), the same order as the 6–7% Gurnee et al. report for
directions built this way. The concept's own first token was among the 16
selected atoms for **none** of the 20 concepts; the selected tokens (in the
summary) are mostly Chinese words and code fragments, with little visible
relation to the concept.

**Answers.** With nothing written the model answers "B" to 731 of the 800
identification items. Every arm moves that distribution without moving
accuracy (J: B 643, D 132; full: B 375, C 183, D 233; ⊥: B 327, C 255,
D 206): a written vector changes which letter is picked, not toward the
written concept.

**Which registered interpretation applies: "neither."** H1 is not
supported and the manipulation check does not put J above ⊥. At this
layer and norm, the decomposition does not isolate a reportable component
in this model, and this run cannot separate "no workspace-like structure at
1.5B" from "a Jacobian lens fit on 40 documents does not capture it". That
no concept's own token appears among its selected atoms is consistent with
either.

**What this licenses** (docs/validity.md). On Qwen2.5-1.5B-Instruct at
state 19, writing the Jacobian-lens component of the registered concept
directions at |v| = 278.6 did not make the untrained model identify the
concept above the nothing-written rate (+0.009, interval up to +0.048) or
say the concept word. A write shows sufficiency under its conditions; this
null shows that none was detected under these, not that the model lacks a
workspace. One model, one layer, one norm, one lens fit, bfloat16,
single-token atoms, no training.

## Corpus provenance

`sotu_corpus.jsonl` is derived from the npm package
**`@stdlib/datasets-sotu@0.2.3`** (published 2026-02-08):

- tarball: `https://registry.npmjs.org/@stdlib/datasets-sotu/-/datasets-sotu-0.2.3.tgz`
- npm `dist.integrity`: `sha512-QbspCBwsy6S6io8mwmZoPh55YBCj4X3RwoGldDneFZU8WI9Vjrdq/l01beIF0qSiJBFlsngiIz8ySmmRjFm8aA==`
  (verified against the downloaded tarball; tarball SHA-256
  `ab03f909e80b99afe2aa74474f7ca53e976982efa9f8c77f2bf3c34f179c85c9`)
- licence: the package's README states the data files are under the ODC
  Public Domain Dedication & License 1.0 and their contents under CC0 1.0;
  State of the Union addresses are works of the US Government and not under
  copyright in the US. The package's code is Apache-2.0. None of its code was
  run: the tarball was extracted into an empty directory and only
  `data/*.json` and `package.json` were read.
- contents: 233 addresses, 1790–2021, one JSON file each (`year`, `name`,
  `party`, `text`).
- selection rule (`make_sotu_corpus.py`, by SHA-256 so it does not depend on
  any RNG implementation): the 80 addresses with the smallest
  `sha256("mottled-lens-patch-v1:doc:" + id)`; from each, whitespace
  collapsed, an excerpt starting after the first ". " at or past offset
  `sha256("mottled-lens-patch-v1:offset:" + id) mod (len − 1000)`, 1,000
  characters cut back to the last space. Each line records the address's
  id, year, name, party and the excerpt's character offset.
- committed file: 89,846 bytes, SHA-256
  `0e00dc3a326d362094e8c142418edbf6c1a5a42421ed9ecb6b3a108605b6d9a2`.

To rebuild: download and verify the tarball, extract it into an empty
directory, then
`python -I experiments/make_sotu_corpus.py <dir>/package experiments/sotu_corpus.jsonl`.

## Copy a state between clean runs

From a source checkout, pass exact token IDs from the same frozen checkpoint.
Layer 0 is the embedding stream. Layer 12 is the output of block 11.

```python
from experiments.patching import clean, patch_from_run

recipient = clean(model, recipient_ids)
donor = clean(model, donor_ids)
result = patch_from_run(model, recipient, donor, layer=12)
```

The default copies the final donor token to the final recipient token.
Set `donor_token` and `recipient_token` independently for other positions.
The result keeps the recipient's readout. Provenance records both input
digests and resolved positions, plus the edit digest. Optional
`donor_checkpoint` and `recipient_checkpoint` labels must agree when both
are supplied. The caller remains responsible for identifying the weights.
Only use `include_ids=True` to record both token sequences when appropriate.
Even by default, treat hashes as sensitive and remember that
`result.clean.input_ids` still contains the recipient sequence.
