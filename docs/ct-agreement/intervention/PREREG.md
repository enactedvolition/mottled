# Pre-registration: a Mottled intervention spliced into circuit-tracer

Written and committed before any intervention number was computed
(2026-12-01, America/Los_Angeles). Tolerances and the pass/fail rule below
are not to be changed after the results are seen; a failure is reported as
a failure.

## Setup (same as the agreement run)

Qwen/Qwen3-0.6B (hub revision c1899de), `mwhanna/qwen3-0.6b-transcoders-lowl0`,
circuit-tracer 0.5.5 TransformerLens backend, CPU, float32. Token ids are the
ones circuit-tracer's own `ReplacementModel.ensure_tokenized` produces
(leading `<|im_end|>`), passed to Mottled via `input_ids`.

Prompts (both 11 tokens with the prepended special token; position 9 is the
city):
- clean: `Fact: the capital of the state containing Dallas is`
- source: `Fact: the capital of the state containing Seattle is`

## Interventions

Mottled `Perturb(layer=k, token=9, delta=d_k)` with
`d_k = h_seattle[k, 9] - h_dallas[k, 9]`, both rows from Mottled clean
captures (state index k: 0 = embeddings, k = output of block k-1). On the
clean prompt this swaps the city's residual for Seattle's at that depth.
Two depths: **k = 14** (`blocks.13.hook_resid_post`) and **k = 6**
(`blocks.5.hook_resid_post`). The vector is computed once on the Mottled
path, saved, and the same float32 bytes are used in circuit-tracer.

## The two paths

- **Mottled path.** `intervene(..., input_ids=ct_ids, capture_components=True)`
  -> `.mtj` -> `mottled export-ct --inspect` -> hook arrays.
  - *Splice-at-edit*: write the exported `blocks.{k-1}.hook_resid_post`
    (all positions) into circuit-tracer's clean forward -> logits `L_spl`.
  - *Splice-at-end*: write the exported `blocks.27.hook_resid_post` ->
    logits `L_fin` (tests Mottled's own downstream propagation).
  - Features: circuit-tracer's transcoders on Mottled's `mlp.hook_in`
    (derived from the exported `hook_resid_mid` with the HF model's
    `post_attention_layernorm`, as in the agreement run) -> `A_m1`; same
    for the clean capture -> `A_m0`.
- **circuit-tracer path.** A forward hook adding `d_k` at position 9 of
  `blocks.{k-1}.hook_resid_post` -> logits `L_ct1`; `get_activations` under
  the same hook -> `A_ct1`. Clean: `L_ct0`, `A_ct0`.

Movements: `dL_ct = L_ct1 - L_ct0`, `dL_spl = L_spl - L_ct0`,
`dL_fin = L_fin - L_ct0`, `dA_ct = A_ct1 - A_ct0`, `dA_m = A_m1 - A_m0`.
Circuit-tracer's position-0 zeroing applies to all activations.

## Pass/fail rule (per intervention; PASS overall iff both pass)

- **C0 non-vacuous**: `max|dL_ct| >= 0.5` and at least one feature at a
  layer >= k with `|dA_ct| >= 0.1`. Otherwise INCONCLUSIVE, not PASS.
- **C1 provenance**: sha256 of the delta used in circuit-tracer equals
  `meta.interventions[0].sha256` in the `.mtj`; the intervened capture's
  `hidden[:k]` equals the clean capture's bit for bit; the export lists a
  `NOT A CLEAN PASS` limit (and strict export refuses the file).
- **C2 splice-at-edit logits**: `max|dL_spl - dL_ct| <= 1e-3` or
  `<= 1e-3 * max|dL_ct|`; argmax of `L_spl` equals argmax of `L_ct1` at
  every position.
- **C3 splice-at-end logits**: `max|dL_fin - dL_ct| <= 2e-3` or
  `<= 1e-3 * max|dL_ct|`; argmax identical at every position.
- **C4 features**, at every one of the 28 layers: active-set Jaccard of
  `A_m1` vs `A_ct1` >= 0.99, and `max|dA_m - dA_ct| <= 5e-3` or
  `<= 1e-3 * max|dA_ct|` (that layer's max; layers with `max|dA_ct| = 0`
  use the absolute bound only).

## Negative control (expected to FAIL C2)

The off-by-one mistake this export exists to prevent: circuit-tracer adds
`d_k` at `blocks.{k-1}.hook_resid_pre` (state k-1) instead. Its movement is
compared with `dL_spl` under C2. If the control *passes*, the comparison is
not sensitive enough to detect a layer offset and the overall result is
reported as INCONCLUSIVE regardless of C0-C4.
