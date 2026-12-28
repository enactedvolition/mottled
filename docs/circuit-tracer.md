# Mottled states in circuit-tracer

[circuit-tracer](https://github.com/safety-research/circuit-tracer) finds
attribution graphs over transcoder features. It owns its forward pass
(`ReplacementModel` + transcoders) and never reads a `.mtj`. `ctexport.py`
is the Mottled-side bridge: it reads a trajectory `.mtj` with
`statefile.read_container` and returns its states **keyed by the
TransformerLens hook name they equal**, with the token ids, layer count,
residual definition, model identity and a list of `limits`.

```bash
mottled export-ct run.mtj -o run.ct.npz         # arrays, keyed by hook name
mottled export-ct run.mtj --json | jq .limits   # metadata only
```

```python
import ctexport
exp = ctexport.export("run.mtj")
exp.hooks["blocks.14.hook_resid_post"]      # (T, D) float32
exp.token_ids, exp.n_layers, exp.model, exp.revision, exp.limits
ctexport.check_tokens(exp, rm.ensure_tokenized(prompt))   # [] = same sequence
```

It is not a change to circuit-tracer, and it does not make circuit-tracer
compute a graph *from* the file: `setup_attribution` always re-runs the
model. What the export is good for is (a) proving a Mottled capture is the
pass circuit-tracer analyses, hook for hook, and (b) writing a Mottled state
(including an intervened one, exported with `--inspect`) into
circuit-tracer's forward as a patch with `run_with_hooks` and reading what
its transcoder features and logits do.

## Measured agreement

`scripts/ct_agreement.py` runs one prompt through both paths in separate
processes and compares every hook at every layer. Qwen-3 0.6B with
`mwhanna/qwen3-0.6b-transcoders-lowl0`, float32, CPU, transformers 5.24.1,
TransformerLens 3.9.0, circuit-tracer 0.5.5, torch 2.15.0, hub revision
`c1899de` for both paths; prompt `Fact: the capital of the state containing
Dallas is`. Tolerance: per layer, `max|mottled − ct| ≤ 1e-3` or
`max|mottled − ct| / max|ct| ≤ 1e-4`.

| hook (28 layers each) | worst max-abs | worst relative | fails |
|---|---|---|---|
| `hook_resid_pre`  | 4.9e-4 | 1.7e-7 | 0 |
| `hook_resid_post` | 4.9e-4 | 1.7e-7 | 0 |
| `hook_resid_mid` (derived) | 4.9e-4 | 2.3e-7 | 0 |
| `hook_attn_out`   | 3.2e-5 | 3.4e-6 | 0 |
| `hook_mlp_out` = `mlp.hook_out` | 4.9e-4 | 2.3e-6 | 0 |
| `mlp.hook_in` (derived with the model's norm) | 6.1e-5 | 5.3e-7 | 0 |

The 4.9e-4 is one float32 ulp at position 0, whose residual norm is
~6.8e3 (the attention-sink token). Excluding position 0, resid_post error
grows from 9.5e-7 at block 0 to 1.8e-4 at block 27. `blocks.0.hook_resid_pre`
is bit-identical. The circuit-tracer transcoders, applied to Mottled's
derived `mlp.hook_in`, activate exactly the same features as on
circuit-tracer's own states at all 28 layers (Jaccard 1.0; largest
activation difference 1.5e-4). Writing Mottled's `blocks.14.hook_resid_post`
into circuit-tracer's pass changes its logits by at most 1.9e-5, top-1
unchanged at every position. Every per-layer number is in [`docs/ct-agreement/`](ct-agreement/) (`report.json` per prompt).

A second prompt (a 17-token Python snippet, `def fibonacci(n): …`) also
passes: worst resid_post max-abs 9.8e-4 at block 27 position 0, where the
residual reaches ~1.7e3, so relative error 5.7e-7; 3.1e-4 excluding position
0; features Jaccard 1.0 at every layer; splice logits within 2.3e-5. Note
that the absolute 1e-3 bound is nearly reached at the sink token; the
relative bound is the one doing the work there.

One model, one transcoder set, CPU float32, two short prompts. It says
nothing yet about GPU kernels, bf16, Gemma-2 (post-norm) or long contexts.

## An intervention, spliced vs re-run

`scripts/ct_intervention.py`, pre-registered in
[`ct-agreement/intervention/PREREG.md`](ct-agreement/intervention/PREREG.md)
(commit 7b0e296, pushed before any number was computed). Mottled
`Perturb(layer=k, token=9, delta=d_k)` on `…containing Dallas is`, with
`d_k` = Seattle's residual minus Dallas's at the city token (a real
activation swap), at k = 14 and k = 6. The Mottled branch goes
`intervene(input_ids=…)` → `.mtj` → `mottled export-ct --inspect`, and is
spliced into circuit-tracer's clean pass. The same `d_k` (same float32 bytes,
sha256 checked against `meta.interventions`) is added inside circuit-tracer
with a hook at `blocks.{k-1}.hook_resid_post`.

| | k = 14 | k = 6 | tolerance |
|---|---|---|---|
| logit movement (ct), max | 11.15 | 11.15 | ≥ 0.5 (non-vacuous) |
| splice at the edit: max \|ΔL_mottled − ΔL_ct\| | 2.1e-5 | 1.8e-5 | ≤ 1e-3 |
| splice at the last block: same | 1.8e-5 | 1.8e-5 | ≤ 2e-3 |
| top-1 identical, every position | yes | yes | required |
| features: active-set Jaccard, every layer | 1.0 | 1.0 | ≥ 0.99 |
| features: max \|ΔA_mottled − ΔA_ct\| | 1.1e-4 | 1.2e-4 | ≤ 5e-3 |
| features moved ≥ 0.1, per layer (both paths) | identical counts, layers 14–27 | identical counts, layers 6–27 | |
| off-by-one control (`hook_resid_pre`), max \|ΔL diff\| | 1.14 | 2.79 | must fail: it did |

Verdict: **PASS** on every pre-registered criterion. At the last position
the swap moves ` Austin` by −2.700 (ct) vs −2.700 (splice) and ` Olympia` by
+3.874 vs +3.874 at k = 14 (−2.485 / +4.127 at k = 6, again equal to 1e-5);
the top-1 there stays ` the` in all paths, so the swap shifts the capital
logits without changing the greedy next token. The maximum movement (11.15)
is at the city position itself and is the same for both k, because the
prompts share their prefix: after the swap that position's whole downstream
computation is the Seattle pass's. The k-dependent effect is at the last
position (5.60 vs 5.55).

Why the splice is faithful here: in a decoder-only forward pass with no KV
cache, `blocks.j.hook_resid_post` at every position is the whole input to
everything downstream, so writing Mottled's intervened state there
reproduces the intervention's consequences exactly. Limits:

- The `.mtj` does not carry the delta, only its norm and sha256. Re-running
  it elsewhere needs the vector from outside the file; the hash proves it is
  the same one.
- The circuit-tracer side used TransformerLens hooks (`run_with_hooks`, the
  `hooks()` context around `get_activations`). circuit-tracer's own
  intervention API acts on transcoder features, not on residual vectors, so
  there is no first-class call to match.
- This checks forward values only. An *attribution graph of the intervened
  pass* is not covered: `setup_attribution` re-runs from tokens, and whether
  its frozen-attention gradients stay right under an injected residual is
  untested.
- `InjectNoise` (torch RNG) and `FreezeLayer` were not tested. A frozen
  block is representable as its residual consequence, but noise would need
  the same generator to be re-run rather than spliced.
- Same single model, CPU float32, one prompt pair, two depths.

## What must match for the states to be valid

1. **Token ids, including the leading special token.** circuit-tracer's
   `ensure_tokenized` tokenises with `add_special_tokens=False` and then
   *prepends* a special token when the first id is not one (its
   attribution then zeroes position 0). `mottled capture` tokenises with the
   tokenizer defaults, which for Qwen-3 adds nothing — a default capture is
   one token short and **every position is shifted**. The prepended token
   depends on the tokenizer *instance*: TransformerLens sets Qwen-3's
   `bos_token_id` to `<|im_end|>` (151645), so circuit-tracer prepends that;
   running `ensure_tokenized` on the plain HF tokenizer prepends
   `<|endoftext|>` (151643) instead. Take the ids from the
   `ReplacementModel` you will use (`rm.ensure_tokenized(prompt)`) and
   capture with `capture(..., input_ids=...)`. Captures now record
   `meta.token_ids`; `ctexport.check_tokens` compares them.
2. **Hook point (the layer offset).** Mottled hooks the decoder blocks
   (`capture.HookCapture`), not HF `output_hidden_states`:
   `hidden[l]` = `blocks.l.hook_resid_pre`, `hidden[l+1]` =
   `blocks.l.hook_resid_post`, so `hidden[0]` is the embedding stream and
   `hidden` has `n_layers + 1` rows. The last row is the last block's output
   **before** the final norm (HF's last `hidden_states` entry is after it).
3. **What the transcoder reads.** Each transcoder set names its input hook
   in its `config.yaml`:
   Qwen-3 PLTs `mlp.hook_in` (= RMSNorm(resid_mid), normalised and
   weighted), GemmaScope PLTs `ln2.hook_normalized` (also normalised),
   Llama-3.2 PLTs and the Gemma CLTs `hook_resid_mid`. A `.mtj` never stores
   a normalised input. `hook_resid_mid` is exported only when the file has
   components (`capture_components=True`) and the block is pre-norm; the
   normalised inputs need the model's norm weights and are derived outside
   the exporter (`ct_agreement.py` uses the model's own
   `post_attention_layernorm`).
4. **Residual definition for post-norm blocks.** Gemma-2/3 normalise the
   attention and MLP outputs inside the block before adding them, so the
   module outputs Mottled records are not the residual writes;
   `hook_attn_out`, `hook_resid_mid` and `hook_mlp_out` are not exported for
   those families. `hook_resid_pre/post` still are.
5. **Weights and the transcoder set.** The model id *and* hub revision
   (`meta.revision`) must be what circuit-tracer loads, and the transcoders
   must have been trained on that model (`model_name` in their config).
   A file with no revision is reported as unproven.
6. **Dtype.** `.mtj` stores float32 regardless; `meta.dtype` is what the
   pass ran in. A bf16/fp16 capture carries that rounding and will not meet
   a float32 tolerance; compare like with like.
7. **A clean, full pass.** Interventions (`meta.interventions`) or a
   positions subset (`meta.positions`) are refused unless `--inspect`
   (`strict=False`), which records why in `limits`.

## Fidelity and provenance limits

- `tokens` in a `.mtj` are cleaned display strings (`capture._clean_token`
  is lossy). Files from before `meta.token_ids` give ids only through a
  unique match in the stored vocabulary (`--full` captures); otherwise the
  ids are reported unavailable. The exporter never re-tokenises the prompt.
- Derived hooks (`hook_resid_mid` = `hidden[l] + attn[l]`, and the
  normalised transcoder inputs) are sums/normalisations done after the
  fact, not hooked values.
- Producers other than `capture.py` (`models/external.py`, a
  TransformerLens cache) write whatever layer convention they were given;
  the exporter cannot check it and says so.
- Architecture (pre-/post-norm) is inferred from the family name and model
  id; an unknown family gets no component hooks.
- **Environment conflict.** circuit-tracer 0.5.5 pins
  `transformer-lens>=2.16,<4`; Mottled's `tlens` extra asks for
  `transformer-lens>=4`. The exporter needs neither, but the agreement
  script and Mottled's TransformerLens producer cannot share one
  environment today. `ct_agreement.py` was run in a circuit-tracer
  environment (TL 3.9.0) using Mottled's HF-hook capture only.
