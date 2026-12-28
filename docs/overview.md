# Mottled: what it is, and what six measurements with it showed

Mottled is a viewer for the residual stream. It captures a model's hidden
state at every layer and token, flattens the states onto one 2-D terrain, and
draws each prompt's path across it. It is built for one kind of user: someone
who already runs activation patching, SAEs or logit lenses and wants to see
where a prompt's states go before deciding what to test. It produces
hypotheses about representation geometry. It does not establish mechanism.
[`docs/validity.md`](validity.md) is the contract for what each picture
licenses.

Every 2-D picture of a residual stream distorts it. Mottled measures the
distortion and puts it on the picture. Each state's within-layer
neighborhood preservation is compared with chance, and an amber ✕ marks the
states whose neighbors did not survive. The density terrain carries a
bootstrap standard error, which is a lower bound because the bootstrap treats
dependent states as independent.

The rest of this post is what the tool measured. Each section states its
limit next to its claim, and the last section lists what none of it shows.

## 1. Your GPT-2 SAE results may be measuring a preprocessing artifact

This is the finding most likely to matter to you, even if you never run
Mottled.

Public GPT-2 SAEs are trained on TransformerLens-processed residuals.
TransformerLens folds LayerNorm and centres weights, which changes residual
values while preserving the model's function. TransformerLens 4.4's
`TransformerBridge` does not process weights by default, so a default
capture mis-fits these SAEs.

The SAE is jbloom's layer-8 `resid_pre`. Across five prompts, layer-8 median
reconstruction error was:

| Capture | Layer-8 error | Best layer | Firing |
|---|---|---|---|
| HF transformers (raw) | 349, 204, 43, 110, 47% | 4, 6, 8, 7, 8 | 12.9% |
| TL 3.9 `HookedTransformer`, default (processed) | 24, 20, 35, 25, 27% | 8 ×5 | 0.25% |
| TL 3.9 `from_pretrained_no_processing` | identical to raw HF | | |
| TL 4.4 `TransformerBridge`, default | identical to raw HF | | |
| TL 4.4 bridge after `process_weights()` or `enable_compatibility_mode()` | 24, 20, 35, 25, 27% | 8 ×5 | 0.25% |

Turning TransformerLens's processing off reproduces the raw numbers exactly,
so the processing is the cause, not the library. The processed and raw models
agree on next-token probabilities to 8e-7, and on layer-8 state norms (110.4
vs 110.5). Centring changes the states' direction, not their size. That is
why nothing crashes: the SAE runs and returns features. On raw states those
features are extrapolation.

**The fix:** call `bridge.process_weights()` or
`bridge.enable_compatibility_mode()` before capturing. Either one gives the
20–35% back.

**Check it in your own environment.** Install with
`pip install "mottled[models,tlens] @ git+https://github.com/enactedvolition/mottled"`,
then run these two steps.

```bash
mottled parity --models gpt2 -o parity.json --markdown parity.md
```

```python
# Does a public GPT-2 SAE fit your capture? Measure it; don't assume it.
from transformer_lens.model_bridge import TransformerBridge
import capture, sae
from models.hooked import from_hooked_transformer

prompt = "The capital of France is"
dictionary = sae.fetch_from_hub()  # jbloom GPT-2 small, blocks.8.hook_resid_pre

def show(name, traj):
    fit = sae.fit_report(dictionary, traj)
    print(f"{name:28s} layer-8 error {fit.recon_error[8]:6.0%}  "
          f"best layer {fit.best_layer}  firing {fit.active_frac[8]:.2%}")

show("HF transformers (raw)", capture.capture("gpt2", prompt))
bridge = TransformerBridge.boot_transformers("gpt2")
bridge.cfg.default_prepend_bos = False
show("TL bridge, default", from_hooked_transformer(bridge, prompt))
bridge.enable_compatibility_mode()  # or bridge.process_weights()
show("TL bridge, processed", from_hooked_transformer(bridge, prompt))
```

On 2026-12-18 the parity step passed all three rows: transformers,
transformer_lens and nnsight within 1e-4. The script printed:

```
HF transformers (raw)        layer-8 error   349%  best layer 4  firing 23.43%
TL bridge, default           layer-8 error   349%  best layer 4  firing 23.43%
TL bridge, processed         layer-8 error    24%  best layer 8  firing 0.21%
```

These are the first prompt's figures. The firing column here is layer 8 on
one prompt, so it differs from the table's five-prompt value. That run used
Python 3.13, torch 2.13 on CPU, transformers 5.14.1 and transformer-lens
4.4.0, from a checkout, because `capture` and `sae` are top-level modules.

**The general lesson: provenance is not calibration.** An SAE that names
your model and hook point is calibrated only to the activation distribution
it was trained on, preprocessing included. `sae.fit_report` measures
reconstruction error and firing density per layer instead of trusting the
label. On a good fit it finds the SAE's training layer on its own: layer 8.

## 2. An outside agent's pre-registered study came out backwards

The first external causal result produced with Mottled was not mine.
Manus AI, an autonomous agent, designed and ran a residual-state transplant
study on Qwen2.5-0.5B-Instruct. It used Mottled's unmodified
`capture.HookCapture` and `capture.logit_lens` at commit `f244c6e`. The
registered prediction was that a donor state from the same factual relation
would transfer better than one from an unrelated relation. It went the
other way: same − unrelated mid-band transfer efficiency was −0.290
[−0.363, −0.224], paired sign-flip p = 3.05×10⁻⁵, over 32 directional
transplants. The result held under raw-logit, distance-rematching, norm and
leave-one-relation-out controls.

The agent stopped its first validation run because BF16 batch-shape
numerics made a patched state differ from the captured one by up to 0.25
logits. It kept that run on record and restarted at batch size 1, where
every identity check read 0.0000. That shows the instrument is consistent,
not that the result generalizes. It is a single study, unreplicated, and
the findings and confidence levels are the agent's
([write-up](https://enactedvolition.github.io/portability.html)).

## 3. The tuned lens anticipates patch effects better than the raw lens

This experiment was pre-registered: the plan was committed before any GPT-2
number existed ([`experiments/README.md`](../experiments/README.md)).
It replaced GPT-2 small's last-position residual state with another
document's state at the same position. It then asked whether a lens reading
of the patched state at that layer predicts the change in the model's own
final log-odds. Data: 80 State of the Union excerpts, split by document,
with 40 test documents.

- **H1 was supported.** The tuned lens rank-correlates with the observed
  change better than the raw lens at 8 of 11 layers. Pooled over layers
  1–11 the difference is +0.124 [+0.056, +0.204]. Both controls passed: a
  self-patch is bit-identical, and the positive control at layer 12 agreed
  to 4.0e-4 nats. A second runner reproduced every verdict.
- **It does not hold for random directions.** A norm-matched random push
  moves the output much less, and neither lens predicts it well. For one
  target the tuned lens is worse than the raw lens at layers 0, 1 and 11.
- **What it licenses.** Both lenses remain readout diagnostics, not the
  model's belief at that layer. The patches show sufficiency, not mechanism.
  The result covers one model, one corpus, one position and top-1 targets.

## 4. A basin has to beat a null, and on GPT-2 none has been testable yet

The terrain makes concentrations of states look like basins. Mottled now
tests one before calling it anything (`mottled basin`, or the explorer's
*Test against 200 surrogate runs*). Each surrogate run keeps every token's
starting state and step sizes but gives each step another token's direction.
The criterion is fixed in code: 200 surrogates, α = 0.05.

- **Calibration.** On synthetic walks with no basin planted, 2 of 37
  testable runs survived. With five of twelve tokens converging, 19 of 19
  survived.
- **GPT-2 has no basin to test so far.** GPT-2 small's position 0 has about
  35× the other tokens' norm, and with it in the picture every raw-space
  basin "survived" a first version of the null. The null now refuses that
  case. With the sink gauged out, the explorer's half-peak basin holds
  57–87% of states on five prompts. That is the typical state, not a
  concentration, and the null says so rather than testing it.

A survivor would show a state concentration region that step sizes do not
explain, in that run. It would not show the model uses it.

## 5. A pre-registered introspection test came out "where, not what"

On Qwen2.5-1.5B-Instruct, a concept direction was written into the residual
stream mid-passage. After one pass of LoRA training, the model was asked
which concept was written (identify) and where it was written (localize).
The registered hypothesis was about identification.

| Condition | Untrained | Trained |
|---|---|---|
| identify, concept written | 0.246 | 0.233 |
| identify, nothing written | 0.245 | 0.233 |
| localize, concept written | 0.201 | **0.954** |
| localize, norm-matched random | 0.236 | 0.415 |

H1 was not supported. The trained model answered "D" to every
identification item whether or not anything was written, so its answers do
not depend on the vector. It did learn to localize a held-out concept's
vector, 0.954 against 0.415 for a random vector of the same norm. The
readout is direction-specific. The run cannot say whether it is
concept-specific. A follow-up wrote only the Jacobian-lens component of the
same directions into the untrained model. It moved identification by +0.009
[−0.031, +0.048]: nothing detected.

The limits: one model, one layer, one strength and one seed. The injected
vector was 4× the median state norm, because the strength rule failed its
own criterion and the registered fallback applied.

## 6. The fidelity flag measures within-layer neighbors, against chance

An earlier flag read pooled preservation, which mixes in neighbors from
other layers. With per-layer offsets added to mimic GPT-2's layer
separation, it flagged an every-layer-shuffled projection 23% of the time
against 15% for PCA, barely telling them apart
([#62](https://github.com/enactedvolition/mottled/pull/62)). The flag now reads
within-layer preservation, the worse of euclidean and cosine. It flags a
state that keeps no more of its neighbors than random placement would, k/(T−1).
Every surface names the measure it used, including `mottled inspect` and the
blast panel.

## What none of this shows

- No picture here is evidence that a model uses a region, a path or a
  feature. That takes an intervention, and an intervention shows
  sufficiency, not mechanism.
- Nearest tokens are representation-space neighbors, not semantic ones. A
  basin is a state concentration region under one projection and estimator,
  not an attractor.
- Each experiment above covers one model and one setting. None has an
  independent reproduction yet ([#73](https://github.com/enactedvolition/mottled/issues/73)).
- The WebGPU kernels are checked only by `viewer/tests/parity.html` in a
  real browser on a GPU. CI cannot run it, and its last recorded pass was on
  maintainer hardware.
- Whether the fidelity warnings change anyone's research decisions is
  untested ([#74](https://github.com/enactedvolition/mottled/issues/74)).

## The viewer

The [hosted viewer](https://enactedvolition.github.io/mottled/) is
dependency-free WebGL2 and needs no install. It opens real captures, scrubs
layers and decode steps, and can run SmolLM2, Qwen3 0.6B or Qwen2.5 0.5B
forward in the page. Each browser reimplementation is pinned to its Python
reference by a conformance test. To make your own scene:
`mottled export "a prompt" -o scene.mtj`, then drop the file on the page. The
file is read in your browser and not uploaded.

Source: [github.com/enactedvolition/mottled](https://github.com/enactedvolition/mottled),
Apache-2.0.
