# Changelog

## Unreleased

### A local model that can read its own trajectory
- **`models/llamacpp.py`** produces trajectories from a GGUF model running in
  PrismML's llama.cpp, using the states of the decode that wrote the text. The
  logit lens is streamed from the file, Bonsai's rotated head included, and
  refuses to report if its last layer disagrees with the model's own output.
- **`experiments/self_reading.py`** gives that model `read_trajectory`, a tool
  that runs Mottled on the last tokens it wrote (up to 64). The reading comes
  when the model ends its turn with the call, and the reply resumes in a new
  turn. `--sham` shuffles the readings on
  a sealed coin flip, the control for whether they are used at all.

### circuit-tracer export
- **`ctexport.py` / `mottled export-ct`**: a trajectory `.mtj` -> its states
  keyed by the TransformerLens hook names circuit-tracer is written against
  (`blocks.l.hook_resid_pre/post`, and with components `hook_resid_mid`,
  `hook_attn_out`, `hook_mlp_out`), plus token ids, layer count, residual
  definition, model id/revision and a `limits` list. Pure over the file: no
  model, no re-tokenising. Refuses interventions and position subsets
  unless `--inspect`. `docs/circuit-tracer.md` says what must match.
- **`intervene(..., input_ids=...)`** runs a counterfactual on exact ids,
  so a branch can match circuit-tracer's tokenisation.
- **`scripts/ct_intervention.py`** (pre-registered): a Mottled activation
  swap spliced into circuit-tracer vs the same perturbation re-run inside
  it, at two depths. Logit movements agree to 2.1e-5 (moves up to 11.1),
  feature movements to 1.2e-4 with identical active sets at all 28 layers;
  the off-by-one control fails as it should (1.1–2.8).
- **Captures record `meta.token_ids`**, the exact ids the states came from.
  `tokens` are cleaned display strings and cannot be inverted reliably.
- **`scripts/ct_agreement.py`** runs one prompt through Mottled and through
  circuit-tracer's `ReplacementModel` and compares every hook per layer. On
  Qwen-3 0.6B with the published transcoders (CPU, float32, two prompts),
  every hook at every layer is within 1e-3 absolute or 1e-4 relative
  (worst relative 5.7e-7 on the residual), the transcoders activate the
  identical feature sets, and splicing Mottled's layer-14 residual into
  circuit-tracer's pass moves its logits by at most 2.3e-5. A *default*
  Mottled capture does not line up: circuit-tracer prepends a special
  token, and which one depends on the tokenizer instance.

## 0.3.0 — 2026-12-01

### The two trust-signal gaps #62 left, and the basin prose #76 left
- **`mottled inspect` reports what the low-fidelity flag reads.** It printed
  the pooled `quality` mean as "preservation" while every other surface reads
  within-layer preservation. The summary now carries `fidelity` (metric, k,
  chance, mean, share below the cut), the text names the measure and its
  chance level, and `--ndjson` adds each state's `layer_fidelity`. A run too
  short for a within-layer score is labelled pooled. `quality_mean` keeps
  its meaning.
- **The blast panel cuts at chance.** A blast layout's quality was already
  scored within each layer, but the scene recorded no k, so the viewer
  applied the plain 0.5. Each layout now records `k` and `chance` (k / (N − 1),
  `projection.preservation_chance`), and the reading panel cuts there. Older
  scenes have neither and keep the plain cut.
- **The explorer says when the basin is not a region.** Above half the
  states, `attractor.explain` and the scene's callout say it is most of the
  picture and that the basin null does not test it; on five GPT-2 prompts
  that was 57–87% of states (#76). The README's "What it is" says the same.

### The SAE preprocessing trap, measured properly
- **README and field notes now give the spread, not one prompt.** jbloom's
  GPT-2 layer-8 SAE reconstructs layer 8 with 20–35% error from a processed
  TransformerLens capture and 43–349% (median 110%) from raw HF states, over
  five prompts; the old "~342%" was the first prompt alone. TL with its
  processing turned off reproduces the raw numbers exactly, so the
  processing is the cause.
- **TransformerLens 4 does not process weights by default.** On 4.4.0 a
  default `TransformerBridge` capture mis-fits these SAEs exactly as raw HF
  does; `process_weights()` or `enable_compatibility_mode()` restores
  20–35%. The README says so.
- **`models.hooked.from_cache` says what to pass** when a string prompt
  re-tokenizes to a different length than the cache (a run with
  `prepend_bos=False`), instead of failing on a bare count mismatch.

### TransformerLens 4
- **The `tlens` extra moves to `transformer-lens>=4`**, and `mottled
  parity`'s TransformerLens row runs on `TransformerBridge.boot_transformers`
  with its defaults (no weight processing), since 4.0 removed
  `HookedTransformer` and `from_pretrained_no_processing`. The row still
  loads without TL's prepended BOS. `models.hooked.from_cache` and
  `from_hooked_transformer` already worked on the bridge unchanged: it keeps
  the `resid_pre`/`resid_post` cache keys and `ln_final`, `unembed`, `W_E`.
  A capture's `meta.family` now names the class that produced it instead
  of always saying "HookedTransformer". The evidence workflow pins
  `transformer-lens==4.4.0`. Measured on 4.4.0 (this session, CPU): every
  TransformerLens cell passes on the three default models, with the largest
  state deviation 1.33e-5 relative (Pythia-160m). The bridge is close to
  HF, not bit-identical; `docs/field-notes.md` has the numbers.

### A null for the basin
- **`attractor.basin_null`** (`mottled basin`, and a button in the
  explorer's "Why this attractor") tests a run's basin against 200 surrogate
  runs that keep every token's starting state and step sizes but give each
  step another token's direction, each projected afresh. It asks whether
  members from different tokens sit closer together than slowing steps and
  shared drift explain, with the criterion (200 surrogates, α = 0.05) fixed
  in code. Calibrated on synthetic walks: 2 of 37 testable runs survived
  with no basin planted, and 19 of 19 with one.
- **It refuses rather than answers** when a token's states are more than 2×
  the others' norm (GPT-2's position 0 is ~35×, and made every raw-space
  basin "survive" a first version), when the basin holds more than half
  the states, when it is one token or a band of depth, and when fewer than
  19 surrogates are comparable.
- **On five GPT-2 small prompts there is no basin to test yet.** The
  explorer's half-peak basin holds 57–87% of states under each gauge that
  does not keep the sink; it
  is the plateau of a smooth density, not a region. `docs/validity.md` has
  the numbers.

### Caught up with the field (re-verified 2026-11-16)
- **`docs/field-notes.md` re-verified** after three months. Every version
  and Hub entry was checked again, and the file adds what appeared or was
  missed since: TransformerLens 3.0's `TransformerBridge` and 4.0's removal
  of `HookedTransformer` (Mottled's `tlens` extra stays pinned `<4`; moving
  parity to the bridge is the open item), Gemma Scope 2, Qwen's Qwen3.5 SAEs,
  Qwen3 transcoders for `circuit-tracer`, natural language autoencoders,
  and the workspace-lens line (J-lens, R-lens, J++). **Correction:** the
  2026-08-05 table missed Qwen3.5 SAEs and Gemma Scope 2, which both existed
  then, so its "only fully-ungated modern feature path" claim was already
  wrong. The dictionary gap is now about 1.5 orders of magnitude, not ~2.
  `ROADMAP.md`'s copy of those claims is updated to match.
- **`experiments/jacobian_lens.py --backward lrp`** fits the R-lens: the
  J-lens estimator with LRP rules in the backward (LN-rule on residual
  RMSNorms, identity rule on the gate activation, half rule on gate × up).
  Forward values are bit-identical; each rule is pinned against its formula
  and its test fails with the rule broken. Unsupported layouts are refused.
  The lens records `lens_kind: "relevance"` and reads as "R-lens". **No
  result is claimed:** the post reports no advantage on its smallest models,
  and Mottled has not measured one.
- **Fixed: the viewer called a Jacobian-lens scene a "tuned lens".** It named
  the readout from the `config.lens` string, and a lens directory can hold a
  Jacobian lens or an R-lens, neither of them KL-trained. It now uses the
  runs' recorded `lens.kind`, as `tuned_lens.readout_name` does, and falls
  back to `config.lens` only for older records. This was listed as a known
  gap in `experiments/README.md` and is closed here.

### Gauge and per-layer curves
- **`MarbleConfig.gauge`** (`mottled project --gauge`, the explorer's Gauge
  box) sets what the projection is fitted on: `none` (default, unchanged),
  `rms` (each state at unit RMS), `center` (each layer's mean over every run
  removed) or `rms+center`. On four arms of a Qwen2.5-1.5B prompt, the raw
  PCA's 99.6% explained variance was one token: position 0, 3.6% of the
  states, held 96.7% of the 2-D spread. With `rms+center` it holds 6.6%, PC1
  no longer tracks depth, and within-layer fidelity rises from 0.31 to 0.42.
  The 2-D plane then explains 13% of the gauged states' variance, which is
  the honest size of what a 2-D map can show there. Fidelity is measured
  against the gauged states, and the scene's provenance line names the gauge.
  The SAE feature field is refused on a gauged scene: its plane inverts into
  the gauged states, not the residual stream.
- **Comparisons carry per-layer divergence curves**: `relative`
  (`|h_b - h_a| / |h_a|`) and `cosine` at the compared token, in full hidden
  space, as `(L,)` arrays in the scene (`docs/mtj-format.md`).
- **The viewer has a curves panel** under the comparisons table: those two
  curves, and a readout of any final-layer top-k token per layer at each
  run's final token, read from the per-state top-k the scene already carries.
  Where the token falls outside the top-k only the k-th probability is known,
  and the panel draws that as a ceiling tick, never as a value. Older scenes
  show the readout only; blast scenes show no panel.

### Jacobian lens and a registered follow-up
- **`experiments/jacobian_lens.py`** fits the corpus-averaged Jacobian from
  each state to the last (Gurnee et al. 2026, with their reference
  implementation's estimator) and writes it as a tuned-lens directory, so
  `capture --lens DIR` reads h as head(norm(J h)). A test pins the estimator
  against the full autograd Jacobian. `tuned_lens` now carries a lens's
  `kind` from its directory into the trajectory record, so a Jacobian lens is
  named "Jacobian lens" rather than "tuned lens"; the viewer still labels
  such a scene "tuned lens" (known gap). `experiments/` is not packaged.
- **`introspection_workspace` is pre-registered** in `experiments/README.md`
  before its code or any number: does the Jacobian-lens component of the
  introspection run's concept directions make the untrained model identify
  the written concept above the nothing-written rate?
- **`experiments/introspection_workspace.py`** implements that plan, committed
  after it: it refuses a lens that is not a Jacobian lens fit on the plan's
  train documents for the same weights, splits each held-out direction by
  NN-OMP, and scores every arm through the introspection experiment's own
  write and readout. A failed control exits 1 after the outputs are written.
  Not yet run on the registered model.
- **Result (Arc 140V, bfloat16, registered run): H1 not supported.** On the
  untrained Qwen2.5-1.5B-Instruct, the J component of the held-out concept
  directions was identified at 0.254 against 0.245 with nothing written
  (+0.009 [−0.031, +0.048]); it did not make the model say the concept word
  either, and no concept's own token was among its selected atoms. Every
  control passed. `experiments/results/introspection_workspace.summary.json`
  is the run's summary byte for byte.
- **`experiments/jacobian_lens.py --layers`** fits only the states asked for,
  rooting the graph at the lowest (same estimator, a shorter backward); a
  partial lens is refused as a readout.

### Fixes
- **Scenes name their weights again on transformers ≥ 5.20.** That release
  stopped setting `config._commit_hash`, so every capture from a fresh
  install recorded `revision: null` in its provenance, and nothing said so.
  `capture.load_model` now reads the commit from the hub cache's snapshot
  for the ref it loaded. A model loaded outside Mottled on ≥ 5.20 still
  records `null`: transformers keeps the commit nowhere, and naming the
  cache's current `main` instead could name weights the model does not
  have.
- **One answer to "which commit are these weights?"** That lookup had six
  copies, and they disagreed about a local directory that shares a hub
  repo's name: `experiments/introspection.py` recorded a pinned SHA for it,
  though transformers loads the directory and ignores the pin. It is now
  `provenance.hub_commit`, which never names a commit for a local
  directory. `capture.load_model` takes `revision` and refuses a commit
  other than the one asked for, so the experiments' pinned loads and the
  explorer's go through the same function.

### A registered introspection experiment
- **`experiments/introspection.py`** asks whether a model, after LoRA
  training, names a held-out concept written into its residual stream over
  a held-out passage more often than with nothing written, and more often
  than a priming question picks that concept. Design, hypothesis, decision
  rule and known gaps (no safety evaluation yet, no natural states) are in
  `experiments/README.md`, committed before any real-model number. The write
  is a `capture.HookCapture` edit; an unedited pass is bit-identical to the
  model's own. `experiments/` is not packaged.
- **Result (Arc 140V, bfloat16, registered run): H1 not supported.** After
  training, Qwen2.5-1.5B-Instruct answered "D" to every identification and
  priming item, with or without a written vector (0.233 either way). It did
  learn **where**: localization of held-out concept vectors rose from 0.201
  to 0.954, against 0.415 for norm-matched random vectors. The summary is
  committed byte-identical to the run's output; `experiments/README.md` has
  the table and caveats.

### Review fixes: what the trust signals measure, and what metrics are called
- **The low-fidelity flag reads within-layer preservation.** The amber ✕
  markers, the explorer's fidelity header, the basin's trust sentence, and
  the viewer's reading panel and inspector all read neighborhood
  preservation pooled across layers, which mixes in cross-layer neighbors:
  on GPT-2 it ranks a random projection above PCA. They now read
  within-layer preservation, the worse of euclidean and cosine
  (`projection.fidelity_basis`), and name the measure they read. A run of
  six tokens or fewer, where the within-layer score is 1.0 for any
  projection, falls back to the pooled score and says so. The explorer's
  "Neighborhood preservation per layer" chart, which plotted the pooled
  score, now plots what the flag reads and is labelled with it.
- **The within-layer flag is cut at chance.** A state is flagged when it
  keeps no more of its within-layer neighbors than a random placement would:
  below chance, k / (T − 1) (`projection.low_fidelity_cut`). A plain 0.5
  cannot serve there: for prompts of 11 tokens or fewer chance is at or
  above 0.5, and at 7 tokens it flagged nothing, not even a projection with
  every layer shuffled. A cut halfway from chance to 1 saturated (tiny
  model, 13 tokens: PCA 57% flagged); at chance it flags PCA 22%, random
  projections 51% and the shuffle 77%. The mean against chance stays the
  headline; the fraction counts states below chance. The pooled fallback,
  and every older scene, keeps the plain `LOW_FIDELITY = 0.5` cut.
- **`.mtj`: `runs[].layer_fidelity`** (additive, no version bump):
  `{ "preservation" → (L, T), "k", "chance" }`, written when a run has the
  within-layer score. `quality` keeps its meaning. The viewer prefers
  `layer_fidelity` and falls back to `quality`, so the bundled samples,
  written before it, report the same numbers as before, now labelled
  "pooled across layers".
- **Renamed:** `metrics.semantic_drift` is now `metrics.layer_cosine_drift`,
  and the research-metrics key `avg_semantic_drift` is now
  `avg_layer_cosine_drift` (the explorer's label follows). It is the cosine
  distance between consecutive layers' states — a change of direction in
  hidden space, not of meaning. The key reached no file format, analysis
  record or CLI output, only the explorer's panel, so it was renamed rather
  than kept alongside.
- **Each research metric names its space.** The explorer's *Research
  metrics* panel printed a projected path's length and curvature beside
  hidden-space measurements as bare numbers. Each line now says where it was
  measured — *projection*, *hidden space* or *readout* (`metrics.SPACE`) —
  and a caption says that the projection ones measure the picture.
- **The density SE is no longer called a confidence field.** `density.py`,
  the README, `docs/mtj-format.md` and the viewer README described the
  bootstrap SE as the terrain's confidence, and `docs/validity.md` as useful
  for spotting bandwidth artifacts. It is neither: it treats dependent states
  as independent (on the bundled GPT-2 scenes it is about a fifth of a block
  bootstrap over token trajectories) and resamples at a near-fixed bandwidth
  (doubling the bandwidth moves the terrain by more than two SE in 95% of
  cells). The wording now says lower bound, and says what it cannot show.

### Does a better lens predict what a patch does? (pre-registered)
- **`experiments/patching.py`** overwrites the residual state at one site of
  exact `input_ids` and returns the model's own final logits (not a lens),
  clean and patched, with the state before and after and a provenance record
  (resolved hub commit, dtype, ids, site, the written value's hash). A
  self-patch is bit-identical; a revision that resolves to another commit is
  refused. `experiments/` is not packaged, so none of this is public API.
- **`experiments/lens_patch_predictiveness.py`** asks whether raw and tuned
  lens readouts of a patched state anticipate the change in GPT-2's own
  final log-odds, on 160 windows of 80 State of the Union excerpts
  (`@stdlib/datasets-sotu@0.2.3`, public domain, committed with provenance).
  Design, hypothesis, decision rules and sample size were committed in
  `experiments/README.md` before any GPT-2 number from it existed. The run
  fails unless the self-patch is exactly zero and the last-layer positive
  control holds.
- **Result (Evidence run 39001132978, controls passed).** The registered
  hypothesis holds pooled over layers 1–11: ρ_tuned − ρ_raw = +0.124
  [+0.056, +0.204]. It holds at 8 of 11 layers and is not distinguishable at
  2, 3 and 11. The tuned lens also predicts the scale (calibration slope
  0.75–1.03 against the raw lens's 0.13–0.52). It does **not** carry over to
  norm-matched random patches: there neither lens predicts much, and for the
  donor-token target the tuned lens ranks worse at layers 0, 1 and 11. The
  summary is committed byte-identical to the run's output, and
  `experiments/README.md` has the table and caveats.

### A tuned lens, and a raw lens that says it is biased
- **`--lens tuned`** (`MarbleConfig.lens`, `tuned_lens.py`) reads every
  layer but the last through the published tuned lens for the model
  (Belrose et al. 2023; GPT-2, Pythia-deduped, Llama-2/3, OPT) or through a
  directory the `tuned-lens` package trained. On GPT-2 it brings layer 0's
  readout from 40.5 to 4.7 nats of KL from the model's own output, and
  layers 1–3 from 4.6–5.2 to 1.6–1.9. A lens for another depth or width is
  refused, not truncated. Mottled applies lenses; it does not train them.
- **Recorded.** Each trajectory's `meta["lens"]` and each run's entry in the
  analysis record say which readout ran (a tuned lens adds its source, Space
  commit and the base-model revision it was fitted against); the config's
  `lens` reaches the scene through `capture | project`. Interventions and
  their persistence controls run under the same lens as their baseline.
- **Warned.** The viewer's inspector labels the top-k readout with its lens
  ("logit lens — biased at early layers"), the explorer gains a *Readout
  lens* selector and the same caption, and the basin prose names its lens.
  `docs/validity.md` states the measured bias and what the tuned lens does
  not fix.

### A command line that composes
- **Stage commands that pipe.** `mottled capture` (prompts in, one trajectory
  `.mtj` container per prompt out), `mottled project` (a trajectory stream
  in, a scene out), `mottled inspect` (a summary, `--json`, or `--ndjson`
  with one record per run/layer/token) and `mottled validate`. Each reads
  stdin when given no file or `-` and writes stdout when piped or given
  `-o -`. `capture | project` is byte-for-byte the scene `export` writes
  (bar the record's timestamp); `export` is now literally the two stages.
  Containers are self-delimiting, so `cat a.mtj b.mtj` is a valid stream.
- **CLI conventions.** Stdout carries data only; status goes to stderr and
  only with `-v` (`-vv` adds library progress bars, `-q` hides warnings).
  `--version`. One-line errors, exit 1 for runtime errors and invalid input,
  2 for usage, tracebacks only with `--debug` or `MOTTLED_DEBUG=1`. Empty
  prompts, missing files, a non-model directory and an unknown hub id fail
  before any work. No overwriting without `-f`; no binary to a terminal.
  `NO_COLOR` honoured. `--help` lists one command per line, with examples.
  `project --config FILE.json --set KEY=VALUE` exposes every `MarbleConfig`
  field without Python.
- **Behaviour change:** `export` and `export-blast` no longer overwrite an
  existing output (pass `-f`), and their "wrote …" lines moved from stdout
  to stderr behind `-v`. `export --models`' comparison summary is on stderr.
- **Schemas.** Manifests carry `"schema": "mottled-scene/1"` or
  `"mottled-trajectory/1"` (additive). JSON Schemas for both are generated
  from `mtjschema.py` into `docs/schema/`; `mottled validate` checks a file
  against them plus the byte layout, references and shapes.
- **Strict JSON.** Writers no longer emit `NaN`/`Infinity` (which made the
  viewer's `JSON.parse` reject logprobs scenes); non-finite manifest numbers
  are written as `null`, the documented convention.
- **Repair.** The pipeline cache key covers every `MarbleConfig` field by
  construction (dtype, device, keep_logits, grid_padding, marble_lift … were
  missing), plus the Mottled version and the model revision. The cache moved
  from `./.marble_cache` to the per-user cache directory
  (`$MOTTLED_CACHE_DIR`, `$XDG_CACHE_HOME/mottled`, or the platform default).
  `remote.py` keys cached headers, layer files and metadata by source (repo
  + revision, and the commit when the host reports it), so one cache no
  longer serves one model's offsets to another. Failed Neuronpedia label
  lookups are reported on stderr instead of dropped. `import pipeline` no
  longer imports torch.
- **Generation.** `python -m codegen` writes `docs/schema/`, the viewer's
  palette (`viewer/tokens.js`), its `:root` CSS block and the Streamlit
  theme from Python sources; CI fails on drift.
- **Viewer.** Scene values (the comparison table's shared tokens, prompt
  and seed counts, SAE feature ids, legend counts) were interpolated into
  markup unescaped, a stored XSS via `?file=`; all are escaped, every scene value in markup is
  checked by a test, and `index.html` carries a Content-Security-Policy
  (`script-src 'self'`).
- **Analysis verbs.** `mottled compare`, `sae` (fit report and top
  features), `intervene` (divergence and effect against a norm-matched
  random control; `-o` writes the scene) and `dose` (a `DoseSweep`) wrap
  existing library calls and print JSON. `mottled arrays --format
  npz|safetensors` exports a `.mtj`'s arrays, manifest included, for numpy,
  torch or a notebook.
- **Behaviour change:** bare `mottled` prints help instead of launching the
  explorer, which is now `mottled ui` (`mottled app` still works and warns).
- **Repair.** A steer applied at every position is scored as the mean shift
  over all steered positions (`score_against_control(token=None)`), not the
  last position's alone. MoE routing indices for interleaved stacks come
  from the config (`decoder_sparse_step`, `mlp_only_layers`,
  `first_k_dense_replace`/`moe_layer_freq`, `interleave_moe_layer_step`)
  instead of being assumed to be the last n blocks.

### Per-layer neighborhood preservation
- Projection quality gains `per_layer` (k-NN preservation within each
  layer, in both spaces), a cosine variant and `chance_layer`, its
  expectation under random placement. The pooled score mostly measures
  layer separation: on GPT-2 (8 prompts × 13 layers, as reported in #49) it
  ranked a random projection above PCA (0.339 vs 0.318), while per layer
  PCA leads (0.550 vs 0.447). The fields are optional, so existing callers
  and `.mtj` files are unchanged.

### The parity matrix runs clean
- The `tlens` extra is capped at `transformer-lens>=1.14,<4`: 4.0 removed
  `HookedTransformer`, so the unbounded extra installed a version Mottled
  cannot import. `mottled parity`'s TransformerLens row loads GPT-2 without
  TL's prepended BOS (HF prepends none, so the two sides compared different
  token sequences), and its NNsight row gives a tokenizer with no pad token
  the EOS token, since NNsight pads.

### The shotgun blast: one pellet per prompt
- **`blast.py`** draws many prompts as one family: each prompt is one pellet,
  read at one position (by default the state before the model writes), and
  every layer gets its own frame around the family's centroid. Where every
  prompt ends on the same template token, layer 0 is one point and the spread
  with depth is the content. It replaces nothing: the token-trajectory scene
  stays. On real captures its single global projection spent its axes on what
  the reader already knew: in the bundled GPT-2 capitals scene one
  attention-sink token's path is ~15x the others', and which prompt a state
  came from explains none of the on-screen variance.
- Two layouts. **monitor**: x is the score a deployed linear monitor would
  read for one label, K-fold cross-fitted so a split is held out rather than
  memorised, with its AUROC per layer beside a label-shuffle null band; y is
  the largest variation x leaves out. Items can share a `group` (a contrast
  pair), held out together: scoring a pellet while its twin is in training
  put 9 of 25 layers below the null on TruthfulQA pairs, and the null
  itself only moves labels as the pair design could. A grouping that would
  train a fold on one class is refused rather than drawn. **open**:
  unsupervised, one camera per layer from the pellet patterns the layers
  agree on; a pellet is never drawn further out than its full-space
  distance.
- **`mottled export-blast items.jsonl`**: `{"id", "text" or "messages",
  "labels", "group"}` per line; `--chat` reads at the generation prompt, and
  an item ending on an assistant turn is read at its claim's last token.
  `capture(positions=[...])` runs the logit lens on those positions only,
  which made a 48-prompt chat export take seconds rather than half an hour
  on CPU.
- The scene is an ordinary `kind: "scene"` (flat terrain, one run of
  pellets) plus an additive `blast` record, so older viewers still draw it;
  `mtj.js` resolves the record and the viewer gets a layout toggle, colour by
  label, rings on pellets whose labels disagree, and the per-layer readout.
- Samples in `viewer/samples/blast/` (not in the wheel): refusal on
  Qwen2.5-0.5B-Instruct (AdvBench requests against harmless ones written in
  the same style) and TruthfulQA true/false answer pairs, whose second label
  shows the "truth" readout sits beside a stronger negation one.

### Browser-built scenes are no longer mirrored
- `viewer/scene.js` fixed PCA signs the way scikit-learn < 1.5 did (U-based
  `svd_flip`); scikit-learn 1.5 switched to V-based, so a scene built in the
  browser came out mirrored on one or both axes against the Python-built one
  on 12 of 20 test inputs. Both sides now use the V-based rule, and
  `projection.PCAProjection` pins it instead of inheriting it from whichever
  scikit-learn is installed (a no-op on >= 1.5). The conformance test checks
  eight inputs, not the one that happened to agree.

### Music-QA honesty demo scenes
- **`viewer/samples/music-qa-honesty/`**: five Qwen2.5-0.5B-Instruct prior /
  percept / paired scenes (sycophancy, citation hallucination, noisy input,
  memorization, register break), each with its `export-manifest` record and a
  README that leads with their low projection fidelity: read the layer-wise
  readouts over the 2D picture. Item 1 uses the chat template; the rest are
  raw prompts. All prompt text is original or public domain. Not bundled in
  the wheel.
- Stale `bobgnarly420.github.io` / `BobGnarly420/mottled` links in the README,
  landing page and `pyproject.toml` now point at `enactedvolition`.

### Models too big to hold (M7)
- **`stream.stream_capture`** runs a forward pass with one block's weights in
  memory at a time: the skeleton is built with no weights, and each block is
  materialised just before it runs and released after, by hooks around the
  model's own blocks, so the architecture stays HuggingFace's. The next
  block loads only after the last is released, so at most `keep_resident`
  blocks are ever materialised, asserted at the moment of release (a
  per-expert checkpoint briefly holds a block's experts twice while fusing
  them). A single-prompt streamed pass is bit-exact against an in-memory
  capture.
- The layout is `models.families`' to resolve, as it is for `capture`, and
  checkpoint keys are matched by the rules `from_pretrained` applies (the
  base-model prefix a checkpoint saved from the base model lacks, and
  transformers' own renames). GPT-2 and GPT-NeoX stream bit-exact, like the
  Llama layout; everything outside the blocks stays resident.
- **`remote.py`** does the same for disk: a repo id or URL is read as HTTP
  range requests against the published safetensors, one layer at a time,
  written to a cache file and deleted once read. Ranges, not whole files,
  because shard boundaries are not layer boundaries; each tensor is placed
  by its own offsets, so a layer comes back byte-exact whatever its order on
  disk (safetensors orders by dtype before name). Every remote trajectory
  carries its cost in `meta.remote`, including any cache file that could not
  be deleted.
- **`stream_capture_batch`** loads each block once for a batch of prompts,
  since egress is then the binding cost. Batching is a tolerance, not a
  bit-exact claim: it reshapes every matmul.
- **`capture(..., capture_routing=True)`** records which experts each token
  was routed to (`StateTrajectory.routing`), and `Routing.agreement`
  compares two runs by the paths they took. It refuses on a dense model.
- Refused rather than absorbed: a layout `models.families` cannot name,
  before a weight is read; a checkpoint that leaves any parameter unloaded,
  in a block or outside one (only the per-expert gate/up/down layout is
  fused); and a host that answers a range request with the whole file or a
  range of the wrong length.
- A streamed trajectory reports the family, device and dtype
  `provenance.record` reads, like every other producer, and names what it
  does not carry (the embedding matrix among them).
- **Not run at frontier scale.** The mechanism is proven on small models;
  the open items are in `ROADMAP.md`.

### Chat beside the scene
- **The explorer's Chat switch splits the page**: the conversation on the
  left, the latest turn on the right, the inspector under the scene. A turn
  decodes the reply, then captures the conversation as the model was sent
  it plus the reply: the forward pass that reply came from, with the reply
  as the decode axis. The scene is that turn alone; the terrain is rebuilt
  every turn. Chat is the explorer's only: the viewer and `mottled serve`
  have no chat path.
- **The capture runs on the chat format's own ids.** `pipeline.chat_input`
  returns a conversation's text and the ids of the tokenizer's own chat
  tokenization, and `run_pipeline`, `capture` and `generate_and_capture`
  take `input_ids` and capture them as given. Rendering a template and
  tokenizing the text again adds the tokenizer's special tokens to the ones
  the template wrote: a doubled BOS, or with `add_eos_token` a prompt that
  ends in EOS before the reply begins. Pinned against two real templates
  copied from the published configs: Qwen2.5-Instruct's, which injects a
  default system prompt, and Mistral-7B-Instruct-v0.3's, which writes BOS
  itself. `pipeline.chat_reply` decodes the reply from the ids the decode
  chose.
- **Earlier replies are re-sent as text**, as any chat re-sends its history:
  the next turn's template renders them again, so their tokens can differ
  from the ones generated at the time. The panel says so beside exactly
  what was sent. A model without a template (GPT-2) gets a plain
  transcript labelled by role.
- A new model starts a new conversation, since the replies so far were
  another model's. A reply that decodes to nothing says so. Replies are
  capped at 32 tokens, Generate tokens' own cap: each is a full forward
  pass. Chat turns skip the disk cache: every turn is a new conversation, so
  it would only ever write, hundreds of MB a turn.
- **`capture._entropy_topk` works a layer at a time** and partitions rather
  than sorting the vocabulary. On a 258-token GPT-2 capture, about three
  chat turns, its own peak allocation fell from 5.1 GB to 0.4 GB (measured
  with tracemalloc) and its time from 31 s to 3.4 s. Entropy and top-k are
  unchanged, except that tied probabilities now come out in token-id order
  (a stable sort's) instead of whatever order the unstable sort left them
  in.

### A README for a reader who has never seen this repo
927 lines had grown by accretion: a second, stale roadmap inside it (listing
the analysis-manifest export as "next", months after it shipped), and every
feature at the same volume. The rewrite is 316 lines. It opens with what
Mottled is and what it refuses to claim, in `docs/validity.md`'s vocabulary,
then how to try it with nothing installed, then the rest.

### The feature field says what its regions are (completes M2)
- `FeatureField.domains(k)` ranks a field's territories by the area each
  dominant feature owns, with centroids in plane coordinates;
  `render_feature_field` names the largest ones on the plane (both the flat
  and relief views) whenever the dictionary carries labels.
- **Hue deliberately still comes from the feature id, not the label.** The
  roadmap item said "coloring keyed by those labels"; that would be
  misleading. Golden-angle hue encodes *identity* — adjacent ids are made
  maximally distinct on purpose — so keying colour to meaning would destroy
  that separation *and* imply a semantic metric a 1-D hue cannot support.
  Colour answers which feature owns a region; the name answers what it is
  about. Pinned by a test.

### An intervention scene's record tells its edits apart
- **An edit was recorded as its kind, layer and token only**, so a push of 30
  and a push of 60, or pushes toward two different tokens, read the same.
  `Intervention.record()` adds a vector edit's norm and a sha256 of its exact
  values, and noise's scale and seed. `interventions` has not shipped in a
  release, so its entries change shape without breaking the schema's promise.
- **The edited run now records the attention/MLP split** the config asks for
  (`intervene(capture_components=...)`, passed by `run_intervention`), so the
  inspector reads it for both runs. A frozen block records zero writes: its
  submodules still run, but their outputs are discarded, and recording them
  would give a block that wrote nothing an attention/MLP share.

### Dose–response sweeps
`faithfulness` scores a steer at one magnitude, and one successful magnitude
says little: a large enough push along almost any direction moves the
readout. `docs/validity.md` listed dose-response curves as an open need.
- **`dose.dose_sweep`** injects one direction at one layer over a signed grid
  of doses (default 0, ±1/32 … ±2), one forward pass per dose, reading the
  last token. Doses are relative to r_ℓ, the median residual norm at the
  injection layer over positions t ≥ 1 (position 0's norm dwarfs the rest in
  GPT-2- and Llama-family models), measured once from the dose-0 captures.
  Each point stores the absolute ‖δ‖ as its primary field, as
  `Faithfulness.scale` does. Points above dose 1 are flagged
  `replacement_regime`.
- **Metrics per point:** `state_distance` (‖h_α − h₀‖ / ‖h₀‖ in full hidden
  space at every layer from the injection down), final-layer KL, target
  log-prob and rank, entropy, the log-prob of the dose-0 top token, and
  on-distribution checks at the injection site (cosine, norm ratio, and v's
  component against its observed range, flagged `extrapolation` outside it).
- **Controls on the same signed grid:** seeded random directions orthogonal
  to v with the sign applied (`intervene._norm_matched_random` draws the same
  direction for ±δ), label-shuffled diff-of-means directions for contrast
  directions, and the same δ injected at the final layer for token
  directions — with tied embeddings, part of a token steer's effect arrives
  through the skip path by construction.
- **`DoseSweep`** writes JSON (its own encoder: `statefile._jsonable` would
  turn an array into a truncated string) and a tidy CSV, and carries
  `provenance.record`, the direction's sha256 and the injection site in
  TransformerLens terms. Evaluation prompts that also derived the direction
  are refused, and so are multi-token targets.
- **`metrics.logit_lens_rank`**: rank (ties counted in the target's favour,
  since float16 logits tie often) and normalized log-probability.
- **`capture._run(logits_dtype=...)`**: the sweep keeps float32 logits so its
  smallest doses measure the model rather than float16 rounding. The default,
  and every stored format, is unchanged.

### An intervention scene's record says what ran
- **It claimed a decode that never happened.** The explorer attaches the
  analysis record with its session config, so with *Generate tokens* above
  zero an exported intervention scene recorded the sliders' `generate_tokens`
  and `generate_temperature`, although both runs are the prompt pass only.
  `run_intervention` now returns the config it ran under as
  `result["config"]`, and `attach_manifest` records that one.
- **It did not name the edits.** The record now carries `interventions`: one
  list per run, in run order, empty for the untouched baseline. The field is
  additive, so the schema stays `mottled-analysis/1`.

### An intervention compares like with like
- **`run_intervention` raised whenever generation was on.** With the
  explorer's *Generate tokens* slider above zero the baseline decoded prompt +
  continuation, while the edit replays the prompt pass only, so `divergence`
  rejected the pair. The baseline is now that prompt pass.
- **A no-op edit read as a separation.** Attention capture (on by default)
  moves a pass onto the eager attention kernel, but only the baseline asked
  for it; the branch and the faithfulness and persistence controls ran on the
  model's default kernel (sdpa). Rounding alone gave a zero-delta edit a
  nonzero divergence profile (~1e-8 on the tiny test model) and a separation
  onset at layer 1. `intervene`, `score_against_control` and
  `persistence_profile` take `capture_attention`, and `run_intervention`
  passes the config's to each, so every pass it measures shares one kernel —
  and the branch now carries attention patterns too.

### A pip install was broken, and every test passed
Preparing a release meant building one, and the wheel turned out not to
contain the tool. The suite runs in a checkout, where every file is present
because git put it there; none of it could see this.

- **`attractor` and `mweights` were absent from `py-modules`.** A
  pip-installed Mottled could not `import ui` at all — the explorer, the
  documented flat API and `mottled serve` were broken for anyone who installed
  rather than cloned, across 0.1.0 and 0.2.0.
- **`viewer/` was not packaged.** `serve.py` resolves its static root next to
  itself, so `mottled serve` answered 404 for the very URL it printed. The
  viewer and its sample scenes now ship as package data, `viewer.samples`
  declared explicitly rather than glob-included — setuptools warns that the
  ambiguous form may stop shipping, which is how a bundled sample disappears
  two versions from now.
- **`mottled smoke`** (`smoke.py`) is the check the suite cannot make: run
  against an *installed* package it imports the flat API, resolves every asset
  the viewer page asks for, reads a bundled scene, round-trips a `.mtj` and
  builds an analysis record. Seconds, no network, no weights — a core install
  with none of the extras must pass it. A missing `torch` is reported, not
  failed: analysis and both viewers work without it.
- **`tests/test_packaging.py`** pins the configuration in CI: every top-level
  module is declared and imports, console scripts point at modules that ship,
  and every asset `index.html` references matches a package-data pattern.
- **`RELEASING.md`** — the pre-tag checklist (including that the parity matrix
  must actually have been run) and what a version number promises about the
  `.mtj` format, the flat API, the analysis-record schema and `MarbleConfig`.

### A shared scene says what it is and how much to trust it
The explorer has always put the caveats beside its figure: projection fidelity
inline, ✕ markers on low-fidelity states, the validity contract under the
scene. The viewer said none of it — and the viewer is the surface a scene is
*shared* on, where the reader has no session, no config and no author to ask.
An attractive picture with nothing attached is exactly the research-validity
risk `docs/validity.md` exists to name.

- **`viewer/reading.js` + a "Reading this scene" panel.** Collapsed by
  default — it answers a question the reader has rather than standing between
  them and the picture. It reports the scene's pooled projection fidelity
  (amber past a quarter of states low), whether the density carries a
  bootstrap standard error *and that the bound is a lower one*, what the
  terrain and the readouts do and do not mean in `docs/validity.md`'s own
  vocabulary, and — from the analysis record the `.mtj` now carries — what
  produced it. A scene written before that record existed says so rather than
  showing a blank.
- Fidelity is **pooled across runs, not averaged over per-run means**: runs in
  one scene can have different token counts, and a mean of means would weight
  a three-token prompt like a thirty-token one.
- **`projection.fidelity_summary` and `projection.LOW_FIDELITY`** are the one
  home for that computation and that threshold, which previously lived inline
  in `ui.py`. `viewer/reading.js` ports them and
  `tests/test_reading_conformance.py` pins the pair: a scene that reported one
  fidelity in the app and another in the browser would be two tools.
- Models are de-duplicated in the provenance line — the record has one entry
  per run, so a two-prompt scene on one model would otherwise read
  "gpt2, gpt2", which counts runs rather than weights.
- Verified in a real browser (Chromium) on a bundled sample and on a
  record-carrying scene, not only under `node --test`.

### Don't take the README's word for it: `mottled parity`
The test suite proves the pipeline is self-consistent. That is not the
question a reader of a paper built on Mottled has — theirs is whether the
residual stream in the picture is the one the model actually computed, and the
only answer on offer was the README's assurance that it is.

- **`parity.py` + `mottled parity`** runs one prompt through Mottled and
  through the implementations a reviewer already trusts, and prints the
  largest disagreement per model as a number, with `-o` for a JSON report and
  `--markdown` for the table. Non-zero exit when anything exceeds tolerance,
  so it can gate a release; each cell is isolated, so one gated model or one
  missing wheel costs a row rather than the table. A skipped row is never
  counted as a passed one.
- Two comparisons, two different claims. **States**: the per-block capture
  against HuggingFace's `output_hidden_states` — the same tensors read two
  ways, so anything above float noise is a bug rather than a tolerance.
  **Readout**: the deepest logit lens against the model's actual `logits`,
  which is not circular — if the lens at the last layer cannot reproduce what
  the model predicts, every shallower readout is measuring something else.
- **NNsight** is a real cell, not a stub: `trace_with_nnsight` takes layer 0
  from block 0's *input*, which is what `HookCapture` records and is
  family-agnostic — the embedding module's output would differ on GPT-2, which
  adds positional embeddings in between. Verified against a locally-built
  model at exactly 0.0 deviation. (The states are appended in a loop, not a
  comprehension: NNsight re-executes the trace body and a comprehension-local
  name does not survive it.)
- **TransformerLens** is compared only against `from_pretrained_no_processing`.
  TL's default folds layer-norms and centers writing weights, which moves the
  residual stream deliberately; the harness refuses the processed comparison
  rather than publish a number that means nothing.
- `models.families.resolve_paths` returns where a model keeps its blocks and
  embeddings as attribute *paths*, which is what a tracing library's proxy
  needs — it mirrors the module tree, so the module itself cannot be found by
  identity.

### Mottled does not have to own the forward pass
Every producer so far ran the model itself. That is the wrong shape for a
researcher who already has the states — an NNsight trace with `.save()` on
each layer, a vLLM or custom-loop hook, a `run_with_cache` already sitting in
a notebook. Re-running the model to look at a pass you already ran is the
expensive half of the work, and at frontier scale it may not be possible.

- **`models/external.py`** — `from_hidden_states(hidden, tokens, model,
  tokenizer)` accepts whatever the capture left behind: an `(L, T, D)` array,
  a per-layer list of `(T, D)` or `(1, T, D)`, numpy or torch, bfloat16, and
  NNsight's saved proxies (`.value` is unwrapped). The model is used only for
  the readout — final norm, LM head, embedding table, resolved structurally by
  `models/families.py` — so every layout `capture.py` supports works here too.
  A ragged stack and a token-count mismatch are named errors rather than a
  silently wrong picture.
- **`models/hooked.from_cache`** builds a trajectory from a TransformerLens
  `ActivationCache` you already ran; `from_hooked_transformer` is now that plus
  the forward pass. `residual_stack` is separated out, so the layer convention
  (layer 0 = `resid_pre` 0, then each `resid_post`) is testable without the
  library installed.
- Both fill the `meta` keys `provenance.record` reads, so a scene built from an
  external capture records real facts instead of nulls.
- The contract pinned by `tests/test_external.py` is not that these produce *a*
  trajectory but that they produce the *same* one: ingesting the states
  `capture()` recorded reproduces its logits, entropy, top-k and neighbors.
  An adapter that near-misses the readout does not crash — it gives every basin
  and top-k downstream a different question to answer.

### Scenes carry their own methods section
`docs/validity.md` asks anyone publishing on Mottled output to version-lock
the model, tokenizer, library versions, precision, seeds and SAE artifact
hashes. That was a norm with nothing behind it: the knobs lived in a
`MarbleConfig` the user had to transcribe by hand, the environment facts lived
nowhere, and a shared `.mtj` could not say what produced it (#29).

- **`provenance.py`** — `record()` collects the full parameterization: schema
  and UTC timestamp, Mottled's version, every `MarbleConfig` field, the
  prompts, one model identity *per run* (id, hub commit, backend, family,
  device, dtype), and the environment (Python, platform, and the versions of
  the nine libraries that can actually move a number in a scene — not a `pip
  freeze`). `sae_digest` hashes a dictionary's weights rather than the file
  they arrived in, so the same SAE hashes the same from the hub, an `.npz` or
  a SAELens object.
- **`pipeline.attach_manifest`** puts the record on a result the way
  `attach_inspector` and `attach_features` do; `statefile` writes it under the
  additive manifest key `analysis` in both `.mtj` kinds. The explorer's
  **Export scene** button and `mottled export` attach it always.
- **`mottled export-manifest scene.mtj`** prints it as citable JSON, and
  `mottled export --manifest PATH` writes it beside the scene.
- **Capture now reports what it ran**: `meta` carries the hub commit the
  weights resolved to, plus the resolved device and dtype — the config can say
  `device="auto"`, only the capture knows where the model actually ran.
- The record states the parameterization a reproduction attempt needs; it is
  not evidence that the run reproduces, and `docs/validity.md` says so.

### The synthetic backend is gone
`models/synthetic.py` generated plausible-looking trajectories analytically.
It made the whole stack runnable without torch, and it was also the reason
much of the suite was testing the pipeline against numbers no transformer
produces. With the browser able to run a real model, it has no remaining job.

- **Deleted**, along with its dispatch in `capture`, `serve`, `ui`,
  `pipeline` and `intervene`. `MODEL_CHOICES` and every default now name a
  real model (`gpt2`, as the smallest honest one).
- **The suite runs on tiny locally-built Llamas** (`tests/tiny.py`) — real
  hooks, real logit lens, real attention, an exactly reconciling residual
  decomposition — with a word-level tokenizer so a "token" still means what
  the assertions assume. Offline, and no slower in practice.
- Two assertions turned out to have been testing the *fixture*, and are now
  honest about it: `entropy_collapse > 0` held only because the synthetic
  logits sharpened with depth by construction (it now pins the metric's
  definition instead), and `identified().all()` in the CKA alignment held
  only because synthetic took large steps between layers — in a small model
  consecutive layers genuinely cannot be resolved, which is precisely what
  `identified()` exists to report.
- `scene-abc.mtj` and `single.mtj` — the viewer's and the site's default
  scenes — were synthetic. They are regenerated as real GPT-2 captures, so
  every bundled sample is now a real model.
- `render._continuation_text` decided how to join decode tokens from the
  backend *name*; it now decides from the pieces, since the distinction is
  the tokenizer's and either kind can come from any backend.

### Capture in the browser: the viewer runs the model
Until now the web viewer only *drew* scenes — producing one needed Python,
so the live demo could ship pre-baked samples or nothing. The forward pass,
the scene pipeline and the weights now all exist client-side, which makes
the hosted viewer a place you can run a real open-weight model rather than a
gallery of captures someone else made.

- **`viewer/model.js`** — an instrumented Llama/Qwen3-family forward pass
  (RMSNorm, rotary, grouped-query attention, SwiGLU, optional Qwen3 q/k
  norms). No chat runtime exposes per-layer activations, so the pass is
  implemented rather than borrowed: it records `hidden[0]` as the embedding
  stream and `hidden[l+1] = hidden[l] + attn[l] + mlp[l]`, the layout
  `capture.py` already produces. Pinned against HuggingFace's own outputs on
  locally-built models — per-layer states, logits including argmax, the exact
  decomposition, and causality, across GQA/MHA/tied-embedding configurations.
- **`viewer/scene.js`** — the Python scene pipeline (projection → density →
  terrain → drape) ported, since an in-browser producer has no server to ask.
  Dual/Gram PCA, so cost scales with the number of states rather than the
  model's width, and component signs follow scikit-learn's `svd_flip` so a
  browser-built scene is not a mirrored one. Conformance-tested against the
  Python modules, the way `bvh.js` is against `bvh.py`.
- **`viewer/ops-webgpu.js`** — four WGSL kernels behind the same `ops`
  contract the CPU reference implements, so there is one forward pass and the
  GPU path is an accelerator, never a second source of truth. `forward()` is
  async and awaits each op; awaiting a plain value is a no-op, so the CPU path
  is unchanged. **The kernels' arithmetic cannot be verified by CI** — that
  needs a GPU. `viewer/tests/parity.html` runs both backends over identical
  weights in a real browser and reports the largest disagreement; it has been
  run on real hardware and passed, and since nothing in CI can catch an
  arithmetic regression there, it is the manual step to repeat after changing
  a kernel. What CI does check is that each shader's bindings and entry point
  match what `dispatch()` supplies — the failure mode where one side is
  edited alone.
- **`.mwt` weights** (`mweights.py` + `viewer/weights.js` +
  `mottled export-weights`) — a container shaped like `.mtj`, with per-output-
  row int8 by default and lazy dequantisation. Qwen3-0.6B lands at ~598 MB.
- **`viewer/gguf.js`** — reads GGUF as published, including the ternary
  (1.58-bit) builds that make a 4B model a ~1 GB download instead of 8 GB.
  F32/F16/Q8_0/TQ1_0/TQ2_0; any other ggml type throws by name rather than
  mis-reading bytes. Checked against the `gguf` package's own dequantiser
  byte-exactly, plus a test of the defining ternary property so a shared
  misconception could not pass silently.

Three bugs measurement caught that review would not have:
- A tied model still lists `lm_head.weight` in its state dict, sharing storage
  with the embedding table — writing both shipped the same matrix twice
  (~156 MB on Qwen3-0.6B).
- Keeping the embedding table at f32 "because Mottled reads neighbours out of
  it" cost 622 MB at Qwen3's vocab width, making the small model a *larger*
  download than the 4B one. It is quantised now, with a test that the
  neighbour ranking the inspector shows survives it.
- The `.mwt` data section was unaligned, so a reader taking a typed-array view
  worked or threw depending on how many bytes the JSON happened to occupy.

Both remaining gaps closed in the same cycle: BPE **encode**
(`viewer/tokenizer.js`, checked against the real Qwen3 tokenizer) and the
capture UI (the model picker below). The live viewer is end to end.

### Layer-wise persistence profile for injected directions
`divergence()` says where a branch separates; `component_shares` says who
writes each layer. The new instrument combines them: is an injected effect
*carried* by the residual stream, or *rebuilt* by later layers?
- `intervene.persistence_profile(model, prompt, direction, inject_layer,
  target, tokenizer)` applies one directional steer plus the norm-matched
  random control (the `faithfulness()` construction, unchanged) and reads
  the effect toward the target at **every** layer from the injection down,
  pairing each with the baseline's attention/MLP write shares from
  `metrics.component_shares`. The final record *is* `faithfulness()`'s
  scoring — `target_logit_shift` gained a `layer` argument (default: final,
  as before) so the profile generalizes the old readout instead of
  reimplementing it. Same framing as `Divergence`: a measurement of what
  happened downstream, not a claimed cause.
- The explorer gains an **Injection persistence** panel next to the
  intervention divergence: `render.render_persistence` charts the effect by
  layer with the MLP write-share overlaid on a secondary axis, so a
  drop-and-return in the effect can be read against the block that might
  have rebuilt it. Attached by `run_intervention` for directional steers
  whenever the baseline carries the residual decomposition.
### The inferential contract (docs/validity.md)
The tool's central research-validity risk — an attractive within-run
visualization mistaken for evidence of a model mechanism — now has a
dedicated answer instead of scattered caveats.
- **`docs/validity.md`**: what each Mottled artifact licenses you to claim,
  from the projection robustness envelope through the SAE claim gates to
  researcher degrees of freedom — including the tool's own known limits
  (the i.i.d. density bootstrap understates uncertainty on dependent
  states; the honest upgrades are named and marked unimplemented).
- **Framing tightened to match**: a basin is a *state concentration region*
  under the chosen projection and estimator; "semantic manifold" is gone
  from README and site; neighbors are labeled *representation-space*
  neighbors everywhere; the explorer and README's "What this is — and is
  not" open with the one-sentence boundary and link the contract.

### Features with names (roadmap M2)
An SAE's features are indices until something explains them, and an unnamed
feature overlay is a colour with no meaning.
- `sae.fetch_labels` retrieves Neuronpedia's auto-interp explanations for the
  features that actually fire — lazy (there is no bulk endpoint without a
  key), disk-cached so a second look is free, and it never raises for network
  reasons: an unreachable source just leaves the bare indices.
  `sae.apply_labels` writes them onto a dictionary, leaving unexplained
  features as `fN`.
- **The provenance travels with the text.** These explanations are written by
  a language model reading a feature's top activations, so `FeatureLabel`
  carries `explained_by` and `method`, and `ui._label_provenance` states in
  the explorer that they are auto-generated descriptions of what a feature
  *correlates with*, not of what it computes — leads, not labels.
- Checked against the live source: the strongest feature on "The capital of
  France is" is published as *"locations or cities specifically denoted as
  'capital' in the text"*.

### Real models, and a memory bomb they exposed
Mottled had been *demonstrated* on GPT-2 throughout, which invited the fair
question of whether it handles anything modern. It does, and that is now
verified rather than asserted — but proving it found a bug.
- **Qwen2.5-1.5B-Instruct** (29 x 1536, GQA / RoPE / SwiGLU / RMSNorm)
  captures end to end with attention and an *exactly* reconciling residual
  decomposition (`max |h[l+1] - (h[l] + attn + mlp)| = 0.0000`). New samples
  `qwen-capitals.mtj` and `models-qwen-gpt2.mtj`; `MODEL_CHOICES` gains
  Qwen2.5-1.5B and marks which entries are licence-gated.
- **Fixed an O(V^2) allocation in readout space.** `readout_trajectory` gave
  its trajectories `np.eye(V_shared)` as an embedding matrix — conceptually
  tidy, since each axis *is* a vocabulary entry, and a **7 GB** array for two
  models sharing 42k tokens. It killed the process outright on the
  Qwen/GPT-2 pair. The identity bought nothing either: the nearest vocabulary
  token to a readout state is its largest component, which `topk` already
  reports. Now `None`, which every consumer already had to handle.
- The viewer now reads the per-run `model` field (added writer-side in the
  previous change but never surfaced) and shows it in the runs panel — the
  point of a cross-model scene.

### Viewer inspector parity (roadmap M3)
The web viewer is the *shareable* surface — it is what someone sees when you
send them a link — but its inspector showed less than the explorer's, because
the two readouts it lacked depend on data far too large to ship in a scene:
the `(V, D)` embedding matrix (semantic neighbors) and the
`2 × (L-1) × T × D` residual components (the attention/MLP split).
- `pipeline.attach_inspector` resolves both *before* export, where they
  collapse to almost nothing: the k nearest vocabulary tokens per state as
  indices into a compact table of only the strings that appear, and the
  attn/MLP share per state, which is two numbers rather than two
  D-dimensional vectors. A 15-token GPT-2 scene gains ~0.9 s and stays 90 KB.
- Carried additively in `.mtj` as a per-run `inspector` record (documented in
  `docs/mtj-format.md`), attached by the explorer's export button and by
  `mottled export`. Runs missing either source contribute what they have
  rather than failing the export.
- The bundled `scene-abc`, `single` and `gpt2-capitals` samples were
  regenerated to carry it.

### Fixed: Streamlit app tests broke on Streamlit 1.61
`AppTest.from_file` resolves a *relative* path against the file that calls
it as of 1.61 (older releases resolved against the working directory), so
`"ui.py"` became `tests/ui.py` and six app tests failed — on `main` as much
as anywhere, the moment CI installed the new release. The path is now
absolute, in one place (`tests/apptest.py`), so the tests no longer depend on
which behaviour the installed Streamlit has. Verified against 1.61 itself.

### Audit: within-model assumptions applied across models
Until three changes ago, "two runs" always meant "two prompts through one
model". Cross-model scenes made that false, and two bugs of the same shape
had already surfaced (`_assemble_scene`, the explorer's A/B panel), so the
rest of the codebase was swept for the same assumption. Three more found:

- **The layer scrubber silently truncated to the shallowest run.** `render`
  sized the animation with `min` over the runs' path lengths, so on a
  13-layer vs 7-layer scene the slider stopped at layer 6 and the deeper
  model's entire second half was unreachable — with nothing saying so. It now
  spans the deepest run; a shorter run's marble rests at its final state.
- **Scene files identified the model only globally.** `meta` describes run 0,
  which is simply wrong for a scene whose runs are different models. Each run
  now carries its own `model` (additive).
- **The trained SAE was offered by hidden width alone.** Width identifies a
  model's residual stream only when the states *are* a residual stream; a
  readout-space trajectory's axes are vocabulary entries, so a width
  collision would have offered a residual SAE for probability vectors. The
  guard now keys on the space, not the number.

### The atlas, reachable
The cross-model work was API- and CLI-only; the explorer can now drive it.
- A **"Compare models"** field in the sidebar: name other models and they are
  drawn on the same terrain for the current prompt (via
  `pipeline.run_model_scene`, in readout space).
- A **Model comparison** panel (`ui.render_model_comparison`, pure — it takes
  the Streamlit module as an argument, so its wording is tested without a
  browser) reporting readout divergence per normalized layer, the CKA layer
  alignment *with which rows are too flat to be believed*, and the
  step-by-step generation split when both runs carry a decode record.
- Fixed: the A/B comparison panel called the layer-for-layer `compare` on
  whatever two runs were present, which raises on runs of differing depth.
  It is now shown only where it is defined — the same class of bug the
  cross-model scene hit in `_assemble_scene`.

### The decode axis crossed with the model axis
The two axes Mottled added this cycle — generation (M1) and models (M6) —
now meet: *where do two models' generations part company?*
- `crossmodel.compare_generations`: two free-running generations of the same
  prompt, step by step — who chose what, with what probability and what
  spread. It reports `comparable_steps` and stops there, because **after the
  models choose differently they are continuing different texts**, and a
  step-by-step divergence past that point compares answers to different
  questions. The boundary is measured, not glossed.
- `crossmodel.forced_divergence`: both models scored on one fixed text
  (teacher forcing), so every position stays like-for-like all the way down —
  "would B have said what A said, here?" Needs identical tokenization, for
  the same reason `layer_similarity` does, and refuses otherwise.
- On GPT-2 vs DistilGPT-2 given *"The residual stream moves, turns, and
  settles"*, both complete it with `" into"` and part company on the very
  next token: GPT-2 continues `" the ground."`, DistilGPT-2 `" a new state
  of equilibrium."`

### The cross-model atlas (roadmap M6)
`compare.py` could only compare runs inside one model — same depth, same
width. `crossmodel.py` compares *models*, which share neither, and often not
a tokenizer either. It builds on the one thing they do share: the text they
read out into.

- **Readout space** (`crossmodel.readout_space`): every state becomes the
  next-token distribution it predicts over the vocabulary all the models
  share, with the mass spent on tokens only one model knows kept in a visible
  `⟨unshared⟩` bucket rather than renormalised away. It is a real shared
  coordinate system, so `project_joint`, the terrain and both viewers accept
  it unchanged — different architectures on one manifold.
- `crossmodel.compare_models` measures where two models' readouts diverge,
  layer by layer (Jensen-Shannon on the shared vocabulary), resampling onto a
  common depth first, because layer 6 of a 12-layer model is not layer 6 of a
  32-layer one.
- `crossmodel.layer_similarity` answers the other question — which layer of B
  matches layer *l* of A — with CKA, which needs no alignment because it is
  invariant to width, rotation and scale. It requires *paired* states and
  decides that on the token **strings**, not their count: two tokenizers can
  produce the same number of pieces while cutting the text in different
  places, and pairing those would compare non-counterparts.
- **The measurement reports whether it is identified.** CKA on a raw residual
  stream saturates: a few very-high-variance dimensions shared by every layer
  dominate, so every layer looks ~1.0 similar to every other. On GPT-2 vs
  DistilGPT-2 over 45 tokens, raw CKA leaves the middle rows flat to within
  0.001 — an argmax that is pure noise — while z-scoring each dimension
  recovers a **monotone, proportional** correspondence (13 layers onto 7).
  Standardizing is therefore the default, `LayerAlignment.contrast` reports
  how far each row's winner beats its field, and the docstring states the
  cost of the trade: exact isotropic-scale invariance is kept, exact rotation
  invariance is not (~0.96 for a rotated copy).
- `pipeline.run_model_scene` builds a scene from several models on one
  prompt; `mottled export PROMPT --models a,b` writes it. New sample
  `viewer/samples/models-gpt2-distilgpt2.mtj`.
- Fixed along the way: `_assemble_scene` crashed when runs had different
  depths (it always ran the layer-for-layer `compare`). The pairwise table is
  now simply absent where it is undefined, instead of fabricated or fatal.

## 0.2.0 — 2026-07-29

Two new axes (generation, closed models), real SAEs with their calibration
measured rather than assumed, honest picking shared between both viewers, and
a smaller `ui.py`.

### A smaller core (roadmap M5)
- `ui.py` (1262 lines, carrying the pipeline, two renderers and the app at
  once) is split into **`pipeline.py`** (capture → project → density →
  terrain → paths) and **`render.py`** (the Plotly scene and the SAE feature
  field), leaving `ui.py` the Streamlit shell. Both new modules are pure —
  no Streamlit, no browser — so a scene builds and draws identically from a
  notebook, a script, the CLI or the server.
- **The flat public API is unchanged**: `ui` re-exports everything, so
  `from ui import run_pipeline, render, run_scene, …` keeps working exactly
  as the README documents. New code should import from `pipeline` / `render`.

### Picking you can trust (roadmap M3)
- `viewer/bvh.js` ports `bvh.py`'s BVH over trajectory segments to the web
  viewer, and **`tests/test_bvh_conformance.py` pins the two together** —
  identical segments and rays through both implementations, comparing the
  picked index, ray parameter, distance and point. The same ray must choose
  the same segment in both languages, which is what makes the explorer and
  the viewer one tool. This retires `bvh.py`'s "not wired into a live
  surface" caveat.
- The viewer now picks by casting a real camera ray at that index instead of
  scanning stored layer points in screen space: the cursor grabs **anywhere
  along a trajectory**, reads the **fractional layer** it landed at
  ("layer 8.4"), and costs a BVH descent per run rather than O(N·L) per
  frame. Pick tolerance tightened 14px → 6px — a continuous line needs no
  slack, and the tolerance is also the worst-case error when lines bundle.
- **Click-to-pin**: a click freezes the inspector on that reading (Escape or
  a click on empty space clears it); orbit and pan never pin.

### Closed-model producer (roadmap M4)
- `models/logprobs.py`: per-step API top-k logprobs → `StateTrajectory`.
  A hosted API exposes no residual stream, so depth is unavailable: the
  animated axis becomes **decode time** and the moving point is the model's
  own output distribution over the observed tokens. The mass the API did
  *not* report gets its own visible `⟨unreported⟩` bucket rather than being
  renormalised away, so each step's vector sums to 1 honestly.
- The trajectory states its own ceiling — `meta.degraded`, `meta.absent`
  (residual stream, per-layer readout, attention, decomposition), and
  `entropy_is_lower_bound` (top-k truncation can only under-count entropy) —
  and carries the same decode-record schema as `generate_and_capture`, so
  surfaces built for one work for the other.
- `from_openai_logprobs` adapts OpenAI-style chat-completion responses (SDK
  objects or plain dicts); any provider can be mapped into the neutral shape.
- `ui.degraded_note` (pure, tested) renders that ceiling as a banner above
  the scene in the explorer.

### Real SAEs, measured (roadmap M2, first slice)
- `sae.fetch_from_hub`: download a trained SAE from any SAELens-format HF
  repo (default: `jbloom/GPT2-Small-SAEs-Reformatted`, layer-8 resid_pre)
  with no `sae-lens` dependency — same fail-closed gates (standard ReLU
  only, no activation normalization, exact `apply_b_dec_to_input` fold,
  now shared via `_require_standard`). `mottled-convert-sae fetch` drives
  it from the CLI.
- `sae.fit_report`: measured calibration of a dictionary against a capture
  (per-layer median reconstruction error + firing density, best layer).
  Provenance is not calibration — public GPT-2 SAEs are trained on
  TransformerLens-processed residuals (folding/centering changes residual
  values while preserving the function), so the same SAE reads ~24% error
  on a TL capture and ~340% on raw HF states. The explorer prints the
  measured fit wherever features are shown and calls a bad fit
  extrapolation, pointing at the calibrated TL pairing.
- The explorer defaults GPT-2-width captures to the trained dictionary
  (fetched once, cached; untick for the demo), and feature labels flow
  through `SAE.feature_label` everywhere.
- Scenes carry real features: `ui.attach_features` computes the dominant
  feature per state plus the dictionary's measured fit, `.mtj` scene runs
  carry it additively (`features`: top_id/top_act/recon_error/best_layer/
  source/hook), and the explorer's export attaches it whenever a trained
  dictionary is active. New sample `viewer/samples/gpt2-features.mtj`: the
  calibrated TL pairing (capitals A/B), where the measured fit finds the
  training hook on its own — best layer 8, ~21% error, 0.15% firing.

### Generation axis (roadmap M1)
- `ROADMAP.md`: the end goal (Mottled 1.0 — the honest atlas of latent
  dynamics) decomposed into milestones M1–M6.
- `capture.generate_and_capture`: autoregressive decode (greedy or seeded
  sampling, EOS-aware) followed by a single capture of the completed
  sequence — exact for causal models, so the decode axis costs no new
  interchange type. Per-step decode records (token, id, probability,
  entropy of the actual sampling distribution) travel in
  `meta["generation"]`; tests pin causal exactness and step fidelity
  against the model's own stepwise forward passes.
- The synthetic backend generates with its own logit lens
  (`models.synthetic.generate_and_capture`), so the decode axis works
  without torch.
- The decode axis is wired through every surface: `MarbleConfig`
  (`generate_tokens`, `generate_temperature`; cache keys bumped), scene
  `.mtj` files (additive per-run `generation` record), the capture API
  (`POST /api/scene` accepts `generate` / `temperature`, validated),
  `mottled export --generate N [--temperature T]`, and the explorer
  (decode knobs, inline decode header, `+`-prefixed open-diamond
  generated trajectories, per-step decode inspector).

### Substance: real analysis, not demo
- `sae.from_sae_lens` / `sae.from_state_dict` load a **real, trained** SAE
  (SAELens' standard SAE is a direct array copy of Mottled's ReLU forward);
  non-standard architectures (gated/JumpReLU/top-k) are rejected loudly, and an
  `apply_b_dec_to_input=False` SAE is folded into `b_enc` so it still converts
  exactly. The `mottled-convert-sae` CLI (`convert_sae.py`) drives it (`sae-lens`
  optional).
- `intervene.direction_from_token` / `direction_from_contrast`: steering deltas
  derived from data (an embedding axis, a diff-of-means) instead of hand-picked
  numbers. `intervene.faithfulness` + `target_logit_shift` score a steer against
  a **norm-matched random control**, so a flip's cause can be attributed to the
  direction rather than the perturbation size. Surfaced in `ui.run_intervention`.
- `models.hooked.from_hooked_transformer`: optional **TransformerLens**
  producer — any `HookedTransformer` becomes a `StateTrajectory` (no hard dep).

### Trust: fidelity made unavoidable
- The explorer prints a **projection-fidelity header** above every scene and
  flags low-preservation states with an amber ✕ on the terrain; the collapsed
  Uncertainty panel is no longer the only place fidelity is shown.
- `attractor.explain(..., quality=)` folds the basin's own neighborhood
  preservation into the prose ("suggestive, not established" when low).
- New **"What this is — and is not"** panel (UI) + README section; the web
  viewer's uncertainty overlay now defaults **on** when a scene carries SE.

### Adoption & sustainability
- **Relicensed to Apache-2.0** (from GPL-2.0) to match the interpretability
  ecosystem; added `NOTICE`.
- `design_tokens.py` is now the **single source of truth** for the design
  language; `.streamlit/config.toml` and `viewer/style.css` mirror it and
  `tests/test_tokens.py` fails on drift.
- Dependency **floors** in `pyproject.toml`/`requirements.txt`, a pinned
  `requirements.lock`, optional `tlens`/`sae` extras, and a **PyPI publish**
  workflow (Trusted Publishing).
- A cross-language **`.mtj` conformance test** (Python writer ↔ `viewer/mtj.js`
  reader + little-endian header).

### Uncertainty visualization
- `projection.projection_quality`: measures how much a fitted projection
  distorts, per state — k-NN neighborhood preservation for any projection,
  plus reconstruction residual and explained variance for linear ones. The
  2-D picture is lossy and now says where.
- `density.compute_density(..., bootstrap=B)`: resamples the points `B`
  times and records the per-cell standard error of the density
  (`Landscape.density_se`) — a confidence field over the terrain. New
  `MarbleConfig.density_bootstrap` (default 24; cache keys bumped).
- The explorer gains an **Uncertainty** inspector panel (explained variance,
  neighborhood preservation for the selected state and per layer, density
  bootstrap SE). Scene `.mtj` files now carry `terrain.density`,
  `terrain.se`, and per-run `quality` arrays (all optional, additive).
- The web viewer gains an **uncertainty** toggle that recolors the terrain by
  its bootstrap SE, and shows per-state neighborhood fidelity on hover. The
  bundled sample scenes were regenerated to carry these layers.

### Explanatory layer
- `attractor.py`: measures why the density basin forms (per-layer step
  deceleration, settle layer), what it is made of (membership roster above
  a density threshold), and what it means (readout stabilization, entropy
  collapse, attn/MLP share of the settled writes). `explain` turns a
  report into prose generated entirely from the measurements.
- The explorer pins a measured callout to the density peak, captions the
  terrain as a density field over the states themselves, and adds a
  "Why this attractor" inspector panel with step and entropy profiles.

### SAE feature field (domain coloring)
- `projection`: PCA (exact) and UMAP (approximate) gain
  `inverse_transform` — plane coordinates back to hidden space.
- `sae.feature_field`: the SAE evaluated over the projection plane — the
  complex-plane domain-coloring analogue, with the dominant feature as the
  phase and its activation as the modulus.
- `ui.render_feature_field`: flat domain-coloring view (golden-angle hues,
  magnitude-octave rings, trajectory overlay) and a relief view lifting
  activation into z; new "SAE feature field" toggle in the explorer.
- Pipeline results now carry the fitted `projector` (cache keys bumped).

## 0.1.0 — 2026-07-14

First versioned release. Everything below landed since the MVP.

### Core
- `StateTrajectory` established as the project's interchange format:
  producers (transformers capture, Mamba, synthetic) emit one; analyses and
  viewers consume one.
- `.mtj` binary format v1 (`statefile.py`, spec in `docs/mtj-format.md`):
  full-fidelity trajectory files and compact viewer-ready scene bundles,
  with explicit forward-compatibility rules tested from Python and JS.
- Residual-stream capture with logit lens, resumable forward pass with
  causal interventions (perturb / set / noise / freeze), head-averaged
  attention capture, and exact attn/MLP residual decomposition (pinned
  against HF reference outputs on locally-built Llama and GPT-2).
- Mamba (state-space) producer via structural layout resolution — the
  abstraction is not transformer-shaped.

### Analysis
- Trajectory comparison: symmetric Hausdorff, dynamic time warping,
  shared-prefix alignment, layerwise divergence profiles.
- SAE features (applied, never trained): npz interchange, demo dictionary,
  per-state activations and top-features.
- Research metrics: path length, curvature, semantic drift, entropy
  collapse, neighbor stability, component shares.

### Viewers
- Streamlit explorer: A/B and N-prompt scenes on one shared terrain,
  animated marbles with a layer scrubber, token inspector (predictions,
  neighbors, SAE features, residual decomposition, attention), interactive
  patching panel, scene export.
- Dependency-free WebGL web viewer for `.mtj` scenes: terrain, densified
  trajectories, marbles, orbit camera, hover inspector, attention flow,
  run toggles, comparison table, drag-and-drop loading, and a capture form
  that appears when the backend is present.
- Everything styled to one design language (Incision): dark navy void,
  precision-blue accent, semantic data palette, mono-for-data typography.

### Distribution
- Pip-installable package (`pip install mottled`) with a `mottled` CLI:
  explorer (default), `serve` (viewer + capture API), `export` (prompts →
  `.mtj`).
- `serve.py`: standard-library capture backend the viewer discovers at
  runtime, so the browser can generate trajectories directly.
- GitHub Pages deployment: landing page + viewer + sample scenes
  (synthetic and real GPT-2 captures).
- CI: pytest (offline, including torch mechanism tests on locally-built
  models) + Node tests for the viewer's `.mtj` parser.
