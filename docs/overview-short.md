# Short version (r/MachineLearning, HN)

**Title:** Your GPT-2 SAE results may be measuring a preprocessing artifact

Public GPT-2 SAEs are trained on TransformerLens-processed residuals.
TransformerLens folds LayerNorm and centres weights, which changes residual
values without changing the model's outputs. TransformerLens 4.4's
`TransformerBridge` does not process weights by default.

The SAE here is jbloom's layer-8 `resid_pre`, run on five prompts. Layer-8
reconstruction error is 20–35% on a processed capture. On raw HF states, or
on a default TL 4 bridge, it is 43–349% (median 110%), and the SAE fires
12.9% of features instead of 0.25%. Nothing crashes. You get features, and
they are extrapolation.

Fix: call `bridge.process_weights()` or `bridge.enable_compatibility_mode()`
before capturing.

Check: measure the fit instead of trusting the label. `sae.fit_report` in
Mottled gives reconstruction error and firing density per layer; on a good
fit it finds the SAE's training layer, 8, on its own. A 20-line repro is in
the long post.

I found this in my own tool, a residual-stream trajectory viewer that prints
its projection's distortion on the picture. The long post also covers a
pre-registered lens experiment, an outside agent's study whose prediction
reversed, a null for "basins", and what none of it shows: https://github.com/enactedvolition/mottled/blob/main/docs/overview.md
