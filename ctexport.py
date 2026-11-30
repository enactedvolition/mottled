"""`.mtj` -> circuit-tracer: residual states keyed by the hook they equal.

circuit-tracer (github.com/safety-research/circuit-tracer) owns its forward
pass: `ReplacementModel.setup_attribution(tokens)` re-runs the model and reads
its own hooks. It never loads a Mottled file. What a Mottled trajectory can
give it is *the states of a pass*, labelled with the TransformerLens hook
names circuit-tracer's transcoders and interventions are written against, so
that a state can be compared with -- or written into -- the matching hook.

This module is that label, and nothing more. It is a pure function over a
container (`statefile.read_container`): no model, no torch, no tokenizer
(the CLAUDE.md rule: nothing above `trajectory.py` reaches into transformer
internals). Anything that needs model weights -- the normalised MLP input a
Qwen-3 or GemmaScope transcoder actually reads -- is *not* derived here; see
`scripts/ct_agreement.py`, which derives it with the model and says so.

Convention, from `capture.HookCapture` (forward hooks on the decoder blocks,
NOT HF `output_hidden_states`):

    hidden[0]       = input to block 0           = blocks.0.hook_resid_pre
    hidden[l]       = input to block l           = blocks.l.hook_resid_pre
    hidden[l + 1]   = output of block l          = blocks.l.hook_resid_post
    hidden[n_blocks]= output of the last block, BEFORE the final norm
                      (HF's last `output_hidden_states` entry is AFTER it
                      for Llama/Qwen/Gemma -- the two differ there)
    components["attn"][l] = block l's attention module output
                      = blocks.l.hook_attn_out    (pre-norm blocks only)
    components["mlp"][l]  = block l's MLP module output
                      = blocks.l.hook_mlp_out == blocks.l.mlp.hook_out
                                                  (pre-norm blocks only)
    hidden[l] + attn[l]  = blocks.l.hook_resid_mid (pre-norm blocks only)

"Pre-norm blocks only": Gemma-2/3 put a norm *after* the attention and MLP
modules inside the block, so the module output Mottled hooks is not the
residual write and the three component rows above are not emitted for them.

    exp = export("run.mtj")
    exp.hooks["blocks.3.hook_resid_post"]   # (T, D) float32
    exp.token_ids, exp.n_layers, exp.model, exp.limits
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

import statefile

# Families whose decoder block normalises the attention / MLP output before
# adding it to the stream (HF Gemma2DecoderLayer / Gemma3DecoderLayer:
# post_attention_layernorm, post_feedforward_layernorm). For them the module
# output is not the residual write. Matched against meta["family"] and the
# model id, lower-cased; an unknown family is reported as a limit, not trusted.
POST_NORM_MARKERS = ("gemma2", "gemma-2", "gemma3", "gemma-3", "olmo2", "olmo-2")
PRE_NORM_MARKERS = ("llama", "qwen", "mistral", "gpt2", "gpt-2", "gpt_neox", "neox",
                    "pythia", "phi")

RESIDUAL_DEFINITION = (
    "hidden[0] = input to decoder block 0 (embedding stream, after any "
    "model-specific embedding scale); hidden[l+1] = output of decoder block l "
    "(residual stream after the block's attention and MLP writes, before the "
    "final norm). Captured with forward hooks on the blocks (capture.HookCapture), "
    "batch size 1, no padding, stored float32.")


class ExportError(ValueError):
    """The container cannot be exported faithfully. Never silently patched."""


@dataclass
class CircuitTracerExport:
    hooks: dict[str, np.ndarray]          # TL hook name -> (T, D) float32
    token_ids: list[int] | None           # None when the file cannot prove them
    token_ids_source: str                 # "meta.token_ids" | "vocab" | "unavailable"
    tokens: list[str]                     # Mottled's cleaned token strings
    n_layers: int                         # decoder blocks (= circuit-tracer cfg.n_layers)
    n_tokens: int
    d_model: int
    model: str | None
    revision: str | None
    family: str | None
    compute_dtype: str | None             # meta["dtype"]: what the pass ran in
    stored_dtype: str = "float32"
    residual_definition: str = RESIDUAL_DEFINITION
    prompt: str | None = None
    limits: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def resid_pre(self) -> np.ndarray:
        """(n_layers, T, D): blocks.l.hook_resid_pre for every block."""
        return np.stack([self.hooks[f"blocks.{l}.hook_resid_pre"]
                         for l in range(self.n_layers)])

    def resid_post(self) -> np.ndarray:
        """(n_layers, T, D): blocks.l.hook_resid_post for every block."""
        return np.stack([self.hooks[f"blocks.{l}.hook_resid_post"]
                         for l in range(self.n_layers)])

    def metadata(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("hooks")
        d["hook_names"] = sorted(self.hooks, key=_hook_sort_key)
        return d


def _hook_sort_key(name: str):
    parts = name.split(".")
    return (int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1, name)


def _architecture(meta: dict) -> str:
    key = f"{meta.get('family', '')} {meta.get('model', '')}".lower()
    if any(m in key for m in POST_NORM_MARKERS):
        return "post-norm"
    if any(m in key for m in PRE_NORM_MARKERS):
        return "pre-norm"
    return "unknown"


def _token_ids(manifest: dict, meta: dict, limits: list[str]):
    ids = meta.get("token_ids")
    tokens = manifest["tokens"]
    if ids is not None:
        ids = [int(i) for i in ids]
        if len(ids) != len(tokens):
            raise ExportError(f"meta.token_ids has {len(ids)} ids for {len(tokens)} tokens")
        return ids, "meta.token_ids"
    vocab = manifest.get("vocab")
    if vocab is None:
        limits.append(
            "token ids unavailable: the file has neither meta.token_ids (written by "
            "captures from this version on) nor a vocabulary (`mottled capture --full`). "
            "Re-tokenising meta.prompt is NOT proof of the ids the states came from; "
            "pass ids explicitly or recapture.")
        return None, "unavailable"
    # vocab entries are Mottled-cleaned strings (capture._clean_token maps
    # SentencePiece/BPE space markers to ' ' and 'Ċ' to '\\n'), so the reverse
    # map can be ambiguous. Refuse rather than guess.
    index: dict[str, list[int]] = {}
    for i, tok in enumerate(vocab):
        index.setdefault(tok, []).append(i)
    out = []
    for pos, tok in enumerate(tokens):
        hits = index.get(tok, [])
        if len(hits) != 1:
            limits.append(
                f"token ids unavailable: position {pos} token {tok!r} maps to "
                f"{len(hits)} vocabulary ids after Mottled's token cleaning")
            return None, "unavailable"
        out.append(hits[0])
    limits.append("token ids reconstructed from the cleaned vocabulary (unique match "
                  "at every position); exact but indirect -- prefer meta.token_ids")
    return out, "vocab"


def export_container(manifest: dict, arrays: dict[str, np.ndarray],
                     strict: bool = True) -> CircuitTracerExport:
    """Label a kind:"trajectory" container's states with circuit-tracer hooks.

    `strict` raises on anything that makes the states not a clean single
    pass of a named model (interventions, a positions subset, no hidden
    array). With strict=False those become entries in `limits` -- the
    export is then for inspection only, not for injection.
    """
    if manifest.get("kind") != "trajectory":
        raise ExportError(f"expected a kind:'trajectory' .mtj, got {manifest.get('kind')!r} "
                          "(scenes carry projected coordinates, not the residual stream)")
    if "hidden" not in arrays:
        raise ExportError("container has no 'hidden' array")
    hidden = np.asarray(arrays["hidden"], dtype=np.float32)
    if hidden.ndim != 3:
        raise ExportError(f"hidden must be (L, T, D), got shape {hidden.shape}")
    L, T, D = hidden.shape
    n_blocks = L - 1
    if n_blocks < 1:
        raise ExportError("hidden has a single layer: no block outputs to export")
    meta = manifest.get("meta", {}) or {}
    tokens = list(manifest.get("tokens", []))
    if len(tokens) != T:
        raise ExportError(f"{len(tokens)} tokens for {T} positions")

    limits: list[str] = []

    def problem(msg: str):
        if strict:
            raise ExportError(msg + " (strict=False to export for inspection only)")
        limits.append("NOT A CLEAN PASS: " + msg)

    if meta.get("interventions"):
        problem("trajectory was captured under interventions (meta.interventions); "
                "its states are not the model's own pass")
    if meta.get("positions") is not None:
        problem(f"trajectory keeps only positions {meta['positions']}; circuit-tracer "
                "needs every position of the sequence")
    if meta.get("lens", {}).get("kind", "logit") != "logit":
        limits.append("logits were read with a non-default lens; hidden states are "
                      "unaffected (the lens is readout only)")
    if meta.get("generation"):
        limits.append("sequence includes decoded tokens (meta.generation); the states "
                      "are one teacher-forced pass over prompt+continuation")
    backend = meta.get("backend")
    if backend not in ("transformers", None):
        limits.append(f"producer backend is {backend!r}, not capture.py's HF hooks; the "
                      "layer convention is whatever that producer wrote (models/external.py "
                      "cannot tell an embedding row from a first block output)")

    model = meta.get("model")
    revision = meta.get("revision")
    if not model:
        limits.append("no model id in meta: identity unproven")
    if not revision:
        limits.append("no hub revision in meta (local path or in-process model): the "
                      "exact weights are unproven; circuit-tracer loads whatever the hub "
                      "serves today")
    dtype = meta.get("dtype")
    if dtype and dtype != "float32":
        limits.append(f"the pass ran in {dtype}; stored as float32, so values carry "
                      f"{dtype} rounding and will not match a float32 circuit-tracer run "
                      "to float32 tolerance")
    if dtype is None:
        limits.append("compute dtype not recorded")

    hooks: dict[str, np.ndarray] = {}
    for l in range(n_blocks):
        hooks[f"blocks.{l}.hook_resid_pre"] = hidden[l]
        hooks[f"blocks.{l}.hook_resid_post"] = hidden[l + 1]

    comps = {k.split(".", 1)[1]: np.asarray(v, dtype=np.float32)
             for k, v in arrays.items() if k.startswith("components.")}
    arch = _architecture(meta)
    if comps:
        bad = [k for k, v in comps.items() if v.shape != (n_blocks, T, D)]
        if bad:
            raise ExportError(f"component arrays {bad} are not ({n_blocks}, {T}, {D})")
        if arch == "pre-norm":
            if "attn" in comps:
                for l in range(n_blocks):
                    hooks[f"blocks.{l}.hook_attn_out"] = comps["attn"][l]
                    hooks[f"blocks.{l}.hook_resid_mid"] = hidden[l] + comps["attn"][l]
            if "mlp" in comps:
                for l in range(n_blocks):
                    hooks[f"blocks.{l}.hook_mlp_out"] = comps["mlp"][l]
                    hooks[f"blocks.{l}.mlp.hook_out"] = comps["mlp"][l]
            limits.append("hook_resid_mid is DERIVED (hidden[l] + attn[l]), not hooked; "
                          "float32 addition order can differ from the model's own sum by "
                          "~1 ulp")
        else:
            limits.append(f"components present but architecture is {arch!r}: attn/MLP "
                          "module outputs are not the residual writes there, so "
                          "hook_attn_out / hook_resid_mid / hook_mlp_out are not exported")
    else:
        limits.append("no attn/MLP components (capture_components=False): only "
                      "hook_resid_pre / hook_resid_post are available, so a transcoder "
                      "reading hook_resid_mid, ln2.hook_normalized or mlp.hook_in "
                      "cannot be fed from this file")
    limits.append("transcoder inputs ln2.hook_normalized / mlp.hook_in (GemmaScope, "
                  "Qwen-3 PLTs) are the NORMALISED resid_mid; they need the model's "
                  "norm weights and are never exported from the file alone")

    if meta.get("positions") is not None:
        ids, ids_source = None, "unavailable"
        limits.append("token ids withheld: meta.token_ids covers the full sequence but "
                      "only a subset of positions was kept")
    else:
        ids, ids_source = _token_ids(manifest, meta, limits)
    provenance = {k: meta.get(k) for k in ("backend", "device", "dtype", "revision",
                                           "family", "lens", "generation")
                  if meta.get(k) is not None}
    if manifest.get("analysis"):
        provenance["analysis"] = manifest["analysis"]
    provenance["schema"] = manifest.get("schema")

    return CircuitTracerExport(
        hooks=hooks, token_ids=ids, token_ids_source=ids_source, tokens=tokens,
        n_layers=n_blocks, n_tokens=T, d_model=D, model=model, revision=revision,
        family=meta.get("family"), compute_dtype=dtype, prompt=meta.get("prompt"),
        limits=limits, provenance=provenance)


def export(path_or_fh, strict: bool = True) -> CircuitTracerExport:
    """Read the first container of a .mtj and export it (see export_container)."""
    manifest, arrays = statefile.read_container(path_or_fh)
    return export_container(manifest, arrays, strict=strict)


def check_tokens(exp: CircuitTracerExport, ct_token_ids) -> list[str]:
    """Problems that make `exp` not the pass circuit-tracer would run on
    `ct_token_ids` (the 1-D ids from `ReplacementModel.ensure_tokenized`).
    Empty list = the sequences agree."""
    ct = [int(i) for i in ct_token_ids]
    if exp.token_ids is None:
        return ["export has no proven token ids; cannot check alignment"]
    if exp.token_ids == ct:
        return []
    out = [f"token ids differ: mottled {exp.token_ids} vs circuit-tracer {ct}"]
    if len(ct) == len(exp.token_ids) + 1 and ct[1:] == exp.token_ids:
        out.append("circuit-tracer prepended a special token (ensure_tokenized adds BOS/"
                   "PAD when the first id is not special) that the Mottled capture "
                   "lacks; recapture with input_ids=ensure_tokenized(prompt)")
    return out


def save_npz(exp: CircuitTracerExport, path_or_fh) -> None:
    """hooks as npz arrays + metadata JSON under the '__meta__' key."""
    payload = {name: arr for name, arr in exp.hooks.items()}
    payload["__meta__"] = np.frombuffer(
        json.dumps(statefile.finite_json(exp.metadata())).encode("utf-8"), dtype=np.uint8)
    np.savez(path_or_fh, **payload)


def load_npz(path_or_fh) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(path_or_fh) as z:
        meta = json.loads(bytes(z["__meta__"]).decode("utf-8"))
        hooks = {k: z[k] for k in z.files if k != "__meta__"}
    return hooks, meta
