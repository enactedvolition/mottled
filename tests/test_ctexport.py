"""ctexport.py: .mtj -> circuit-tracer hook names.

What is pinned is the *label*: that the array exported as
`blocks.l.hook_resid_post` is the value an independent read of the same
model at that point gives (HF `output_hidden_states`, and a forward
pre-hook on the norm that reads resid_mid), not merely an array of the
right shape. The live comparison against circuit-tracer itself, on a model
with public transcoders, is `scripts/ct_agreement.py` (it downloads GBs).
"""
import io
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import ctexport  # noqa: E402
import statefile  # noqa: E402
import tiny  # noqa: E402
from capture import capture  # noqa: E402

PROMPT = "the capital of france is"
N_BLOCKS = 3


@pytest.fixture(scope="module")
def mtj_bytes():
    m, tok = tiny.model(n_layers=N_BLOCKS), tiny.tokenizer()
    traj = capture(m, PROMPT, tokenizer=tok, capture_components=True)
    buf = io.BytesIO()
    statefile.save(traj, buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def independent():
    """The same pass read without Mottled's hooks: HF hidden_states and
    resid_mid as the input to each block's post_attention_layernorm."""
    m, tok = tiny.model(n_layers=N_BLOCKS), tiny.tokenizer()
    ids = tok(PROMPT, return_tensors="pt")["input_ids"]
    mids, handles = {}, []
    for i, block in enumerate(m.model.layers):
        handles.append(block.post_attention_layernorm.register_forward_pre_hook(
            lambda mod, args, _i=i: mids.__setitem__(_i, args[0][0].detach().clone())))
    with torch.no_grad():
        out = m(ids, output_hidden_states=True)
    for h in handles:
        h.remove()
    return ids[0].tolist(), [h[0].numpy() for h in out.hidden_states], mids


def test_hooks_carry_the_value_an_independent_read_gives(mtj_bytes, independent):
    ids, hs, mids = independent
    exp = ctexport.export(io.BytesIO(mtj_bytes))
    assert exp.n_layers == N_BLOCKS and exp.n_tokens == len(ids)
    for l in range(N_BLOCKS):
        np.testing.assert_array_equal(exp.hooks[f"blocks.{l}.hook_resid_pre"], hs[l])
        np.testing.assert_allclose(exp.hooks[f"blocks.{l}.hook_resid_mid"],
                                   mids[l].numpy(), rtol=0, atol=1e-6)
    for l in range(N_BLOCKS - 1):
        np.testing.assert_array_equal(exp.hooks[f"blocks.{l}.hook_resid_post"], hs[l + 1])
    # the last block output is BEFORE the final norm; HF's last entry is after it
    last = exp.hooks[f"blocks.{N_BLOCKS - 1}.hook_resid_post"]
    assert not np.allclose(last, hs[-1], atol=1e-3)


def test_components_close_the_residual(mtj_bytes):
    exp = ctexport.export(io.BytesIO(mtj_bytes))
    for l in range(N_BLOCKS):
        recon = exp.hooks[f"blocks.{l}.hook_resid_mid"] + exp.hooks[f"blocks.{l}.hook_mlp_out"]
        np.testing.assert_allclose(recon, exp.hooks[f"blocks.{l}.hook_resid_post"],
                                   rtol=0, atol=1e-5)
        np.testing.assert_array_equal(exp.hooks[f"blocks.{l}.mlp.hook_out"],
                                      exp.hooks[f"blocks.{l}.hook_mlp_out"])


def test_token_ids_are_the_captured_ids(mtj_bytes, independent):
    ids, _, _ = independent
    exp = ctexport.export(io.BytesIO(mtj_bytes))
    assert exp.token_ids == ids and exp.token_ids_source == "meta.token_ids"
    assert ctexport.check_tokens(exp, ids) == []
    # circuit-tracer's ensure_tokenized prepends a special token when the
    # first id is not one; the check has to say so, not pass
    problems = ctexport.check_tokens(exp, [0] + ids)
    assert problems and "prepended" in problems[1]


def test_normalised_transcoder_inputs_are_never_exported(mtj_bytes):
    exp = ctexport.export(io.BytesIO(mtj_bytes))
    assert not any(k.endswith(("ln2.hook_normalized", "mlp.hook_in")) for k in exp.hooks)
    assert any("NORMALISED" in s for s in exp.limits)


def test_missing_provenance_is_a_limit_not_silence(mtj_bytes):
    exp = ctexport.export(io.BytesIO(mtj_bytes))
    # an in-process tiny model has no hub id or revision
    assert exp.revision is None
    assert any("revision" in s for s in exp.limits)


def _mutate(raw, **meta):
    manifest, arrays = statefile.read_container(io.BytesIO(raw))
    manifest = json.loads(json.dumps(manifest))
    manifest["meta"].update(meta)
    return manifest, arrays


def test_unclean_passes_are_refused_unless_inspecting(mtj_bytes):
    for bad in ({"interventions": [{"kind": "perturb"}]}, {"positions": [0, 2]}):
        manifest, arrays = _mutate(mtj_bytes, **bad)
        with pytest.raises(ctexport.ExportError):
            ctexport.export_container(manifest, arrays)
        exp = ctexport.export_container(manifest, arrays, strict=False)
        assert any(s.startswith("NOT A CLEAN PASS") for s in exp.limits)


def test_old_files_without_token_ids(mtj_bytes, independent):
    ids, _, _ = independent
    manifest, arrays = statefile.read_container(io.BytesIO(mtj_bytes))
    manifest = json.loads(json.dumps(manifest))
    del manifest["meta"]["token_ids"]
    exp = ctexport.export_container(manifest, arrays)      # tiny capture keeps vocab
    assert exp.token_ids == ids and exp.token_ids_source == "vocab"
    manifest.pop("vocab")
    exp = ctexport.export_container(manifest, arrays)
    assert exp.token_ids is None and exp.token_ids_source == "unavailable"


def test_post_norm_families_get_no_component_hooks(mtj_bytes):
    manifest, arrays = _mutate(mtj_bytes, family="gemma2")
    exp = ctexport.export_container(manifest, arrays)
    assert "blocks.0.hook_resid_mid" not in exp.hooks
    assert "blocks.0.hook_resid_post" in exp.hooks


def test_scene_files_are_refused():
    with pytest.raises(ctexport.ExportError, match="trajectory"):
        ctexport.export_container({"kind": "scene"}, {})


def test_npz_round_trip_and_cli(tmp_path, mtj_bytes):
    import cli

    src = tmp_path / "run.mtj"
    src.write_bytes(mtj_bytes)
    out = tmp_path / "run.ct.npz"
    assert cli.main(["export-ct", str(src), "-o", str(out), "-q"]) == 0
    hooks, meta = ctexport.load_npz(out)
    exp = ctexport.export(io.BytesIO(mtj_bytes))
    assert set(hooks) == set(exp.hooks)
    assert meta["n_layers"] == N_BLOCKS and meta["token_ids"] == exp.token_ids
    js = tmp_path / "meta.json"
    assert cli.main(["export-ct", str(src), "--json", "-o", str(js), "-q"]) == 0
    assert json.loads(js.read_text())["limits"] == exp.limits
    assert cli.main(["export-ct", str(src), "-o", str(out), "-q"]) == 1   # no clobber


def test_an_intervened_capture_runs_on_given_ids_and_exports_only_on_inspect(independent):
    from intervene import Perturb, intervene

    ids, hs, _ = independent
    m, tok = tiny.model(n_layers=N_BLOCKS), tiny.tokenizer()
    given = torch.tensor([ids[:1] + ids])           # a prepended token, as circuit-tracer does
    d = np.full(hs[0].shape[-1], 0.5, dtype=np.float32)
    branch = intervene(m, PROMPT, [Perturb(layer=2, delta=d, token=-1)], tokenizer=tok,
                       input_ids=given, capture_components=True)
    assert branch.meta["token_ids"] == given[0].tolist()
    buf = io.BytesIO()
    statefile.save(branch, buf)
    with pytest.raises(ctexport.ExportError, match="interventions"):
        ctexport.export(io.BytesIO(buf.getvalue()))
    exp = ctexport.export(io.BytesIO(buf.getvalue()), strict=False)
    assert exp.token_ids == given[0].tolist()
    assert any(s.startswith("NOT A CLEAN PASS") for s in exp.limits)
