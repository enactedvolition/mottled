"""export-gif / export-min run on the bundled sample scenes: no model, no torch."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import animate
import cli
import statefile

SAMPLES = Path(__file__).resolve().parent.parent / "viewer" / "samples"
SCENE = SAMPLES / "scene-abc.mtj"


def test_gif_has_one_frame_per_layer_plus_nothing_else():
    scene = statefile.load_scene(SCENE)
    layers = scene["runs"][0]["points"].shape[1]
    gif = Image.open(io.BytesIO(animate.export_gif(scene, size=120)))
    assert gif.format == "GIF" and gif.size == (120, 120)
    assert gif.n_frames == layers


def test_gif_frames_differ_so_it_is_an_animation():
    frames = animate.render_frames(statefile.load_scene(SCENE), size=120)
    assert np.any(np.asarray(frames[0]) != np.asarray(frames[-1]))


def test_minify_roundtrip_within_stated_bound():
    scene = statefile.load_scene(SCENE)
    doc = json.loads(json.dumps(animate.minify(scene)))
    lo, hi = np.array(doc["min"]), np.array(doc["max"])
    bound = (hi - lo) / 65535 / 2 * (1 + 1e-9)
    for run, back in zip(scene["runs"], animate.expand(doc)):
        assert back.shape == run["points"].shape
        assert np.all(np.abs(back - run["points"]) <= bound + 1e-6 * np.abs(run["points"]).max(0))


def test_minified_is_much_smaller_than_the_scene():
    doc = json.dumps(animate.minify(statefile.load_scene(SCENE)), separators=(",", ":"))
    assert len(doc) < SCENE.stat().st_size / 10


def test_blast_scene_is_a_one_line_error(capsys):
    assert cli.main(["export-gif", str(SAMPLES / "blast" / "truth.mtj"), "-o", "-"]) == 1
    assert capsys.readouterr().err.count("\n") == 1


def test_cli_writes_both_and_never_clobbers(tmp_path):
    g, j = tmp_path / "s.gif", tmp_path / "s.json"
    assert cli.main(["export-gif", str(SCENE), "-o", str(g), "--size", "100"]) == 0
    assert cli.main(["export-min", str(SCENE), "-o", str(j)]) == 0
    assert g.read_bytes()[:6] == b"GIF89a"
    assert json.loads(j.read_text())["schema"] == animate.MIN_SCHEMA
    assert cli.main(["export-gif", str(SCENE), "-o", str(g)]) == 1
