"""Scene -> animated GIF, and scene -> minified trajectory JSON.

Both read a `kind: "scene"` .mtj and use only what it already carries (the
draped points and the terrain), so neither needs a model or torch. The GIF
uses Pillow alone: the Plotly route needs a headless browser for a still.

One GIF frame is one layer, so the animation is the depth axis played forward;
it shows the projected path, which is a within-run picture, not a mechanism
(docs/validity.md).
"""
from __future__ import annotations

import numpy as np

import design_tokens as dt

MIN_SCHEMA = "mottled-min/1"
_QMAX = 65535  # uint16: ~1e-5 of the axis range, far below what 2-D drawing resolves


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _ramp(t: np.ndarray) -> np.ndarray:
    """Terrain colorscale -> (..., 3) uint8 for t in [0, 1]."""
    stops = np.array([s for s, _ in dt.TERRAIN_COLORSCALE])
    cols = np.array([_rgb(c) for _, c in dt.TERRAIN_COLORSCALE], dtype=float)
    t = np.clip(t, 0.0, 1.0)
    return np.stack([np.interp(t, stops, cols[:, k]) for k in range(3)], -1).astype(np.uint8)


def _runs(scene: dict) -> list[dict]:
    # a blast scene carries pellets on a 2x2 placeholder terrain, not paths
    # through layers, so animating it would draw something meaningless
    if scene.get("blast"):
        raise ValueError("a blast scene has pellets, not layer paths; "
                         "export a prompt scene to animate")
    runs = [r for r in scene.get("runs", []) if "points" in r]
    if not runs:
        raise ValueError("scene has no runs with draped points")
    return runs


def render_frames(scene: dict, size: int = 480):
    """One PIL image per layer: terrain, every trajectory's path up to that
    layer, and a dot on its current position. Axes are in terrain units, y up."""
    from PIL import Image, ImageDraw

    runs = _runs(scene)
    tx, ty = scene["terrain"]["x"], scene["terrain"]["y"]
    field = scene["terrain"].get("density")
    if field is None:
        field = scene["terrain"]["z"]
    field = np.asarray(field, dtype=float)
    span = np.ptp(field)
    shade = (field - field.min()) / span if span > 0 else np.zeros_like(field)
    # rows of z run along y; flip so +y is up on screen
    base = Image.fromarray(_ramp(shade)[::-1]).resize((size, size), Image.BILINEAR)

    x0, x1, y0, y1 = float(tx[0]), float(tx[-1]), float(ty[0]), float(ty[-1])

    def px(p):  # (..., 3) terrain xyz -> pixel (x, y)
        return ((p[..., 0] - x0) / (x1 - x0) * (size - 1),
                (y1 - p[..., 1]) / (y1 - y0) * (size - 1))

    colors = [_rgb(dt.MARBLE_COLORS[i % len(dt.MARBLE_COLORS)])
              for i in range(sum(r["points"].shape[0] for r in runs))]
    paths = [r["points"][n] for r in runs for n in range(r["points"].shape[0])]
    n_layers = max(p.shape[0] for p in paths)

    frames = []
    for layer in range(n_layers):
        img = base.copy()
        d = ImageDraw.Draw(img)
        for path, col in zip(paths, colors):
            upto = min(layer, path.shape[0] - 1)
            xy = list(zip(*px(path[:upto + 1])))
            if len(xy) > 1:
                d.line(xy, fill=col, width=2)
            cx, cy = xy[-1]
            d.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=col, outline=_rgb(dt.FG_1))
        d.text((8, 6), f"layer {layer}/{n_layers - 1}", fill=_rgb(dt.FG_1))
        frames.append(img)
    return frames


def export_gif(scene: dict, size: int = 480, fps: float = 6.0) -> bytes:
    """GIF bytes: the frames, then a held last frame so the end state reads."""
    import io

    frames = render_frames(scene, size)
    ms = int(round(1000 / fps))
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                   duration=[ms] * (len(frames) - 1) + [ms * 6], loop=0, optimize=True)
    return buf.getvalue()


def minify(scene: dict) -> dict:
    """The dynamics without the terrain: each trajectory's per-layer xyz as
    uint16 over the run's own axis bounds. Bounds are stored, so `expand`
    recovers positions to within range / 65535 / 2 per axis."""
    runs = _runs(scene)
    allp = np.concatenate([r["points"].reshape(-1, 3) for r in runs]).astype(np.float64)
    lo, hi = allp.min(0), allp.max(0)
    scale = np.where(hi > lo, hi - lo, 1.0)  # flat axis: everything quantises to 0
    out = []
    for r in runs:
        q = np.rint((r["points"].astype(np.float64) - lo) / scale * _QMAX).astype(np.uint16)
        out.append({"label": r["label"], "prompt": r["prompt"],
                    "trajectories": list(r.get("trajectory_labels", [])),
                    "q": q.tolist()})  # (N, L, 3)
    return {"schema": MIN_SCHEMA, "model": scene.get("meta", {}).get("model"),
            "min": lo.tolist(), "max": hi.tolist(), "runs": out}


def expand(doc: dict) -> list[np.ndarray]:
    """Inverse of `minify`: one float (N, L, 3) array per run."""
    if doc.get("schema") != MIN_SCHEMA:
        raise ValueError(f"expected schema {MIN_SCHEMA!r}, got {doc.get('schema')!r}")
    lo, hi = np.array(doc["min"]), np.array(doc["max"])
    scale = np.where(hi > lo, hi - lo, 1.0)
    return [np.array(r["q"], dtype=np.float64) / _QMAX * scale + lo for r in doc["runs"]]
