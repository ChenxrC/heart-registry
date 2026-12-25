"""Offline G viewer for measured XA projections and inferred elastic transfer.

All offsets are in the normalized display coordinates of the 57% CTA mesh.
Organ modes in vertex order deform the same topology towards 45% and 69%.
The 15 elastic modes are packed separately from the two CTA fields. Playback
can remove the common shift or hide the elastic term without re-fitting XA.
"""

import base64
import html
import json
from pathlib import Path

import numpy as np

if __package__:
    from .rca_g_4d_view import _offsets
    from .rca_g_cine_view import (
        _href,
        _images,
        _lines,
        _renderer,
        _xy,
        load_geometry,
    )
else:
    from rca_g_4d_view import _offsets
    from rca_g_cine_view import (
        _href,
        _images,
        _lines,
        _renderer,
        _xy,
        load_geometry,
    )


def _pack(modes, size):
    """One independent quantizer per elastic mode, little-endian mode-major layout."""
    x = np.asarray(modes, dtype=float)
    if x.shape != (15, size // 3, 3) or not np.isfinite(x).all():
        raise ValueError("Expected finite 15 x N x 3 elastic modes in mesh order")
    x = x.reshape(15, size)
    scale = np.max(np.abs(x), axis=1) / 32767.0
    quant = np.rint(x / np.where(scale > 0, scale, 1.0)[:, None]).astype("<i2")
    return dict(scale=scale.tolist(), data=base64.b64encode(quant).decode("ascii"))


def _probes(points, expected):
    pairs = np.asarray(points)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or len(pairs) == 0
        or pairs.dtype.kind not in "ui"
        or any(not (1 <= k <= 5 and 0 <= j < expected[str(k)] // 3) for k, j in pairs)
    ):
        raise ValueError("Invalid reference surface probes")
    return pairs.tolist()


def _frame(row, geometry):
    delta = np.asarray(row["delta"], dtype=float).reshape(-1, 3)
    if len(delta) not in (1, len(geometry.centers), len(geometry.vertex_index)):
        raise ValueError("Unexpected RCA offsets")
    result = dict(
        delta=delta.ravel().round(8).tolist(),
        weights=np.asarray(row["weights"], float).reshape(2).tolist(),
        organShift=np.asarray(row["organShift"], float).reshape(3).tolist(),
    )
    for v in ("2", "3"):
        t = float(row["s" + v])
        result["s" + v] = t
        result["p" + v] = _xy(row.get("p" + v))
        if row.get("q" + v) is not None:
            result["q" + v] = _xy(row["q" + v])
        result["c" + v] = _lines(row.get("c" + v))
        result["f" + v] = _xy(row.get("f" + v))
        real = abs(t - round(t)) < 1.0e-7 and bool(row.get("measured" + v, True))
        result["measured" + v] = real
        score = row.get("e" + v)
        if (
            real
            and score is not None
            and (len(result["p" + v]) < 2 or not result["c" + v])
        ):
            raise ValueError(
                "Residual without a corresponding observed and projected curve"
            )
        result["e" + v] = float(score) if real and score is not None else None
    result["measured"] = (
        result["measured2"] and result["measured3"] and bool(row.get("measured", True))
    )
    result["status"] = str(row.get("status") or "")
    result["elastic"] = np.asarray(row["elastic"], dtype=float).reshape(15).tolist()
    result["elasticP95"] = float(row["elasticP95"])
    if (
        result["elasticP95"] < 0
        or min(*result["weights"], 1.0 - sum(result["weights"])) < -1e-6
    ):
        raise ValueError("Invalid elastic magnitude or CTA mixture")
    return result


def build(folder, data, route=None):
    """Write cine.html using local preview paths relative to folder.

    Required data keys are frames, best (zero-based) and images (maps of
    acquired frame numbers to files for '2' and '3'). q2/q3 can supply the
    corresponding static CTA projections for the dashed reference layer.
    An individual frame may override q2/q3 for a different camera calibration.
    Each frame has continuous s2/s3, weights=[w45, w69] and optional
    organShift (XYZ), elastic (15 coefficients), elasticP95 (mm).
    elasticModes maps each organ ID to a 15 x N x 3 array.
    wallProbes contains (label ID, zero-based vertex ID) reference pairs.
    organModes maps each organ ID to a pair
    of displacement arrays. rcaModes supports centre or vertex offsets.
    Optional clips partition the sequence by inclusive sample index.
    """
    folder = Path(folder).resolve()
    route = Path(route).resolve() if route else folder.parent / "rca_route_01"
    geometry = load_geometry(route)
    if not (route / "three-local.js").is_file():
        raise FileNotFoundError("The offline G viewer needs its local Three.js library")
    frames = [_frame(row, geometry) for row in data["frames"]]
    best = int(data["best"])
    fps = float(data.get("fps", 8))
    if len(frames) < 2 or not 0 <= best < len(frames) or not fps > 0:
        raise ValueError("Invalid G motion samples, match index or playback rate")
    clips = []
    default = dict(start=0, end=len(frames) - 1, label="观察区间")
    for clip in data.get("clips") or [default]:
        start = int(clip["start"])
        end = int(clip["end"])
        expected_start = clips[-1]["end"] + 1 if clips else 0
        if not (start == expected_start and start < end < len(frames)):
            raise ValueError("G motion clips must partition the sampled frames")
        clips.append(dict(start=start, end=end, label=str(clip["label"])))
    if clips[-1]["end"] != len(frames) - 1:
        raise ValueError("Missing trailing G motion clip")
    images = {str(k): v for k, v in data["images"].items()}
    modes = {str(k): v for k, v in data["organModes"].items()}
    expected = {str(p["id"]): len(p["v"]) for p in geometry.parts if p["id"] != 8}
    extra = {str(k): v for k, v in data["elasticModes"].items()}
    if set(modes) != set(expected) or set(extra) != set(expected):
        raise ValueError("Missing or extra organ IDs for the G 57% model")
    packed = {k: _pack(extra[k], size) for k, size in expected.items()}
    coeff = np.abs(np.array([f["elastic"] for f in frames]))
    bound = (
        geometry.scale_mm
        * np.sqrt(3.0)
        * 0.5
        * max(float(np.max(coeff @ p["scale"])) for p in packed.values())
    )
    rca_lengths = {3, 3 * len(geometry.centers), 3 * len(geometry.vertex_index)}
    payload = dict(
        frames=frames,
        clips=clips,
        organModes={k: _offsets(modes[k], {size}) for k, size in expected.items()},
        elasticModes=packed,
        packingBoundMm=bound,
        scaleMm=geometry.scale_mm,
        wallProbes=_probes(data["wallProbes"], expected),
        rcaModes=_offsets(data["rcaModes"], rca_lengths),
        images={v: _images(folder, images[v]) for v in ("2", "3")},
        best=best,
        fps=fps,
        bestText=str(data.get("bestText", "")),
        bestLabel=str(data.get("bestLabel", "CTA 最佳匹配")),
        note=str(data.get("note", "")),
        title=str(data.get("title", "右冠运动与心脏弹性传递")),
        q2=_xy(data.get("q2")),
        q3=_xy(data.get("q3")),
        centers=np.asarray(geometry.centers).round(8).tolist(),
        ring=np.asarray(geometry.vertex_index, dtype=int).tolist(),
    )
    for frame in frames:
        for view in ("2", "3"):
            if (
                frame["measured" + view]
                and round(frame["s" + view]) not in payload["images"][view]
            ):
                frame["measured" + view] = frame["measured"] = False
                frame["e" + view] = None
            if frame["e" + view] is not None and frame["e" + view] < 0:
                raise ValueError("Expected a non-negative residual or None")
    report = (folder / data.get("report", "index.html")).resolve()
    if not report.is_relative_to(folder.parent) or report.suffix.lower() != ".html":
        raise ValueError("Expected a local HTML report")
    template = (
        Path(__file__).with_name("rca_g_coupled_scene.html").read_text(encoding="utf8")
    )

    def js(value):
        raw = json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        return raw.replace("<", r"\u003c")

    if (folder.parent / "rca_g_arms_01" / "cine.html").is_file():
        template = with_arms_link(template)
    values = {
        "__THREE__": html.escape(_href(folder, route / "three-local.js")),
        "__STATIC__": html.escape(_href(folder, route / "organs.html")),
        "__REPORT__": html.escape(_href(folder, report)),
        "__RENDERER__": _renderer(),
        "__PARTS__": js(geometry.parts),
        "__DATA__": js(payload),
    }
    for key, value in values.items():
        if template.count(key) != 1:
            raise ValueError(f"Unexpected cine template marker {key}")
        template = template.replace(key, value)
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "cine.html"
    pending = folder / "cine.pending"
    pending.write_text(template, encoding="utf8")
    pending.replace(destination)
    return destination


def with_arms_link(template):
    """Link the optional extension from the same G study, without changing its fit."""
    marker = '</p><h1 id="title">'
    if 'id="armsReview"' in template or template.count(marker) != 1:
        return template
    return template.replace(
        marker,
        '　<a id="armsReview" style="color:#73ebd6;letter-spacing:0" '
        'href="../rca_g_arms_01/cine.html">远端与侧支 ↗</a>' + marker,
    )
