"""Build the offline G viewer for XA-constrained RCA and inferred organ motion.

All offsets are in the normalized display coordinates of the 57% CTA mesh.
Organ modes in vertex order deform the same topology towards 45% and 69%.
These are model predictions, not independently segmented organ surfaces.
"""

import html
import json
from pathlib import Path

import numpy as np

if __package__:
    from .rca_g_cine_view import (
        _frame as _cine_frame,
        _href,
        _images,
        _renderer,
        _xy,
        load_geometry,
    )
else:
    from rca_g_cine_view import (
        _frame as _cine_frame,
        _href,
        _images,
        _renderer,
        _xy,
        load_geometry,
    )


def _offsets(modes, lengths):
    if len(modes) != 2:
        raise ValueError("Expected two displacement fields, ordered 45%, 69%")
    result = []
    for mode in modes:
        field = np.asarray(mode, dtype=float)
        if field.ndim not in (1, 2) or (field.ndim == 2 and field.shape[1] != 3):
            raise ValueError("Expected a flat displacement array or an N x 3 matrix")
        if field.size not in lengths:
            raise ValueError("Displacement field size does not match the 57% mesh")
        result.append(field.ravel().round(8).tolist())
    return result


def _frame(row, geometry):
    result = _cine_frame(row, geometry)
    result["weights"] = np.asarray(row["weights"], float).reshape(2).tolist()
    result["organShift"] = (
        np.asarray(row.get("organShift", (0, 0, 0)), float).reshape(3).tolist()
    )
    for view in ("2", "3"):
        if row.get("q" + view) is not None:
            result["q" + view] = _xy(row["q" + view], 2)
        s = result["s" + view]
        real = abs(s - round(s)) < 1e-7 and bool(row.get("measured" + view, True))
        result["measured" + view] = real
        if not real:
            result["e" + view] = None
    result["measured"] &= result["measured2"] and result["measured3"]
    return result


def build(folder, data, route=None):
    """Write cine.html using local preview paths relative to folder.

    Required data keys are frames, best (zero-based) and images (maps of
    acquired frame numbers to files for '2' and '3'). q2/q3 can supply the
    corresponding static CTA projections for the dashed reference layer.
    An individual frame may override q2/q3 for a different camera calibration.
    Each frame has continuous s2/s3, weights=[w45, w69] and optional
    organShift (XYZ). organModes maps each organ ID to a pair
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
    if set(modes) != set(expected):
        raise ValueError("Missing or extra organ IDs for the G 57% model")
    rca_lengths = {3, 3 * len(geometry.centers), 3 * len(geometry.vertex_index)}
    payload = dict(
        frames=frames,
        clips=clips,
        organModes={k: _offsets(modes[k], {size}) for k, size in expected.items()},
        rcaModes=_offsets(data["rcaModes"], rca_lengths),
        images={v: _images(folder, images[v]) for v in ("2", "3")},
        best=best,
        fps=fps,
        bestText=str(data.get("bestText", "")),
        bestLabel=str(data.get("bestLabel", "CTA 最佳匹配")),
        note=str(data.get("note", "")),
        title=str(data.get("title", "心脏与右冠联合运动")),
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
    report = (folder / data.get("report", "index.html")).resolve()
    if not report.is_relative_to(folder.parent) or report.suffix.lower() != ".html":
        raise ValueError("Expected a local HTML report")
    template = (
        Path(__file__).with_name("rca_g_4d_scene.html").read_text(encoding="utf8")
    )

    def js(value):
        raw = json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        return raw.replace("<", r"\u003c")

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
