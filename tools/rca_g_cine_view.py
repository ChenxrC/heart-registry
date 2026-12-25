"""Build a local G cine from solved 3-D displacements and their 2-D projections.

Frames hold ordered samples, each with s2/s3 (XA frame numbers),
p2/p3 (240-pixel projected XY), e2/e3 (nullable native-pixel fit residuals),
optional c2/c3 (one or more XA paths), f2/f3 (fork points), and delta.
Delta is expressed in the existing G display frame, one XYZ per centre,
one per vertex, or a single common translation. Neither the model nor the
projections are re-fitted here. Playback visits actual supplied samples.
"""

import html
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

if __package__:
    from .rca_g_cine_geometry import load_geometry
else:
    from rca_g_cine_geometry import load_geometry


def _renderer():
    # Reuse the exact WebGL and software renderers of the local static viewer.
    # Both implement the same projection and the same two-pass depth behaviour.
    source = Path(__file__).with_name("rca_organ_scene.html").read_text(encoding="utf8")
    start = source.index("async function library(){")
    end = source.index("function draw(){", start)
    body = source[start:end]
    if "function hardware(T)" not in body or "function software()" not in body:
        raise ValueError("Unexpected G model renderer")
    return body


def _xy(values, minimum=0):
    if values is None or not len(values):
        if minimum:
            raise ValueError("Missing projected curve")
        return []
    points = np.asarray(values, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < minimum:
        raise ValueError("Expected preview XY in a 240 by 240 grid")
    return points.round(4).tolist()


def _lines(values):
    if values is None or not len(values):
        return []
    if np.asarray(values[0]).ndim == 1:
        values = [values]
    return [_xy(line, 2) for line in values if len(line)]


def _frame(row, geometry):
    delta = np.asarray(row["delta"], dtype=float).reshape(-1, 3)
    if len(delta) not in (1, len(geometry.centers), len(geometry.vertex_index)):
        raise ValueError("Motion offsets do not correspond to this G model")
    out = {"delta": delta.ravel().round(8).tolist()}
    for v in ("2", "3"):
        out["s" + v] = float(row["s" + v])
        out["p" + v] = _xy(row["p" + v], 2)
        out["c" + v] = _lines(row.get("c" + v))
        out["f" + v] = _xy(row.get("f" + v))
        score = row.get("e" + v)
        out["e" + v] = None if score is None else float(score)
    original = all(abs(out[k] - round(out[k])) < 1e-7 for k in ("s2", "s3"))
    out["measured"] = original and bool(row.get("measured", True))
    return out


def _href(folder, path):
    return quote(Path(os.path.relpath(path, folder)).as_posix(), safe="/.-_")


def _images(folder, files):
    refs = {}
    for key, filename in files.items():
        if not float(key).is_integer():
            raise ValueError("Only acquired integer XA frames can be backdrops")
        path = (folder / filename).resolve()
        if not path.is_relative_to(folder.parent):
            raise ValueError("Preview outside local research folder")
        with Image.open(path) as im:
            if im.size != (240, 240):
                raise ValueError("XA source size does not match projected XY")
            im.verify()
        refs[int(key)] = _href(folder, path)
    if not refs:
        raise ValueError("Missing XA preview frames")
    return refs


def build(folder, data, route=None):
    """Write cine.html using local preview paths relative to folder.

    Required data keys are frames, best (zero-based) and images (maps of
    acquired frame numbers to files for '2' and '3'). q2/q3 can supply the
    corresponding static CTA projections for the dashed reference layer.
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
    payload = dict(
        frames=frames,
        clips=clips,
        images={v: _images(folder, images[v]) for v in ("2", "3")},
        best=best,
        fps=fps,
        bestText=str(data.get("bestText", "")),
        bestLabel=str(data.get("bestLabel", "CTA 最佳匹配")),
        note=str(data.get("note", "")),
        title=str(data.get("title", "右冠动态配准")),
        q2=_xy(data.get("q2")),
        q3=_xy(data.get("q3")),
        centers=np.asarray(geometry.centers).round(8).tolist(),
        ring=np.asarray(geometry.vertex_index, dtype=int).tolist(),
    )
    report = (folder / data.get("report", "index.html")).resolve()
    if not report.is_relative_to(folder.parent) or report.suffix.lower() != ".html":
        raise ValueError("Expected a local HTML report")
    template = (
        Path(__file__).with_name("rca_g_cine_scene.html").read_text(encoding="utf8")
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
