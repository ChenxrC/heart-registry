"""Compare Pulse with the frozen forest_01 page on the very same exposures.

The older archived app used different scoring support. Only old_px supplied
by this experiment is comparable to px. Never reuse the archive's residuals.
"""

import html
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import rca_g_forest_view as forest
    from .rca_g_cine_fit import preview
    from .rca_g_cine_geometry import load_geometry
    from .rca_g_cine_view import _href, _images, _renderer
else:
    import rca_g_forest_view as forest
    from rca_g_cine_fit import preview
    from rca_g_cine_geometry import load_geometry
    from rca_g_cine_view import _href, _images, _renderer


def _measurement(e, n, previous, is_main):
    # The sample count on an XA arc and the number of unique model vertices
    # reached by its normals need not agree. Preserve both independently.
    ix = list(map(int, e.get("ix", [])))
    if any(i < 0 or i >= n for i in ix):
        raise ValueError("Evidence index outside the main model")
    row = dict(
        direct=bool(e["direct"]),
        n=int(e["n"]),
        ix=ix,
        px=None if e["px"] is None else float(e["px"]),
    )
    if not is_main:
        if row["direct"] or row["n"] or row["px"] is not None:
            raise ValueError("Expected transferred branches only")
        return row
    old_px = e.get("old_px")
    kind = e["kind"]
    if kind not in ("partial", "regular", "none"):
        raise ValueError(f"Unexpected XA evidence category {kind}")
    lines = []
    for line in e["line"] if e.get("line") is not None else []:
        xy = forest._array(line, (len(line), 2))
        if len(xy) < 2:
            raise ValueError("A visible XA segment needs at least two points")
        # Keep the segments separate even if they lie on the same 2D artery.
        lines.append(preview(xy).round(6).tolist())
    if (old_px is None) != (row["px"] is None) or (old_px is not None and not lines):
        raise ValueError("A scored frame must use one common support for both versions")
    row.update(
        old_px=None if old_px is None else float(old_px),
        kind=kind,
        line=lines,
        previous=bool(previous["direct"]),
    )
    return row


def _segments(out, data, base, geo, pairs):
    result = []
    previous = {b["id"]: b for b in base["branches"]}
    for name in data["mesh"]["ids"]:
        prior = previous[name]
        n = prior["n"]
        ref = forest._array(data["reference"][name], (n, 3))
        if name == "M" and not np.allclose(ref, geo.xyz_mm, atol=0.05):
            raise ValueError("Not the archived 57% G reference")
        if name != "M" and not np.allclose(
            ref[0], data["reference"]["M"][data["roots"][name]], atol=0.05
        ):
            raise ValueError(f"Unattached branch {name}")
        motion = forest._array(data["motion"][name], (36, n, 3))
        rows = data["evidence"][name]
        if len(rows) != 36 or any(len(x) != 2 for x in rows):
            raise ValueError("Every display step must contain both exposures")
        evidence = [
            [
                _measurement(e, n, prior["evidence"][i][j], name == "M")
                for j, e in enumerate(row)
            ]
            for i, row in enumerate(rows)
        ]
        path = (out.parent / "rca_g_forest_01" / prior["image"]).resolve()
        if not path.is_file() or not path.is_relative_to(out.parent):
            raise ValueError("Missing local CTA review")
        b = {
            k: prior[k]
            for k in ("id", "n", "length", "reference", "label", "confidence", "kind")
        }
        b.update(
            image=_href(out, path),
            evidence=evidence,
            oldXYZ=prior["xyz"],
            xyz=forest._pack(geo.display_delta(motion) + geo.centers.mean(0)),
        )
        for view in ("2", "3"):
            key = "p" + view
            xy = forest._array(data[key][name], (36, n, 2))
            repeated = np.diff(pairs[:, int(view) - 2]) == 0
            if not np.allclose(xy[1:][repeated], xy[:-1][repeated], atol=0.01, rtol=0):
                raise ValueError(f"One exposure has two projections for {name}")
            b[key] = forest._pack(preview(xy))
            # Use forest's NEW projection arrays, not its own legacy arms layer.
            b["old" + view] = prior[key]
        result.append(b)
    return result


def _write(out, parts, payload):
    template = Path(__file__).with_name("rca_g_pulse_scene.html")
    page = template.read_text(encoding="utf8")
    original = template.with_name("rca_g_forest_scene.html").read_text(encoding="utf8")
    styles = original.split("<style>", 1)[1].split("</style>", 1)[0]
    three = out.parent / "rca_route_01" / "three-local.js"
    if not three.is_file():
        raise FileNotFoundError("Missing local Three.js")

    def js(x):
        return json.dumps(
            x, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", r"\u003c")

    for key, value in {
        "__CORE_STYLE__": styles,
        "__THREE__": html.escape(_href(out, three)),
        "__RENDERER__": _renderer(),
        "__PARTS__": js(parts),
        "__DATA__": js(payload),
    }.items():
        if page.count(key) != 1:
            raise ValueError(f"Invalid pulse template at {key}")
        page = page.replace(key, value)
    target = out / "cine.html"
    temp = target.with_suffix(".pending")
    temp.write_text(page, encoding="utf8")
    temp.replace(target)
    return target


def refresh(out):
    """Regenerate the layout without re-estimation or touching the archived page."""
    out = Path(out).resolve()
    return _write(out, *forest._read(out / "cine.html"))


def build(out, data):
    """All detector data, including each visible XA polyline, are in native pixels.

    The input poses are in centered CTA millimetres, ordered by integer S3
    steps. The independent S2/S3 exposure projections have already been sampled.
    """
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = out.parent / "rca_g_forest_01"
    if out == source:
        raise ValueError("The archive must remain immutable")
    parts, base = forest._read(source / "cine.html")
    geo = load_geometry(out.parent / "rca_route_01")
    pairs = forest._array(data["pairs"], (36, 2))
    times = forest._array(data["times"], (36, 2))
    if not np.array_equal(
        pairs, [[r["s2"], r["s3"]] for r in base["frames"]]
    ) or not np.allclose(times[:, 1], np.arange(1, 37)):
        raise ValueError("New and prior exposures must match")
    if np.any((np.diff(pairs[:, 0]) == 0) & (np.abs(np.diff(times[:, 0])) > 1e-5)):
        raise ValueError("Repeated S2 exposure has two times")
    frames = [
        dict(
            s2=int(pairs[i, 0]),
            s3=int(pairs[i, 1]),
            t2=float(times[i, 0]),
            t3=float(times[i, 1]),
            oldT2=r["t2"],
            oldT3=r["t3"],
        )
        for i, r in enumerate(base["frames"])
    ]
    mesh = forest._mesh(data["mesh"], geo)
    old = base["mesh"]
    if any(mesh[k] != old[k] for k in ("ids", "faces", "reference", "labels")):
        raise ValueError("Both versions must use the same CTA topology and indexing")
    payload = dict(
        frames=frames,
        default="M",
        highlight=[int(k) for k in data["highlight"]],
        branches=_segments(out, data, base, geo, pairs),
        mesh=mesh,
        prior={k: old[k] for k in ("delta", "unit", "strain")},
    )
    for key in ("images", "shifted"):
        if key in base:
            payload[key] = {
                v: _images(out, {k: source / path for k, path in base[key][v].items()})
                for v in ("2", "3")
            }
    return _write(out, parts, payload)
