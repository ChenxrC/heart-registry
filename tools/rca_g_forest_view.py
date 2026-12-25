"""Build the offline G forest viewer from a solved, consistently indexed surface.

The display pairs are retained for comparison with arms. They are NOT the
optimizer's time coordinates. Each acquired image has one fitted pose, even
when the same S2 image occurs in two adjacent display pairs.
"""

import base64
import html
import json
from pathlib import Path

import numpy as np

if __package__:
    from .rca_g_cine_geometry import load_geometry
    from .rca_g_cine_view import _href, _images, _renderer
else:
    from rca_g_cine_geometry import load_geometry
    from rca_g_cine_view import _href, _images, _renderer


def _pack(a, dtype="<f4"):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype)).decode("ascii")


def _array(a, shape):
    value = np.asarray(a)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite {shape}, found {value.shape}")
    return value


def _mesh(surface, geo):
    """Send one face list, not independently meshed tubes or per-frame caps."""
    names = list(surface["ids"])
    n = len(surface["reference"])
    faces = _array(surface["faces"], (len(surface["faces"]), 3))
    labels = _array(surface["labels"], (n,))
    if (
        faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= n
        or labels.dtype.kind not in "iu"
        or len(names) != 7
        or set(labels) != set(range(len(names)))
    ):
        raise ValueError("Invalid G surface indices")
    ref = _array(surface["reference"], (n, 3))
    sequence = _array(surface["vertices"], (36, n, 3))
    delta = geo.display_delta(sequence - ref)
    unit = max(1e-10, np.max(np.abs(delta)) / 32765.0)
    qc = surface.get("qc", {}).get("frames", [])
    return dict(
        ids=names,
        reference=_pack(geo.display_delta(ref) + geo.centers.mean(0)),
        labels=_pack(labels, "u1"),
        faces=_pack(faces, "<u4"),
        delta=_pack(np.rint(delta / unit), "<i2"),
        unit=float(unit),
        strain=[float(row["after"]["strain_p95_pct"]) for row in qc]
        if len(qc) == len(sequence)
        else [],
    )


def _read(path):
    text = path.read_text(encoding="utf8")
    decoder = json.JSONDecoder()
    marker = "const parts="
    parts, pos = decoder.raw_decode(text, text.index(marker) + len(marker))
    if text[pos : pos + 6] != ",data=":
        raise ValueError("Unexpected cine payload")
    return parts, decoder.raw_decode(text, pos + 6)[0]


def _evidence(item, size):
    px = item["px"]
    ix = list(map(int, item.get("ix", [])))
    if any(i < 0 or i >= size for i in ix) or (ix and len(set(ix)) != item["n"]):
        raise ValueError("Constraint index outside the selected centerline")
    return dict(
        direct=bool(item["direct"]),
        n=int(item["n"]),
        px=float(px) if px is not None else None,
        ix=ix,
    )


def _segments(out, data, old, frames, geo):
    baseline = {b["id"]: b for b in old["branches"]}
    names = list(data["mesh"]["ids"])
    if set(names) != {"M", "D1", "B1", "B2", "B3", "B4", "B5"}:
        raise ValueError("Expected G trunk, extension and five candidate branches")
    result = []
    for name in names:
        trunk = name == "M"
        if trunk:
            meta = dict(label="右冠主干", kind="main", confidence="57% CTA 主干复核线")
            path = out.parent / "rca_g_01" / "curve_57.png"
        else:
            prior = baseline[name]
            if int(data["roots"][name]) != prior["root"]:
                raise ValueError(f"Wrong baseline branch attachment for {name}")
            meta = {k: prior[k] for k in ("label", "kind", "confidence")}
            path = out.parent / "rca_g_arms_01" / prior["image"]
        if not path.is_file() or not path.resolve().is_relative_to(out.parent):
            raise ValueError("Missing local CTA review")
        n = len(data["reference"][name])
        ref = _array(data["reference"][name], (n, 3))
        motion = _array(data["motion"][name], (36, n, 3))
        if trunk and not np.allclose(ref, geo.xyz_mm, atol=0.05):
            raise ValueError("Main reference differs from G 57%")
        rows = [[_evidence(e, n) for e in row] for row in data["evidence"][name]]
        if len(rows) != 36 or any(len(x) != 2 for x in rows):
            raise ValueError(f"Missing evidence row for {name}")
        # Prefer an exposure pair with local constraints in both views.
        # If none exist retain the CTA study's manual inspection position.
        preferred = 15 if trunk else prior["review"]
        review = max(
            range(1, 37),
            key=lambda k: (
                sum(e["direct"] for e in rows[k - 1]),
                min(e["n"] for e in rows[k - 1]),
                -abs(k - preferred),
            ),
        )
        b = dict(
            id=name,
            n=n,
            length=float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()),
            reference=_pack(geo.display_delta(ref) + geo.centers.mean(0)),
            xyz=_pack(geo.display_delta(motion) + geo.centers.mean(0)),
            image=_href(out, path),
            evidence=rows,
            review=review,
            **meta,
        )
        for v in ("2", "3"):
            key = "p" + v
            xy = _array(data[key][name], (36, n, 2))
            for k in range(1, 36):
                if frames[k]["s" + v] == frames[k - 1]["s" + v] and not np.allclose(
                    xy[k], xy[k - 1], atol=0.01, rtol=0
                ):
                    raise ValueError(
                        f"Repeated S{v} exposure has two {name} projections"
                    )
            # Pixel centers of native 512² detector → centered 388² crop → 240² preview.
            b[key] = _pack((xy - 61.5) * 240 / 388 - 0.5)
            if trunk:
                old_xy = np.array([row[key] for row in old["frames"][::8]])
            else:
                old_xy = np.frombuffer(base64.b64decode(prior[key]), "<f4").reshape(
                    281, prior["n"], 2
                )[::8]
            b["old" + v] = _pack(old_xy)
            b["oldN"] = old_xy.shape[1]
        result.append(b)
    return result


def _write(out, parts, payload):
    page = (
        Path(__file__).with_name("rca_g_forest_scene.html").read_text(encoding="utf8")
    )
    three = out.parent / "rca_route_01" / "three-local.js"
    if not three.is_file():
        raise FileNotFoundError("Missing local Three.js")

    def js(x):
        return json.dumps(
            x, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", r"\u003c")

    for key, value in {
        "__THREE__": html.escape(_href(out, three)),
        "__RENDERER__": _renderer(),
        "__PARTS__": js(parts),
        "__DATA__": js(payload),
    }.items():
        if page.count(key) != 1:
            raise ValueError(f"Invalid G forest template at {key}")
        page = page.replace(key, value)
    target = out / "cine.html"
    temp = target.with_suffix(".pending")
    temp.write_text(page, encoding="utf8")
    temp.replace(target)
    return target


def refresh(out):
    """Rebuild page markup only, keeping the exact immutable display payload."""
    out = Path(out).resolve()
    return _write(out, *_read(out / "cine.html"))


def build(out, data):
    """Use CTA-centered XYZ in mm and both sets of native detector XY.

    motion and mesh.vertices contain 36 poses on the S3 clock. pairs is
    1-based (S2, S3) for display. times is in 1-based S3 steps at each
    exposure. p2, p3 are already sampled on these respective clocks.
    All preview references are relative within the local artifact tree.
    """
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    geo = load_geometry(out.parent / "rca_route_01")
    source = out.parent / "rca_g_arms_01"
    _, old = _read(source / "cine.html")
    pairs = _array(data["pairs"], (36, 2))
    times = _array(data["times"], (36, 2))
    if not np.array_equal(
        pairs, [[r["s2"], r["s3"]] for r in old["frames"][::8]]
    ) or not np.allclose(times[:, 1], np.arange(1, 37)):
        raise ValueError("Mismatch between original display steps and S3 clock")
    if np.any((np.diff(pairs[:, 0]) == 0) & (np.abs(np.diff(times[:, 0])) > 1e-5)):
        raise ValueError("Repeated S2 exposure has two timestamps")
    frames = []
    for k, row in enumerate(old["frames"][::8]):
        frames.append(
            dict(
                s2=int(pairs[k, 0]),
                s3=int(pairs[k, 1]),
                t2=float(times[k, 0]),
                t3=float(times[k, 1]),
                c2=row["c2"],
                c3=row["c3"],
                old2=row["e2"],
                old3=row["e3"],
            )
        )
    payload = dict(
        frames=frames,
        default="M",
        fast=[int(k) for k in data["fast"]],
        branches=_segments(out, data, old, frames, geo),
        mesh=_mesh(data["mesh"], geo),
    )
    for key in ("images", "shifted"):
        if key in old:
            payload[key] = {
                v: _images(out, {k: source / path for k, path in old[key][v].items()})
                for v in ("2", "3")
            }
    return _write(out, geo.parts[:7], payload)
