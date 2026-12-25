"""Render candidate G branches on the recorded 36-step coupled trajectory.

Uses the last movie clip only. All three-dimensional inputs are display
coordinates and all projected samples index the 240-pixel XA preview grid.
There is no frustum extrapolation, shape optimization or camera fit here.
"""

import base64
import html
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

if __package__:
    from .rca_g_cine_view import _href, _images, _renderer
else:
    from rca_g_cine_view import _href, _images, _renderer


def _source(folder):
    old = folder.parent / "rca_g_coupled_01"
    text = (old / "cine.html").read_text(encoding="utf8")
    cut = "const parts="
    decoder = json.JSONDecoder()
    parts, stop = decoder.raw_decode(text, text.index(cut) + len(cut))
    if text[stop : stop + 6] != ",data=":
        raise ValueError("No embedded coupled trajectory")
    previous, _ = decoder.raw_decode(text, stop + 6)
    clip = previous["clips"][-1]
    frames = previous["frames"][clip["start"] : clip["end"] + 1]
    if (
        [p["id"] for p in parts] != list(range(1, 9))
        or len(frames) != 281
        or len(previous["centers"]) != 193
        or len(previous["ring"]) * 3 != len(parts[-1]["v"])
        or not 69 < previous["scaleMm"] < 71
    ):
        raise ValueError("Expected G organ meshes and 36 paired steps")
    images = {}
    for v, n in (("2", 27), ("3", 36)):
        obs = [int(r["s" + v]) for r in frames[::8]]
        if (
            set(obs) != set(range(1, n + 1))
            or np.min(np.diff(obs)) < 0
            or not all(r["measured" + v] for r in frames[::8])
        ):
            raise ValueError("Incomplete G sequence")
        images[v] = _images(
            folder, {k: old / f for k, f in previous["images"][v].items()}
        )
    use = ("centers", "ring", "scaleMm", "organModes", "elasticModes")
    return parts, dict(frames=frames, images=images, **{k: previous[k] for k in use})


def _pack(x):
    return base64.b64encode(np.asarray(x, dtype="<f4").tobytes()).decode("ascii")


def _arm(folder, data, branch):
    name, kind = str(branch["id"]), branch["kind"]
    root, review = int(branch["root"]), int(branch["review"])
    n = len(branch["reference"])
    length, radius = float(branch["length"]), float(branch["radius"])
    if (
        not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,11}", name)
        or kind not in ("distal", "side")
        or not 0 <= root < len(data["centers"])
        or not 1 <= review <= 36
        or n < 2
        or not (length > 0 and 0 < radius <= 5)
    ):
        raise ValueError("Invalid track metadata")
    path = (folder / branch["image"]).resolve()
    if not path.is_relative_to(folder):
        raise ValueError("Branch evidence must stay within its own report folder")
    with Image.open(path) as image:
        image.verify()
    frames = data["frames"]
    out = dict(
        id=name,
        kind=kind,
        root=root,
        review=review,
        n=n,
        length=length,
        radius=radius,
        image=_href(folder, path),
        **{k: str(branch[k]) for k in ("label", "confidence", "detail")},
    )
    ref = np.asarray(branch["reference"], float)
    anchor = np.asarray(data["centers"][root])
    if (
        ref.shape != (n, 3)
        or not np.isfinite(ref).all()
        or np.linalg.norm(ref[0] - anchor) * data["scaleMm"] > 0.05
    ):
        raise ValueError(f"Detached reference track {name}")
    out["reference"] = _pack(ref)
    for key, dim in (("xyz", 3), ("p2", 2), ("p3", 2)):
        array = np.asarray(branch[key], float)
        if array.shape != (len(frames), n, dim) or not np.isfinite(array).all():
            raise ValueError(f"Unexpected shape of {key} for {name}")
        if key == "xyz":
            anchors = anchor + np.stack(
                [r["delta"][3 * root : 3 * root + 3] for r in frames]
            )
            tolerance = 0.05 / data["scaleMm"]
        else:
            anchors = np.stack([r[key][root] for r in frames])
            tolerance = 0.1
        if np.linalg.norm(array[:, 0] - anchors, axis=1).max() > tolerance:
            raise ValueError(f"Detached dynamic track {name} {key}")
        out[key] = _pack(array)
    return out


def shifted_images(folder):
    return {
        str(v): _images(
            folder, {k: Path("right") / f"s{v}_{k}.png" for k in range(1, n + 1)}
        )
        for v, n in ((2, 27), (3, 36))
    }


def shifted_support(out):
    report = json.loads((out / "window.json").read_bytes())

    def fraction(item):
        return (
            f"{item['supported']}/{item['eligible']}" if item["eligible"] else "不可评"
        )

    return {
        name: f"右移双路 {fraction(rec['both'])}，末段{fraction(rec['tail']['both'])}。"
        for name, rec in {"D1": report, **report["sides"]}.items()
    }


def build(out, data):
    """Write a local offline cine.html using the previous coupled page as the reference.

    data.branches contains id, label, confidence, detail, kind (distal or side),
    root (zero-based main index), length and display radius in mm, image (CPR),
    review (one-based DTW step), reference[N,3], xyz[281,N,3] and p2/p3[281,N,2].
    The first sample of each track is its actual model attachment.
    """
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    three = out.parent / "rca_route_01" / "three-local.js"
    if not three.is_file():
        raise FileNotFoundError("Missing local Three.js")
    parts, payload = _source(out)
    branches = [_arm(out, payload, b) for b in data["branches"]]
    ids = {b["id"] for b in branches}
    if len(ids) != len(branches) or data["default"] not in ids:
        raise ValueError("Ambiguous branch labels")
    payload.update(branches=branches, default=data["default"])
    if (out / "right").is_dir():
        payload["shifted"] = shifted_images(out)
        if (out / "window.json").is_file():
            payload["shiftedSupport"] = shifted_support(out)
    page = Path(__file__).with_name("rca_g_arms_scene.html").read_text(encoding="utf8")

    def js(x):
        return json.dumps(
            x, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", r"\u003c")

    for key, value in {
        "__PARTS__": js(parts),
        "__DATA__": js(payload),
        "__THREE__": html.escape(_href(out, three)),
        "__RENDERER__": _renderer(),
    }.items():
        if page.count(key) != 1:
            raise ValueError(f"Template changed at {key}")
        page = page.replace(key, value)
    target = out / "cine.html"
    temp = target.with_suffix(".pending")
    temp.write_text(page, encoding="utf8")
    temp.replace(target)
    return target
