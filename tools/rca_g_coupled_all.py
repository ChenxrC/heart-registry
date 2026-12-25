"""Write the 63-frame local XA review page with a shared-shape pair matrix."""

import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image


COUNTS = {"2": 27, "3": 36}


def _index(value, lo, hi):
    n = int(value)
    if value != n or not lo <= n <= hi:
        raise ValueError(f"Out-of-range frame or model index {value!r}")
    return n


def _unit(x):
    x = float(x)
    if not 0.0 <= x <= 1.0:
        raise ValueError("Expected normalized score")
    return x


def _xy(points):
    p = np.asarray(points, float)
    if p.ndim != 2 or len(p) < 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("Expected a finite projected line on the preview grid")
    return p.round(4).tolist()


def _image(folder, name):
    file = (folder / name).resolve()
    if not file.is_relative_to(folder):
        raise ValueError("XA previews must remain in the local experiment")
    with Image.open(file) as im:
        if im.format != "PNG" or im.size != (240, 240):
            raise ValueError("Expected a 240 by 240 local XA PNG")
        im.verify()
    return quote(file.relative_to(folder).as_posix())


def _row(folder, r, frame, other_count, n_models):
    ok = bool(r["ok"])
    out = dict(
        frame=_index(r["frame"], frame, frame),
        image=_image(folder, r["image"]),
        mask=_image(folder, r["mask"]),
        ok=ok,
        coverage=_unit(r["coverage"]),
        reason=str(r["reason"]),
        matched=_index(r["matched"], 1, other_count),
        obs=_xy(r["obs"]) if ok else [],
        model=_index(r["model"], 0, n_models - 1),
        signal=_unit(r["signal"]),
        before_signal=_unit(r["before_signal"]),
        bank_signal=[_unit(x) for x in r["bank_signal"]],
        bank_px=list(r["bank_px"]) if ok else [],
    )
    for key in ("fit", "before"):
        out[key] = float(r[key]) if ok and r[key] is not None else None
        if out[key] is not None and out[key] < 0:
            raise ValueError("A mean distance cannot be negative")
    if ok and len(out["bank_signal"]) != len(out["bank_px"]):
        raise ValueError("Missing per-shape distances")
    return out


def _payload(folder, d):
    shape = (COUNTS["2"], COUNTS["3"])
    dt = float(d["dt_ms"])
    score = np.asarray(d["score"], dtype=float)
    choice = np.asarray(d["choice"])
    models = [
        {"name": str(s["name"]), **{v: _xy(s[v]) for v in COUNTS}} for s in d["shapes"]
    ]
    if (
        not np.isfinite(dt)
        or dt <= 0
        or not models
        or score.shape != shape
        or choice.shape != shape
        or choice.dtype.kind not in "iu"
        or choice.min() < 0
        or choice.max() >= len(models)
        or not np.all(np.isfinite(score))
        or score.min() < 0
        or score.max() > 1
    ):
        raise ValueError("Check the 27 x 36 score matrix, shape choices and XA timing")
    views = {}
    for v, count in COUNTS.items():
        rows = d["views"][v]
        if len(rows) != count:
            raise ValueError(f"Expected all {count} frames of S{v}")
        views[v] = [
            _row(folder, row, i, COUNTS[str(5 - int(v))], len(models))
            for i, row in enumerate(rows, 1)
        ]

    def pairs(rows):
        return [(_index(i, 1, shape[0]), _index(j, 1, shape[1])) for i, j in rows]

    path, anchors = pairs(d["path"]), pairs(d["anchors"])
    if (
        not path
        or path[0] != (1, 1)
        or path[-1] != shape
        or np.any(np.diff(path, axis=0) < 0)
        or not set(anchors).issubset(path)
    ):
        raise ValueError("Check the one-based, anchored DTW path")
    joint = [_index(i, 0, len(models) - 1) for i in d.get("joint", ())]
    if joint and (len(joint) != len(path) or set(joint).intersection(choice.ravel())):
        raise ValueError(
            "Joint models must correspond to DTW steps and remain outside the score matrix"
        )
    steps = []
    if "per_step" in d:
        if not joint:
            raise ValueError("DTW scores require joint models")
        for step, pair in zip(d["per_step"], path, strict=True):
            if tuple(step["pair"]) != pair or len(step["values"]) != 2:
                raise ValueError("DTW score and frame pair disagree")
            values = []
            for k, t in enumerate(pair):
                val = step["values"][k]
                px = float(val["px"]) if views[str(k + 2)][t - 1]["ok"] else None
                if px is not None and px < 0:
                    raise ValueError("Invalid DTW distance")
                values.append(dict(px=px, signal=_unit(val["signal"])))
            steps.append(dict(pair=pair, values=values))
    agreement = d.get("anchor_agreement")
    return dict(
        dt_ms=dt,
        views=views,
        static={v: _xy(d["static"][v]) for v in COUNTS},
        shapes=models,
        score=score.tolist(),
        choice=choice.tolist(),
        path=path,
        anchors=anchors,
        joint=joint,
        per_step=steps,
        anchor_agreement=None
        if agreement is None
        else _index(agreement, 0, len(anchors)),
    )


def build(out, data):
    """Build all.html next to the precalculated previews and summary pages."""
    folder = Path(out).resolve()
    template = (
        Path(__file__).with_name("rca_g_coupled_all.html").read_text(encoding="utf8")
    )
    if template.count("__DATA__") != 1:
        raise ValueError("Expected one embedded review payload")
    payload = json.dumps(
        _payload(folder, data),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    target = folder / "all.html"
    pending = folder / "all.pending"
    pending.write_text(template.replace("__DATA__", payload), encoding="utf8")
    pending.replace(target)
    return target
