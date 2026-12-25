"""Projection-independent G spot checks on pre-existing deidentified XA previews.

The sparse section guides are supplied from the private artifacts directory.
Select the sampling windows on the grayscale frames alone and freeze them
before evaluating either projection.
No masks, previous projected curves, tracked points or other frames are read.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates

# 512 square detector -> 388 square central crop starting at pixel 62 -> 240 square.
# Coordinates denote pixel centres (the first pixel centre has coordinate 0).
SCALE = 388 / 240
SECTIONS = ("left", "bend", "oblique")
GUIDE_KEYS = ((2, 4), (2, 7), (3, 6), (3, 10))


def _guides(root):
    """Load ordered left, bend and oblique XY samples in preview pixels."""
    path = Path(root) / "rca_g_pulse_guides.local.json"
    raw = json.loads(path.read_bytes())
    if not isinstance(raw, dict) or set(raw) != {f"S{v}/{t}" for v, t in GUIDE_KEYS}:
        raise ValueError("Expected one entry for each selected exposure")
    result = {}
    for v, t in GUIDE_KEYS:
        groups = raw[f"S{v}/{t}"]
        if not isinstance(groups, list) or len(groups) != len(SECTIONS):
            raise ValueError("Expected three ordered sections")
        for group in groups:
            xy = np.asarray(group)
            if (
                xy.ndim != 2
                or xy.shape[1] != 2
                or not len(xy)
                or xy.dtype.kind not in "iuf"
                or not np.isfinite(xy).all()
                or xy.min() < 0
                or xy.max() >= 240
            ):
                raise ValueError("Expected finite XY samples inside the preview")
        result[v, t] = groups
    return result


def _section(im, center, tangent):
    """Measure a dark cross-section without using a model or projected curve."""
    t = np.asarray(tangent, float) / np.linalg.norm(tangent)
    n = np.array([-t[1], t[0]])
    offset = np.arange(-10.0, 10.001, 0.25)
    # Tangential median over a small strip suppresses isolated bright/dark pixels.
    xy = (
        np.asarray(center)
        + offset[:, None, None] * n
        + np.arange(-3.0, 4.0)[:, None] * t
    )
    values = map_coordinates(
        im.astype(float),
        np.moveaxis(xy[..., ::-1], -1, 0),
        order=1,
        mode="constant",
        cval=np.nan,
    )
    valid = np.isfinite(values).all(1)
    offset = offset[valid]
    if not len(offset) or offset[0] > -4 or offset[-1] < 4:
        return dict(reason="cropped")
    profile = gaussian_filter1d(
        np.median(values[valid], axis=1), sigma=2, mode="nearest"
    )
    low = np.argmin(np.where(abs(offset) <= 2.5, profile, np.inf))
    left = offset - offset[low] < -3
    right = offset - offset[low] > 3
    if min(left.sum(), right.sum()) < 5:
        return dict(reason="cropped")
    shoulder = np.percentile(profile[left], 75), np.percentile(profile[right], 75)
    signal = np.min(shoulder) - profile[low]
    result = dict(contrast_dn=round(float(signal), 2))
    if signal < 17:
        return dict(reason="weak", **result)

    def edge(step, flank):
        threshold = 0.5 * (profile[low] + flank)
        j = low
        while 0 <= j < len(profile) and profile[j] < threshold:
            j += step
        if not (0 <= j < len(profile)):
            return None
        return float(
            np.interp(
                threshold,
                [profile[j - step], profile[j]],
                [offset[j - step], offset[j]],
            )
        )

    a, b = edge(-1, shoulder[0]), edge(1, shoulder[1])
    if a is None or b is None:
        return dict(reason="unresolved", **result)
    result["width_preview_px"] = round(b - a, 2)
    if not 2 <= b - a <= 12:
        return dict(reason="width", **result)
    shift = (a + b) / 2
    if abs(shift) > 3:
        return dict(reason="ambiguous", **result)
    return dict(
        reason="visible", xy_preview=(np.asarray(center) + shift * n).tolist(), **result
    )


def _observations(root):
    for (v, t), groups in _guides(root).items():
        path = Path(root) / "rca_g_coupled_01" / "images" / f"s{v}_{t}.png"
        with Image.open(path) as src:
            if src.size != (240, 240) or src.mode != "L":
                raise ValueError("Expected a central 240x240 grayscale XA preview")
            image = np.asarray(src, float)
        pts = np.vstack(groups)
        tangents = np.gradient(pts, axis=0)
        labels = [k for k, g in zip(SECTIONS, groups, strict=True) for _ in g]
        for i, (p, d, label) in enumerate(zip(pts, tangents, labels, strict=True)):
            yield dict(
                view=v, frame=t, segment=label, index=i + 1, **_section(image, p, d)
            )


def _distance(point, line):
    """Closest point on the continuous polygonal line, including its endpoints."""
    a = line[:-1]
    d = np.diff(line, axis=0)
    ll = np.sum(d * d, axis=1)
    fraction = np.divide(
        np.sum((point - a) * d, axis=1), ll, out=np.zeros_like(ll), where=ll > 0
    )
    projection = a + np.clip(fraction, 0, 1)[:, None] * d
    return float(np.linalg.norm(projection - point, axis=1).min())


def _summary(rows):
    scored = [r for r in rows if r["visible"]]
    result = dict(
        total=len(rows),
        visible=len(scored),
        improved=sum(r["delta_px"] < 0 for r in scored),
    )
    for key in ("before", "after"):
        dist = [r[key + "_px"] for r in scored]
        result[key + "_px"] = round(float(np.mean(dist)), 4) if scored else None
        result[key + "_p95_px"] = (
            round(float(np.percentile(dist, 95)), 4) if scored else None
        )
    result["delta_px"] = (
        round(float(np.mean([r["delta_px"] for r in scored])), 4) if scored else None
    )
    return result


def audit(root, before, after):
    """Compare two sets of native 512² projections using exactly the same sections.

    Coordinates are keyed by (view, one-based XA exposure), independent of any
    temporal pairing table. Metrics are unsigned ridge-to-polyline distances.
    Negative deltas denote lower distances after the change.
    """
    sections = list(_observations(root))
    frames = {}
    for key in GUIDE_KEYS:
        for lines in (before, after):
            if (
                key not in lines
                or np.shape(lines[key]) != (193, 2)
                or not np.isfinite(lines[key]).all()
            ):
                raise ValueError(f"Expected 193 finite XY points at {key}")
        rows = [r for r in sections if (r["view"], r["frame"]) == key]
        frames[f"S{key[0]}/{key[1]}"] = rows
        for i, r in enumerate(rows):
            # An isolated distal dip after two consecutive weak windows can
            # belong to an unrelated background structure.
            if (
                r["segment"] == "oblique"
                and r["reason"] == "visible"
                and all(
                    z["segment"] == "oblique" and z["reason"] != "visible"
                    for z in rows[i - 2 : i]
                )
            ):
                r.update(reason="discontinuous")
                del r["xy_preview"]
            r["visible"] = r["reason"] == "visible"
            r["strong"] = (
                r["visible"] and r["contrast_dn"] >= 35 and r["width_preview_px"] >= 3
            )
            if not r["visible"]:
                r.update(before_px=None, after_px=None, delta_px=None)
                continue
            point = (np.asarray(r["xy_preview"]) + 0.5) * SCALE + 61.5
            old, new = (
                _distance(point, np.asarray(lines[key], float))
                for lines in (before, after)
            )
            r.update(
                before_px=round(old, 5),
                after_px=round(new, 5),
                delta_px=round(new - old, 5),
                xy_preview=np.round(r["xy_preview"], 3).tolist(),
            )

    def segmented(rows):
        return {k: _summary([r for r in rows if r["segment"] == k]) for k in SECTIONS}

    return dict(
        summary=_summary(sections),
        strong_summary=_summary([r for r in sections if r["strong"]]),
        frames={k: _summary(rows) for k, rows in frames.items()},
        segments=segmented(sections),
        by_frame_segment={k: segmented(rows) for k, rows in frames.items()},
        sections=sections,
        method="Fixed guides on four unshifted grayscale previews. Tangential median, bilateral half-depth midpoint and ridge-to-projected-trunk distance in native 512 pixels. Delta = after minus before.",
        thresholds=dict(
            contrast_dn=17,
            width_preview_px=[2, 12],
            max_offset_preview_px=3,
            strong_contrast_dn=35,
            strong_width_min_preview_px=3,
        ),
        limitations=[
            "The guides are visual estimates, not clinician annotations or anatomical ground truth. The same frames may have contributed to fitting.",
            "The 240-pixel previews cover a 388-pixel crop. Conversion to native units does not restore lost resolution. Low contrast and clipped sections are excluded.",
            "A nearby edge, wire or overlapping branch can mimic a dark ridge. Nearest-point distance does not verify branch identity or along-vessel alignment.",
            "Only these four selected exposures and visible cross-sections are evaluated. Results cannot establish 3D or full-cycle accuracy.",
        ],
    )
