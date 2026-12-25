"""Reference-to-frame 2-D XA tracking, with independent reverse registration.

All distances here use 240-grid pixel centres. A low cycle error is a shape
consistency check only. No CTA, cross-view or patient coordinates are used.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree


def _ridge(score):
    """Prefer thick, high-confidence centrelines over small side branches."""
    mask = np.asarray(score >= 0.30, np.uint8)
    r = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    w = score * (0.30 + 0.70 * np.minimum(r / 5, 1))
    return cv2.GaussianBlur(w, (0, 0), 1.4)


def _sample(field, xy):
    return nd.map_coordinates(field, (xy[..., 1], xy[..., 0]), order=1, cval=0.0)


def _shift(lines, field, limit):
    # Translation search over the union of visible samples. Zero padding
    # charges unsupported exits. Never draw a line between two crop limbs.
    src = np.zeros_like(field)
    for line in lines:
        cv2.polylines(src, [np.rint(line).astype(np.int32)], False, 1.0, thickness=3)
    canvas = np.pad(cv2.GaussianBlur(field, (0, 0), 3.0), limit)
    match = cv2.matchTemplate(canvas, src, cv2.TM_CCORR)
    x = np.arange(-limit, limit + 1)
    penalty = (x**2 + x[:, None] ** 2) / limit**2
    y, x = np.unravel_index(
        np.argmax(match - 0.08 * match.max() * penalty), match.shape
    )
    return np.array([x - limit, y - limit], float)


def _refine(line, start, field):
    # Search along the transported normals at progressively shorter scales.
    # Smooth only displacement, never the underlying shape or a crop gap.
    p = line + start
    for width, scale in ((20, 10.0), (10, 6.0), (5, 3.0)):
        dp = np.gradient(nd.gaussian_filter1d(p, 3, axis=0, mode="nearest"), axis=0)
        normal = np.stack([-dp[:, 1], dp[:, 0]], axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        grid = np.arange(-width, width + 1)
        q = p[:, None, :] + normal[:, None, :] * grid[None, :, None]
        response = nd.gaussian_filter1d(
            _sample(field, q), scale, axis=0, mode="nearest"
        )
        peaks = np.argmax(response - 0.17 * (grid / width) ** 2, axis=1)
        strength = response[np.arange(len(p)), peaks, None]
        weights = np.minimum(strength / 0.30, 1.0)
        delta = normal * grid[peaks, None]
        disp = nd.gaussian_filter1d(delta * weights, scale, axis=0, mode="nearest")
        p += disp / np.maximum(
            nd.gaussian_filter1d(weights, scale, axis=0, mode="nearest"), 0.4
        )
    return p


def _register(lines, field):
    start = _shift(lines, field, 65)
    result = []
    for line in lines:
        delta = _shift([line + start], field, 18) if len(lines) > 1 else np.zeros(2)
        result.append(_refine(line, start + delta, field))
    return result


def _visible(p, score):
    """One contiguous observed stretch per original segment, no gap filling."""
    inside = np.all((p >= 2) & (p <= score.shape[0] - 3), axis=1)
    good = inside & (_sample(score, p) >= 0.3)
    # Bridge isolated low-confidence samples for deciding the extent only.
    # They are still counted as failures in the support statistic.
    connected = nd.binary_closing(good, structure=np.ones(10), border_value=1) & inside
    groups, _ = nd.label(connected)
    clips = []
    for (sl,) in nd.find_objects(groups):
        keep = np.flatnonzero(good[sl]) + sl.start
        if keep.size:
            clips.append((len(keep), slice(keep[0], keep[-1] + 1)))
    return max(clips, key=lambda x: x[0], default=(0, slice(0, 0)))


def _empty():
    return dict(lines=[], ok=False, support=0.0, cycle_px=None)


def _arc_len(x):
    return np.linalg.norm(np.diff(x, axis=0), axis=1).sum()


def _one(template, ref_ridge, score, *, register=None):
    register = _register if register is None else register
    if score.max() < 0.3 or score.std() < 1e-4:
        return _empty()
    predicted = register(template, _ridge(score))
    coverage = [_visible(p, score) for p in predicted]
    support = sum(n for n, _ in coverage) / sum(map(len, template))
    out = dict(lines=[], ok=False, support=float(support), cycle_px=None)
    if any(n < max(15, 0.35 * len(q)) for (n, _), q in zip(coverage, template)):
        return out
    lines = [p[sl] for p, (_, sl) in zip(predicted, coverage)]
    # Neither segment may turn into a substitute for the other.
    if len(lines) == 2 and (
        lines[0][-1, 1] >= lines[1][0, 1]
        or cKDTree(lines[0]).query(lines[1])[0].min() < 3
    ):
        return out
    back = register(lines, ref_ridge)
    errors = []
    plausible = True
    for a, b, p, (n, sl) in zip(template, back, lines, coverage):
        errors.append(np.linalg.norm(a[sl] - b, axis=1))
        stretch = _arc_len(p) / max(_arc_len(a[sl]), 1e-6)
        plausible &= (
            0.65 <= stretch <= 1.40 and n / len(p) >= 0.75 and n / len(a) >= 0.45
        )
    out["cycle_px"] = float(np.percentile(np.concatenate(errors), 80))
    out["ok"] = bool(
        plausible
        and support >= 0.60
        and out["cycle_px"] <= 6.0
        and all(np.median(e) <= 6.0 for e in errors)
    )
    out["lines"] = lines
    return out


def track(seq, frames):
    """Track S4 F17 and S5 F20 independently to every XA probability map.

    Returns the two full lists. Missing data give empty lines. Low-quality
    proposals may have lines with ok=False; exclude these from all fitting.
    The two identity frames have no independent return error (None).
    """
    if len(seq) != 2 or len(frames) != 2:
        raise ValueError("Expected E S4 and S5")
    views = []
    for k, (n, ref) in enumerate(((27, 16), (32, 19))):
        if (
            len(seq[k]) != n
            or frames[k].shape != (n, 240, 240)
            or frames[k].dtype != np.uint8
        ):
            raise ValueError("Expected ordered E crop stacks")
        scores = [np.asarray(q["score"], dtype=np.float32) for q in seq[k]]
        if any(
            a.shape != (240, 240)
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 1
            for a in scores
        ):
            raise ValueError("Invalid XA probability map")
        template = [np.asarray(a, float) for a in seq[k][ref]["lines"]]
        if len(template) != k + 1:
            views.append([_empty() for _ in scores])
            continue
        if any(
            a.ndim != 2 or a.shape[1] != 2 or len(a) < 15 or not np.isfinite(a).all()
            for a in template
        ):
            raise ValueError("Invalid XA reference trace")
        support = np.mean(
            np.concatenate([_sample(scores[ref], p) for p in template]) >= 0.3
        )
        if support < 0.95:
            views.append([_empty() for _ in scores])
            continue
        ridge = _ridge(scores[ref])
        rows = []
        for i, score in enumerate(scores):
            if i == ref:
                row = dict(
                    lines=[p.copy() for p in template],
                    ok=True,
                    support=float(support),
                    cycle_px=None,
                )
            else:
                row = _one(template, ridge, score)
            rows.append(row)
        views.append(rows)
    return views
