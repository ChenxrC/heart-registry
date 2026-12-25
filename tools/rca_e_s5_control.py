"""Independent, single-frame S5 trunk cores in the 240-pixel probability grid.

The prior is topological: two separated, thick limbs approach the left crop
edge. Their visible ends need not be anatomical junctions. No other frame,
CTA, fitted pose or reference path enters this calculation. Keep paths in RAM.
"""

from itertools import combinations

import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import _len, _medial_graph, _smooth

THRESHOLDS = (0.30, 0.24, 0.38)
MIN_COMMON = 0.65
MAX_P95 = 4.0


def _sample(path):
    """Near-uniform longitudinal sampling, including both endpoints."""
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    u = np.linspace(0, length[-1], int(np.ceil(length[-1])) + 1)
    return np.column_stack([np.interp(u, length, col) for col in path.T])


def _prefix(path, radius, score, threshold):
    """Stop when the sustained reward for a thick rightward trunk peaks."""
    if len(path) < 30:
        return None
    xy = np.array(path)
    x, y = xy.T
    r = radius[y, x]
    q = score[y, x]
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    gain = np.diff(x) * (0.4 + 0.6 * np.minimum(r[1:] / 4, 1))
    penalty = (
        0.14 + 1.1 * np.clip((3 - r[1:]) / 1.6, 0, 1) + np.maximum(0.58 - q[1:], 0)
    )
    reward = np.cumsum(gain - ds * penalty)
    end = int(np.argmax(reward)) + 2
    span = x[end - 1] - x[0]
    length = ds[: end - 1].sum()
    if (
        length < 34
        or span < 0.55 * length
        or np.median(r[:end]) < 2.8
        or np.mean(r[:end] >= 2) < 0.85
        or np.mean(q[:end]) < 0.55
    ):
        return None
    line = _sample(_smooth(xy[:end]))
    support = nd.map_coordinates(score, line[:, ::-1].T, order=1)
    if np.mean(support >= threshold) < 0.95:
        return None
    return float(reward[end - 2]), line


def _limbs(score, threshold):
    binary = nd.binary_closing(np.pad(score >= threshold, 1), np.ones((3, 3)))[
        1:-1, 1:-1
    ]
    labels, _ = nd.label(binary, np.ones((3, 3)))
    binary &= np.bincount(labels.ravel())[labels] >= 96
    graph, radius = _medial_graph(binary, score)
    # The very edge can turn the two arms into a false connected loop.
    margin = round(0.025 * score.shape[1])
    graph.remove_nodes_from(
        [v for v in graph if v[0] < margin or radius[v[::-1]] < 1.4]
    )
    # A second band also admits an occluded end just inside the field.
    for cut in (margin, round(0.10 * score.shape[1])):
        graph.remove_nodes_from([v for v in graph if v[0] < cut])
        starts = sorted(v for v in graph if v[0] <= cut + 1 and radius[v[::-1]] >= 2)
        if not starts:
            continue
        _, paths = nx.multi_source_dijkstra(graph, starts, weight="weight")
        # Every branch tip in the geodesic forest supplies a possible
        # continuation. A distant narrow catheter earns no extra length.
        parents = {p[-2] for p in paths.values() if len(p) > 1}
        for node in sorted(set(paths) - parents):
            candidate = _prefix(paths[node], radius, score, threshold)
            if candidate is not None:
                yield candidate


def _separated(top, bottom, size):
    lo = max(top[0, 0], bottom[0, 0])
    hi = min(top[-1, 0], bottom[-1, 0])
    if hi - lo < 0.09 * size:
        return False
    # Compare heights over the shared horizontal extent, even for a curved
    # vessel. A pair of branches sharing a stem cannot form a usable pair.
    x = np.linspace(lo, hi, 20)
    upper, lower = (
        q[np.argmin(abs(q[:, 0, None] - x), axis=0), 1] for q in (top, bottom)
    )
    gap = lower - upper
    return (
        np.median(gap) > 0.12 * size
        and np.min(gap) > 0.035 * size
        and cKDTree(top).query(bottom)[0].min() > 5
    )


def _pair(score, threshold):
    candidates = sorted(_limbs(score, threshold), key=lambda c: -c[0])
    # Suppress shorter prefixes or duplicated routes from the second band.
    keep = []
    for gain, q in candidates:
        if any(np.mean(cKDTree(line).query(q)[0] < 4) > 0.8 for _, line in keep):
            continue
        keep.append((gain, q))
    pairs = []
    for (a, p), (b, q) in combinations(keep, 2):
        top, bottom = sorted((p, q), key=lambda x: x[0, 1])
        if _separated(top, bottom, len(score)):
            pairs.append((a + b, top, bottom))
    if not pairs:
        return None, "no_supported_pair"
    pairs.sort(key=lambda x: -x[0])
    gain, top, bottom = pairs[0]
    # Reject another similarly supported pair if it takes an incompatible
    # route. Do not resolve ambiguous anatomy by selecting an extreme row.
    for value, p, q in pairs[1:]:
        if value < 0.90 * gain:
            break
        if any(
            np.mean(cKDTree(a).query(b)[0] > 5) > 0.3
            for a, b in ((top, p), (bottom, q))
        ):
            return None, "ambiguous_pair"
    return (top, bottom), "ok"


def _overlap(lines):
    """Trim only the endpoints. Never drop internal disagreements."""
    left = max(x[0, 0] for x in lines)
    right = min(x[-1, 0] for x in lines)
    if right <= left:
        return None, None, 0.0
    clipped = []
    for x in lines:
        a = np.flatnonzero(x[:, 0] >= left)[0]
        b = np.flatnonzero(x[:, 0] <= right)[-1]
        if b - a < 2:
            return None, None, 0.0
        clipped.append(x[a : b + 1])
    shortest = min(map(_len, clipped))
    coverage = min(1.0, shortest / max(map(_len, lines)))
    # All pairs and both directions, not just the nominal-to-perturbed error.
    p95 = max(
        float(np.percentile(cKDTree(a).query(b)[0], 95))
        for a in clipped
        for b in clipped
        if a is not b
    )
    return (clipped[0] if shortest >= 30 else None), p95, coverage


def control(score):
    """Return [upper right-to-left, lower left-to-right] or an empty list.

    Coverage is the lesser of the two per-limb ratios, shortest common arc
    divided by longest untrimmed arc across the three thresholds. Stable
    describes threshold robustness only and does not confirm correspondence.
    """
    a = np.asarray(score, dtype=float)
    if a.shape != (240, 240) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Expected a finite 240x240 probability grid")
    result = dict(
        lines=[], stable=False, p95_px=None, coverage=0.0, reason="low_signal"
    )
    if a.max() < 0.55 or np.mean(a >= 0.30) > 0.4:
        return result
    variants = []
    for threshold in THRESHOLDS:
        pair, reason = _pair(a, threshold)
        if pair is None:
            result["reason"] = reason if not variants else "threshold_" + reason
            return result
        variants.append(pair)
    top, bottom = (_overlap(limb) for limb in zip(*variants))
    coverage = float(min(top[2], bottom[2]))
    result.update(coverage=coverage, reason="low_overlap")
    if top[1] is not None and bottom[1] is not None:
        result["p95_px"] = max(top[1], bottom[1])
    if top[0] is None or bottom[0] is None or coverage < MIN_COMMON:
        return result
    if result["p95_px"] > MAX_P95:
        result.update(reason="threshold_disagreement")
        return result
    result.update(
        lines=[top[0][::-1].copy(), bottom[0].copy()], stable=True, reason="ok"
    )
    return result
