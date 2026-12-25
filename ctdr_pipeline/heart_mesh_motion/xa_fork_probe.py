"""Exploratory XA fork screen for a left-to-right distal trunk.

A scored 2-D hypothesis is computed in each view independently. Direction
and arc lengths are image conventions. They are neither anatomical labels
nor constraints on which location a held view must predict.
"""
import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .xa_curve_fit import _curve_camera, _curve_samples, _curve_triangulate, fit_curve
from .xa_vessel_paths import _medial_graph, _len


def graph_from_score(score, threshold):
    """Use the same component and hole filters as landmark-guided traces."""
    score = np.asarray(score, float)
    if (score.ndim != 2 or not np.isfinite(score).all() or
            np.any((score < 0) | (score > 1)) or not 0 < threshold < 1):
        raise ValueError("Expected finite probability map and valid threshold")
    cc, n = nd.label(score >= threshold, np.ones((3, 3)))
    sizes = np.bincount(cc.ravel())
    peaks = nd.maximum(score, labels=cc, index=np.arange(n + 1))
    mask = (cc > 0) & (sizes[cc] >= 32) & (peaks[cc] > .52)
    mask = nd.binary_closing(np.pad(mask, 1), structure=np.ones((3, 3)))[1:-1, 1:-1]
    holes, _ = nd.label(~mask)
    mask |= (~mask) & (np.bincount(holes.ravel())[holes] < 22)
    graph, radius = _medial_graph(mask, score)
    return graph, radius


def _track(nodes, length):
    xy = np.asarray(nodes, float)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return np.column_stack([np.interp(np.arange(length+1), distance, c) for c in xy.T])


def fork_candidates(score, threshold=.30, main=65, probe=24):
    """Find a long incoming track with two separate, shorter daughter arms.

    Outputs are deliberately retained only in memory. No camera angles or
    neighbouring views are used to pick the primary or alternate junction.
    """
    if not 15 <= probe <= main-4:
        raise ValueError("Expected a short probe and a longer main track")
    graph, radius = graph_from_score(score, threshold)
    found = []
    for root in sorted(k for k in graph if graph.degree(k) >= 3):
        routes = nx.single_source_dijkstra_path(graph, root, cutoff=main+2, weight="length")
        incoming, outgoing = [], []
        for nodes in routes.values():
            length = _len(nodes)
            if not (main <= length < main+1.5 or probe <= length < probe+1.5):
                continue
            arm = _track(nodes, main if length >= main else probe)
            d = arm-arm[0]
            x, y = np.asarray(nodes)[4:].T
            weight = float(np.mean(radius[y, x]*score[y, x]))
            if length >= main and d[-1, 0] < -.60*main and d[15, 0] < -8:
                incoming.append((weight*(-d[-1, 0]/main), arm))
            if length < main and d[-1, 0] > .48*probe and d[10, 0] > 0:
                outgoing.append((weight*d[-1, 0]/probe, arm))
        if not incoming:
            continue
        value, trunk = max(incoming, key=lambda p: p[0])
        choices = []
        for i, (a, left) in enumerate(outgoing):
            for b, right in outgoing[:i]:
                if (np.linalg.norm(left[8]-right[8]) < 4 or
                        np.linalg.norm(left[-1]-right[-1]) < 8 or
                        np.array_equal(left[1], right[1])):
                    continue
                choices.append((value*np.sqrt(a*b), left, right))
        if choices:
            quality, left, right = max(choices, key=lambda p: p[0])
            found.append(dict(salience=float(quality), trunk=trunk,
                              arms=sorted([left, right], key=lambda p: p[-1, 1])))
    return sorted(found, key=lambda p: (p["trunk"][0, 0], -p["salience"]))


def choose(candidates, rule):
    if not candidates:
        raise ValueError("No eligible bifurcation")
    if rule == "first":
        return candidates[0]
    if rule == "widest":
        return max(candidates, key=lambda p: p["salience"])
    raise ValueError("Unknown fork rule")


def _angle(a, b):
    """Difference of two projected, directed tangents."""
    v, w = a[-1]-a[0], b[-1]-b[0]
    scale = np.linalg.norm(v)*np.linalg.norm(w)
    if scale < 1.e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(v@w/scale, -1, 1))))


def _shape_diagnostics(prediction, audit):
    """Supplementary shape check after discarding the held root translation.

    Equal projected arc fractions are not corresponding anatomical landmarks.
    """
    a, b = [_curve_samples(line, 101) for line in (prediction, audit)]
    e = (a-a[0])-(b-b[0])
    return dict(root_px=float(np.linalg.norm(a[0]-b[0])),
                proximal_direction_deg=_angle(a[:31], b[:31]),
                root_relative_arc_mean_px=float(np.mean(np.linalg.norm(e, axis=1))))


def assess(cams, picks, native, *, branches=False):
    """Models only use cameras and observations 0 and 1. View 2 is held out.

    The first point of the trunk is the selected fork. Fit a short 3-D curve
    from that fixed root. The other end is a sampling cut, not a second fork.
    Reprojection errors include miscalibration, phase and picking uncertainty.
    """
    if len(picks) != 3 or len(cams) != 3:
        raise ValueError("Expected two training and one audit view")
    trunks = [native(pick["trunk"]) for pick in picks]
    pair = [_curve_camera(cam) for cam in cams[:2]]
    root = _curve_triangulate(pair, [p[:1] for p in trunks[:2]])[0][0]
    fitted = fit_curve(cams, trunks, count=21, root_xyz=root)
    stats = fitted["stats"]
    report = dict(converged=stats["converged"], bound_hit=stats["bound_hit"])
    for stage in ("before", "after"):
        projection = fitted["projected_"+stage][2]
        d = stats["views"][2][stage]
        report[stage] = dict(mean_px=d["mean_px"], p95_px=d["p95_px"],
                             **_shape_diagnostics(projection, trunks[2]))
    if branches:
        # The upper/lower order may flip with projection. Display both
        # assignments to reveal ambiguity, never select by held residual.
        arms = [[native(arm) for arm in point["arms"]] for point in picks]
        report["direction_probes"] = []
        for swap in (False, True):
            for k in range(2):
                trial = [arms[0][k], arms[1][1-k if swap else k], arms[2][k]]
                try:
                    leg = fit_curve(cams, trial, count=11, root_xyz=root)
                    p = leg["projected_after"][2]
                    report["direction_probes"].append(dict(
                        swap_training=swap, arm_index=k, converged=leg["stats"]["converged"],
                        bound_hit=leg["stats"]["bound_hit"],
                        degrees_to_upper=_angle(p, arms[2][0]), degrees_to_lower=_angle(p, arms[2][1])))
                except ValueError:
                    report["direction_probes"].append(dict(
                        swap_training=swap, arm_index=k, status="invalid_geometry"))
    return report, fitted


def nearest_audit(fitted, held_score, primary_fork, native):
    """Compare projected points to any skeleton vs. a preselected main track.

    Both metrics are one-way nearest sampled point distances. Hold the target
    fork and model fixed when varying the threshold of the whole-image graph.
    This provides a negative control only, not a further model update.
    """
    def distances(query, reference):
        d = cKDTree(reference).query(query)[0]
        return dict(mean_px=float(d.mean()), p95_px=float(np.percentile(d, 95)),
                    fraction_within_5_px=float(np.mean(d <= 5)),
                    root_to_set_px=float(d[0]))

    probes = []
    for threshold in (.24, .30, .38):
        graph, _ = graph_from_score(held_score, threshold)
        if graph:
            probes.append((threshold, native(list(graph))))
    result = dict(samples=257, direction="projection_to_held_samples")
    for stage in ("before", "after"):
        points = _curve_samples(fitted["projected_"+stage][2], result["samples"])
        result[stage] = dict(
            selected_track=distances(points, native(primary_fork["trunk"])),
            any_skeleton=[dict(threshold=t, **distances(points, q)) for t, q in probes])
    return result
