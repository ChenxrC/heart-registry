"""Relative detector offsets for three fixed XA cameras, in native pixels.

A correction is added to the predicted detector position. The first view is
the gauge. This is a restricted image-plane model, not a 6-DOF solution.
The estimator has no access to cardiac landmarks or frame selections.
"""
from itertools import combinations
import numpy as np
from scipy.optimize import least_squares

if __package__:
    from .xa_phase_compare import _project_pair

POSE_EDGES = tuple(combinations(range(3), 2))


def _pose_rays(cam, points):
    axes = np.array([cam["u"], cam["v"]])/np.asarray(cam["f"])[:, None]
    return np.array(cam["n"]) + (points - 255.5) @ axes, axes


def _pose_dist(cams, edges, delta):
    """Signed Sampson errors. Normalize by the gradient in all four pixels."""
    out = []
    for i, j in POSE_EDGES:
        x = edges[i, j]
        a, da = _pose_rays(cams[i], x[:, 0] - delta[i])
        b, db = _pose_rays(cams[j], x[:, 1] - delta[j])
        base = np.subtract(cams[j]["source"], cams[i]["source"])
        ga, gb = np.cross(b, base) @ da.T, np.cross(base, a) @ db.T
        den = np.sqrt((ga**2 + gb**2).sum(axis=1))
        if np.any(den < 1e-10):
            raise ValueError("Coincident sources or singular ray geometry")
        out.append((np.cross(a, b) @ base)/den)
    return np.concatenate(out)


def _pose_split(edges):
    train, test = {}, {}
    for ij in POSE_EDGES:
        p = np.asarray(edges[ij], float)
        if p.ndim != 3 or p.shape[1:] != (2, 2) or not np.isfinite(p).all() or np.any((p < 0) | (p > 511)):
            raise ValueError("Expected finite paired native pixels")
        # Reserve entire checkerboard tiles on the lower index detector.
        mask = (p[:, 0]//64).sum(axis=1) % 2 == 0
        train[ij], test[ij] = p[mask], p[~mask]
    return train, test


def _pose_diverse(p, minimum):
    if len(p) < minimum:
        return False
    return all(np.ptp(view, axis=0).min() >= 100 and
               np.linalg.svd(view - view.mean(axis=0), compute_uv=False)[1]/np.sqrt(len(view)) >= 20
               for view in p.transpose(1, 0, 2))


def _pose_delta(z):
    return np.vstack([np.zeros(2), np.asarray(z).reshape(2, 2)])


def fit_pose(cams, edges):
    """Fail closed, returning (aggregate diagnostics, private correction or None)."""
    if len(cams) != 3 or set(edges) != set(POSE_EDGES):
        raise ValueError("Need three cameras and all three pair arrays")
    train, test = _pose_split(edges)
    rows = [dict(fit=len(train[k]), held=len(test[k])) for k in POSE_EDGES]
    result = dict(status="insufficient_matches", pairs=rows)
    if any(d["fit"] < 12 or d["held"] < 8 for d in rows):
        return result, None
    if not all(_pose_diverse(train[k], 12) and _pose_diverse(test[k], 8) for k in POSE_EDGES):
        return dict(result, status="poor_coverage"), None

    def loss(z):
        return _pose_dist(cams, train, _pose_delta(z))

    # Keep broad physical prior separate from the rank/uncertainty test.
    opt = least_squares(lambda z: np.r_[loss(z), z/48], np.zeros(4), bounds=(-120, 120),
                        loss="soft_l1", f_scale=1.5, max_nfev=120)
    if not opt.success or np.max(abs(opt.x)) > 119:
        return dict(result, status="unstable_fit"), None
    ok = abs(loss(opt.x)) <= 3
    chunks = np.split(ok, np.cumsum([r["fit"] for r in rows])[:-1])
    for r, mask in zip(rows, chunks):
        r["inliers"] = int(mask.sum())
    if any(m.mean() < .65 or not _pose_diverse(train[k][m], 10) for k, m in zip(POSE_EDGES, chunks)):
        return dict(result, status="weak_consensus"), None
    clean = least_squares(lambda z: loss(z)[ok], opt.x, bounds=(-120, 120), max_nfev=80)
    sv = np.linalg.svd(clean.jac, compute_uv=False)
    rank = int((sv > sv[0]*1e-6).sum())
    result.update(rank=rank, condition=float(sv[0]/sv[-1]) if rank == 4 else None)
    if not clean.success or rank < 4 or result["condition"] > 250 or np.max(abs(clean.x)) > 119:
        return dict(result, status="ill_conditioned"), None
    # Sensitivity to 1 px independent residual noise, not a patient confidence interval.
    result["worst_axis_px_per_px"] = float(1/sv[-1])
    if 1/sv[-1] > 15:
        return dict(result, status="noise_sensitive"), None
    candidate = _pose_delta(clean.x)
    before = abs(_pose_dist(cams, test, np.zeros((3, 2))))
    after = abs(_pose_dist(cams, test, candidate))
    cut = np.cumsum([r["held"] for r in rows])[:-1]
    for r, b, a in zip(rows, np.split(before, cut), np.split(after, cut)):
        r.update(before_px=float(np.median(b)), after_px=float(np.median(a)),
                 supported=int((a <= 3).sum()))
    if any(r["supported"] < .7*r["held"] or r["after_px"] > 2 or
           r["after_px"] > r["before_px"] + .25 for r in rows):
        return dict(result, status="held_inconsistent"), None
    if np.median(before)-np.median(after) < .5:
        return dict(result, status="no_clear_gain"), None
    return dict(result, status="background_pass"), candidate


def pose_check(cams, clicks, delta):
    """Only call after the background decision, on both original landmarks."""
    clicks = np.asarray(clicks, dtype=float)
    if clicks.shape != (3, 2, 2) or not np.isfinite(clicks).all():
        raise ValueError("Need two original bifurcations in each view")
    rows = []
    for coords in clicks.transpose(1, 0, 2):
        err, gap = _project_pair(cams, coords - delta)
        rows.append(dict(error_px=float(np.linalg.norm(err)), gap_model_mm=gap))
    return rows
