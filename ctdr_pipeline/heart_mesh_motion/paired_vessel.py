"""Ordered, asynchronous dual-projection vessel reconstruction for a static demo.

The fitted detector displacement and the CT depth prior are conditional. The
routine cannot establish anatomical correspondences or absolute 3D accuracy.
"""

from dataclasses import replace

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from skimage.graph import route_through_array

from .geometry import project_lps


def arclength(x):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]


def trace_trunk(center, mask, seeds):
    """Trace only foreground skeleton edges. Each landmark is a suggested XY point."""
    if center.shape != mask.shape or center.ndim != 2:
        raise ValueError("Mismatched vessel images")
    valid = (center > 0) & (mask > 0)
    pixels = np.argwhere(valid)[:, ::-1]
    if not len(pixels) or len(seeds) < 3:
        raise ValueError("Insufficient observations")
    dist, chosen = cKDTree(pixels).query(seeds)
    if dist.max() > 6 or len(np.unique(chosen)) != len(chosen):
        raise ValueError("Missing or ambiguous landmark")
    anchors = pixels[chosen]
    width = distance_transform_edt(mask > 0)
    cost = np.where(valid, 1 + 10 / np.maximum(width, 1) ** 2, np.inf)
    path = [anchors[0].tolist()]
    idx = [0]
    for a, b in zip(anchors, anchors[1:]):
        segment, value = route_through_array(cost, tuple(a[::-1]), tuple(b[::-1]), fully_connected=True)
        if not np.isfinite(value):
            raise ValueError("Disconnected centerline")
        path.extend([list(p[::-1]) for p in segment[1:]])
        idx.append(len(path) - 1)
    path = np.array(path, int)
    if len(np.unique(path, axis=0)) != len(path) or not valid[path[:, 1], path[:, 0]].all():
        raise ValueError("Branch reversal or unsupported connection")
    arc = arclength(path)
    smooth = gaussian_filter1d(path.astype(float), 2.0, axis=0, mode="nearest")
    smooth[[0, -1]] = path[[0, -1]]
    return dict(
        xy=path,
        radii=width[path[:, 1], path[:, 0]],
        anchor_indices=idx,
        smoothed=smooth,
        s=arc,
        landmark_s=arc[idx] / arc[-1],
    )


def paired_samples(traces, n=121):
    """Order-preserving initial match, with no point IDs transferred between views."""
    knots = np.mean([t["landmark_s"] for t in traces], axis=0)
    out = []
    for t in traces:
        s = PchipInterpolator(knots, t["landmark_s"])(np.linspace(0, 1, n)) * t["s"][-1]
        out.append(np.column_stack([np.interp(s, t["s"], row) for row in t["smoothed"].T]))
    return out


def focal(cam):
    sid = (cam.detector_center_lps_mm - cam.source_lps_mm) @ cam.n_lps
    return sid / cam.spacing_row_col_mm[::-1]


def rays(cam, xy):
    return cam.n_lps + ((xy - cam.principal_xy_px) / focal(cam)) @ np.stack((cam.u_lps, cam.v_lps))


def midpoint(cam1, cam2, xy1, xy2):
    a, b = rays(cam1, xy1), rays(cam2, xy2)
    angles = np.linalg.norm(np.cross(a, b), axis=1) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )
    if np.min(angles) < 0.15:
        raise ValueError("Insufficient angular separation")
    system = np.stack((a, -b), axis=2)
    depth = np.linalg.pinv(system) @ (cam2.source_lps_mm - cam1.source_lps_mm)
    if np.any(depth <= 0):
        raise ValueError("Ray intersection behind source")
    p = cam1.source_lps_mm + depth[:, 0:1] * a
    q = cam2.source_lps_mm + depth[:, 1:] * b
    return (p + q) / 2, np.linalg.norm(p - q, axis=1)


def initialize(cam1, cam2, xy1, xy2, depth):
    # Position S1 relative to the frozen S2 frame. Depth is a trial central
    # plane on S2, not the depth of every point on the resulting curve.
    points = cam2.source_lps_mm + depth * rays(cam2, xy2)
    origin = cam1.source_lps_mm
    shift = np.mean(
        points - origin - ((points - origin) @ cam1.n_lps)[:, None] * rays(cam1, xy1), axis=0
    )
    adjusted = replace(
        cam1,
        source_lps_mm=origin + shift,
        detector_center_lps_mm=cam1.detector_center_lps_mm + shift,
        provenance={**cam1.provenance, "estimated_s1_shift_mm": shift.tolist()},
        geometry_accepted=False,
    )
    pts, gap = midpoint(adjusted, cam2, xy1, xy2)
    return adjusted, pts, gap


def refine(points, cameras, traces, pairs):
    """Fit a smooth polyline jointly to observed paths and soft order anchors."""
    trees = [cKDTree(t["smoothed"]) for t in traces]
    order = np.full((len(points), 1), 0.065)
    order[[0, -1]] = 1.0

    def objective(flat):
        p = flat.reshape(-1, 3)
        gradient = np.zeros_like(p)
        loss = 0.0
        for cam, tree, paired in zip(cameras, trees, pairs):
            uv, z = project_lps(p, cam)
            nearest = tree.data[tree.query(uv)[1]]
            residual = uv - nearest
            offset = uv - paired
            loss += np.sum(residual**2 + order * offset**2)
            d = 2 * (residual + order * offset)
            gradient += (
                (d * focal(cam)) @ np.stack([cam.u_lps, cam.v_lps])
                - np.sum(d * (uv - cam.principal_xy_px), axis=1)[:, None] * cam.n_lps
            ) / z[:, None]
        second = np.diff(p, n=2, axis=0)
        first = np.diff(p, axis=0)
        loss += 240.0 * np.sum(second**2) + 2.0 * np.sum(first**2)
        gradient[:-2] += 480 * second
        gradient[1:-1] -= 960 * second
        gradient[2:] += 480 * second
        gradient[:-1] -= 4 * first
        gradient[1:] += 4 * first
        return loss, gradient.ravel()

    x = gaussian_filter1d(points, 1.4, axis=0, mode="nearest").ravel()
    start = objective(x)[0]
    result = minimize(
        objective, x, jac=True, method="L-BFGS-B", options=dict(maxiter=380, ftol=1e-10, maxcor=12)
    )
    if not np.isfinite(result.fun) or result.fun > start:
        raise ValueError("Invalid joint fit")
    return result.x.reshape(-1, 3), dict(
        initial=float(start),
        final=float(result.fun),
        iterations=int(result.nit),
        converged=bool(result.success),
    )


def sample_path(p, n=501):
    s = arclength(p)
    if not np.all(np.diff(s) > 1e-6):
        raise ValueError("Invalid polyline")
    return np.column_stack([np.interp(np.linspace(0, s[-1], n), s, x) for x in p.T])


def metrics_and_radii(p, cams, traces):
    rows = []
    radii = []
    for camera, t in zip(cams, traces):
        uv, depth = project_lps(p, camera)
        dist, match = cKDTree(t["xy"]).query(uv)
        reverse = cKDTree(uv).query(t["xy"])[0]
        radii.append(t["radii"][match] * depth / np.mean(focal(camera)))
        rows.append(
            dict(
                mean_px=float(np.mean(dist)),
                p95_px=float(np.percentile(dist, 95)),
                max_px=float(np.max(dist)),
                reverse_mean_px=float(reverse.mean()),
                reverse_p95_px=float(np.percentile(reverse, 95)),
                within5px=float(np.mean(dist <= 5)),
                max_reverse_progress_px=float(
                    np.max(np.maximum.accumulate(t["s"][match]) - t["s"][match])
                ),
            )
        )
    return rows, np.clip(gaussian_filter1d(np.mean(radii, axis=0), 9), 0.65, 2.3)


def reconstruct(cams, traces, surface):
    pairs = paired_samples(traces)
    tree = cKDTree(surface)
    scores = []
    for depth in range(750, 901, 2):
        _, points, _ = initialize(*cams, *pairs, depth)
        distance = tree.query(points)[0]
        scores.append((float(np.mean(np.minimum(distance, 25.0) ** 2)), depth))
    best = min(scores)[1]
    trials = []
    for depth in [best, best - 20, best + 20]:
        first, start, gap = initialize(*cams, *pairs, depth)
        fitted, stats = refine(start, [first, cams[1]], traces, pairs)
        dense = sample_path(fitted)
        # Suppress piecewise-linear kinks before sweeping the tube. Preserve ends.
        extended = np.vstack([2 * dense[0] - dense[20:0:-1], dense, 2 * dense[-1] - dense[-2:-22:-1]])
        p = sample_path(gaussian_filter1d(extended, 2.0, axis=0)[20:-20])
        metrics, radius = metrics_and_radii(p, [first, cams[1]], traces)
        trials.append(
            dict(
                points=p,
                radius=radius,
                cam1=first,
                depth=depth,
                metrics=metrics,
                solver=stats,
                initial_ray_gap_mean_mm=float(gap.mean()),
                ct_vertex_distance_median_mm=float(np.median(tree.query(p)[0])),
            )
        )
    return trials
