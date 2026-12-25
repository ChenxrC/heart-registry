"""Differentiable two-view XA centerline fitting with a third-view audit.

Input polylines must describe the same anatomical interval in P1 to P2 order.
Only the scalar summaries in stats are intended for serialization. Geometry
uses the supplied camera model, which can have substantial calibration error.
"""

import numpy as np
from scipy.optimize import minimize


def _curve_samples(line, count):
    p = np.asarray(line, dtype=float)
    if p.ndim != 2 or p.shape[1:] != (2,) or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Expected a finite ordered N by 2 polyline")
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    p = p[np.r_[True, steps > 0.]]
    arc = np.r_[0., np.cumsum(steps[steps > 0.])]
    if not np.isfinite(arc[-1]) or arc[-1] < 1.e-6:
        raise ValueError("Degenerate curve")
    s = np.linspace(0., arc[-1], count)
    return np.column_stack([np.interp(s, arc, col) for col in p.T])


def _curve_camera(cam):
    axes = np.asarray([cam["u"], cam["v"], cam["n"]], dtype=float)
    f = np.asarray(cam["f"], dtype=float)
    source = np.asarray(cam["source"], dtype=float)
    sid = float(cam["sid"])
    if (axes.shape != (3, 3) or f.shape != (2,) or source.shape != (3,) or
            not np.isfinite(np.r_[axes.ravel(), f, source, sid]).all() or
            not np.allclose(axes @ axes.T, np.eye(3), atol=1.e-5) or
            (f <= 0).any() or sid <= 0):
        raise ValueError("Invalid native XA camera")
    return source, axes[2], axes[:2]*f[:, None], axes[:2]/f[:, None], sid


def _curve_project(cam, xyz):
    source, n, sensor, _, sid = cam
    w = xyz-source
    depth = (w @ n)[:, None]
    if np.any(depth <= 0.) or np.any(depth >= sid):
        raise ValueError("Curve outside the projection depth interval")
    return 255.5 + (w @ sensor.T)/depth, depth


def _curve_triangulate(cameras, samples):
    first, second = cameras
    baseline = second[0]-first[0]
    rays = [c[1]+(p-255.5) @ c[3] for c, p in zip(cameras, samples)]
    if np.linalg.norm(baseline) < 1.e-6 or np.min(
            np.linalg.norm(np.cross(*rays), axis=1)) < 1.e-3:
        raise ValueError("Coincident or nearly parallel views")
    distances = np.array([np.linalg.lstsq(np.column_stack((a, -b)), baseline, rcond=None)[0]
                          for a, b in zip(*rays)])
    if (distances <= 0.).any() or np.any(distances >= [first[-1], second[-1]]):
        raise ValueError("Ray intersections outside the projection depth interval")
    a = first[0]+distances[:, :1]*rays[0]
    b = second[0]+distances[:, 1:]*rays[1]
    return (a+b)/2, np.linalg.norm(a-b, axis=1)


def _curve_offsets(points, poly):
    """Per query and segment, compute the residual to the closest point."""
    ab = np.diff(poly, axis=0)
    delta = points[:, None]-poly[:-1]
    denom = np.maximum(np.einsum("ij,ij->i", ab, ab), 1.e-20)
    t = np.clip(np.einsum("ijk,jk->ij", delta, ab)/denom, 0., 1.)
    d = delta-t[:, :, None]*ab
    return d, t, np.einsum("ijk,ijk->ij", d, d)


def _curve_directed(points, poly, variable_poly=False):
    """Soft minimum of pseudo-Huber segment costs, with analytic derivatives.

    The active segment's closest-point fraction is stationary or clamped,
    so its derivative drops out of the squared-distance gradient.
    """
    d, t, d2 = _curve_offsets(points, poly)
    scale, temperature = 4., .35
    factor = np.sqrt(1.+d2/scale**2)
    rho = scale**2*(factor-1.)
    best = np.min(rho, axis=1, keepdims=True)
    weights = np.exp((best-rho)/temperature)
    sums = weights.sum(axis=1, keepdims=True)
    loss = (best-temperature*np.log(sums/weights.shape[1])).sum()
    influence = weights/sums/factor
    if not variable_poly:
        return loss, np.einsum("ij,ijk->ik", influence, d)
    grad = np.zeros_like(poly)
    grad[:-1] -= np.einsum("ij,ijk->jk", influence*(1.-t), d)
    grad[1:] -= np.einsum("ij,ijk->jk", influence*t, d)
    return loss, grad


def _curve_objective(xyz, initial, cameras, targets, arc_samples):
    """Symmetric projection loss with ordered endpoints and 3D regularity."""
    grad = np.zeros_like(xyz)
    value = 0.
    for cam, target, arc in zip(cameras, targets, arc_samples):
        p, depth = _curve_project(cam, xyz)
        forward, g = _curve_directed(p, target)
        backward, h = _curve_directed(target, p, variable_poly=True)
        ratio = len(p)/len(target)
        value += forward + ratio*backward
        # Weak along-curve prior limits sliding across nearby overlapping limbs.
        weight = np.full((len(p), 1), .035)
        weight[[0, -1]] = 2.
        value += .5*np.sum(weight*(p-arc)**2)
        g += ratio*h + weight*(p-arc)
        # Exact vector-Jacobian product for the pinhole projection.
        grad += (g @ cam[2] - np.sum(g*(p-255.5), axis=1, keepdims=True)*cam[1])/depth
    # Penalties operate on the supplied model's mm scale.
    d = xyz-initial
    bending = np.diff(xyz, n=2, axis=0)
    value += .5*(.2*np.sum(d*d) + 14.*np.sum(bending*bending))
    grad += .2*d
    grad[:-2] += 14.*bending
    grad[1:-1] -= 28.*bending
    grad[2:] += 14.*bending
    return float(value), grad


def _curve_metrics(p, observed):
    """Hard, symmetric point-to-polyline distances in native pixels."""
    obs = np.asarray(observed, dtype=float)
    distances = []
    for line, ref in ((p, obs), (obs, p)):
        samples = _curve_samples(line, 257)
        d2 = _curve_offsets(samples, ref)[2]
        distances.append(np.sqrt(d2.min(axis=1)))
    both = np.concatenate(distances)
    return dict(mean_px=float(both.mean()), p95_px=float(np.percentile(both, 95)),
                p1_px=float(np.linalg.norm(p[0]-obs[0])),
                p2_px=float(np.linalg.norm(p[-1]-obs[-1])))


def _curve_fit_pair(cameras, pair, count, pin_ends, root_xyz=None):
    arc = [_curve_samples(line, count) for line in pair]
    targets = [_curve_samples(line, 2*count-1) for line in pair]
    initial, gap = _curve_triangulate(cameras, arc)
    free = slice(1, -1) if pin_ends else slice(None)
    if root_xyz is not None:
        root = np.asarray(root_xyz,float)
        if root.shape != (3,) or not np.isfinite(root).all():
            raise ValueError("Invalid parent location")
        initial[0] = root
        free = slice(1, -1 if pin_ends else None)
    # Keep every optimizer trial strictly between source and detector.
    margins = []
    for cam in cameras:
        depth = _curve_project(cam, initial)[1]
        margins.append(np.minimum(depth, cam[-1]-depth))
    bound = np.minimum(10., np.minimum(*margins)/(2*np.sqrt(3.)))
    radius = np.broadcast_to(bound, initial.shape)[free].ravel()

    def objective(z):
        candidate = initial.copy()
        candidate[free] += z.reshape(-1, 3)
        loss, grad = _curve_objective(candidate, initial, cameras, targets, arc)
        return loss, grad[free].ravel()

    start = np.zeros_like(radius)
    first_loss = objective(start)[0]
    opt = minimize(objective, start, method="L-BFGS-B", jac=True,
                   bounds=np.column_stack([-radius, radius]),
                   options=dict(maxiter=200, ftol=1.e-10, gtol=1.e-5))
    after = initial.copy()
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all() or opt.fun > first_loss+1.e-6:
        raise ValueError("Invalid centerline refinement")
    after[free] += opt.x.reshape(-1, 3)
    stats = dict(converged=bool(opt.success), iterations=int(opt.nit),
                 pin_ends=bool(pin_ends), bound_hit=bool(np.any(abs(opt.x) >= radius-1.e-6)),
                 objective_before=first_loss, objective_after=float(opt.fun),
                 initial_median_ray_gap_model_mm=float(np.median(gap)),
                 max_move_model_mm=float(np.max(np.linalg.norm(after-initial, axis=1))))
    return initial, after, stats


def fit_curve(cams, lines, count=35, *, pin_ends=False, root_xyz=None):
    """Fit using views 0 and 1. View 2 participates only in the final audit.

    Use pin_ends=True to preserve triangulated junctions shared by separate
    legs. A root_xyz from the training views can instead pin just the start.
    No matching of anatomical branches or adjustment of cameras is done.
    Coordinates are native 512-detector xy with center (255.5, 255.5).
    """
    if (len(cams) != 3 or len(lines) != 3 or not isinstance(count, (int, np.integer))
            or not 3 <= count <= 256):
        raise ValueError("Expected three XA views and 3 to 256 curve samples")
    pair = [_curve_camera(cam) for cam in cams[:2]]
    initial, after, stats = _curve_fit_pair(pair, lines[:2], count, pin_ends, root_xyz)
    cameras = pair+[_curve_camera(cams[2])]
    before_xy, after_xy = [np.stack([_curve_project(c, xyz)[0] for c in cameras])
                           for xyz in (initial, after)]
    stats["views"] = [dict(before=_curve_metrics(a, line), after=_curve_metrics(b, line))
                      for a, b, line in zip(before_xy, after_xy, lines)]
    return dict(before=initial, after=after, projected_before=before_xy,
                projected_after=after_xy, stats=stats)
