"""G reference-vessel timing and motion. All image errors are detector pixels.

The paired XA frame indices are fixed inputs to the estimation and scoring.
No held-out XA contour is passed into a calibration or motion fit.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
if __package__:
    from . import rca_e_projection as proj
    from . import rca_g_manual as manual
    from . import rca_g_local_fit as local
else:
    import rca_e_projection as proj
    import rca_g_manual as manual
    import rca_g_local_fit as local


def preview(xy):
    return (np.asarray(xy) - 61.5) * (240 / 388) - 0.5


def sample(line, n=193):
    line = np.asarray(line, float)
    if (
        line.ndim != 2
        or line.shape[1] != 2
        or len(line) < 2
        or not np.isfinite(line).all()
    ):
        raise ValueError("Invalid G trunk")
    arc = np.r_[0.0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
    if arc[-1] < 50:
        raise ValueError("Unusable G trunk")
    return np.stack(
        [np.interp(np.linspace(0, arc[-1], n), arc, a) for a in line.T], axis=1
    )


def score(projected, observed):
    model = proj.dense(projected, 0.65)
    keep = proj.visible(model)
    measured = proj.dense(observed, 0.65)
    if not np.any(keep):
        raise ValueError("No visible model")
    a = cKDTree(measured).query(model[keep])[0]
    b = cKDTree(model[keep]).query(measured)[0]
    return dict(
        mean=float((a.mean() + b.mean()) * 0.5),
        p95=float(np.percentile(np.r_[a, b], 95)),
        projected_to_xa=float(a.mean()),
        xa_to_projected=float(b.mean()),
        visible=float(keep.mean()),
    )


def calibrate(x, cams, train, forks):
    """Correct S3 using training annotations only. One rigid CTA pose for the whole run."""
    core = [manual._camera(c) for c in cams]
    constraints = [
        manual._residual(core, roots, np.zeros(2)) for roots in forks.values()
    ]
    if not constraints or not set(forks) <= set(train):
        raise ValueError("Only paired training forks can be used")
    shift, ratio = manual._fit(constraints)
    cameras = [cams[0], dict(cams[1], fixed_detector_xy=shift)]
    pooled = [[pair[v] for pair in train.values()] for v in range(2)]
    fn, info = proj.fit(x, pooled, cameras, [0, 1])
    if not info["converged"] or info["at_bound"]:
        raise ValueError(f"Unreliable shared CTA pose {info}")
    return fn, dict(
        shift_norm_px=float(np.linalg.norm(shift)),
        normal_ratio=float(ratio),
        train=[list(k) for k in train],
        converged=info["converged"],
    )


def root_loss(views, marks):
    """One free continuous arclength per paired XA bifurcation.

    Project onto a shared segment in the product image space. A root may
    change along the trunk between frames. Do not assume a CTA branch ID.
    """
    p = np.asarray(views).transpose(1, 0, 2).reshape(len(views[0]), -1)
    roots = marks.reshape(len(marks), -1)
    a = p[:-1]
    edge = np.diff(p, axis=0)
    diff = roots[:, None, :] - a
    u = (diff * edge).sum(axis=2) / np.maximum((edge**2).sum(axis=1), 1.0e-9)
    rem = diff - np.clip(u, 0, 1)[..., None] * edge
    j = (rem**2).sum(axis=-1).argmin(axis=1)
    ii = np.arange(len(j))
    w = np.clip(u[ii, j], 0, 1)[:, None]
    d = -rem[ii, j]
    # Robust 8 px scale per view. Limit ambiguous root contributions.
    scale2 = 64 * len(views)
    r = np.sqrt(1 + (d * d).sum(axis=1) / scale2)
    g = d / (scale2 * len(j) * r[:, None])
    grad = np.zeros_like(p)
    np.add.at(grad, j, (1 - w) * g)
    np.add.at(grad, j + 1, w * g)
    return (r - 1).mean(), grad.reshape(len(p), len(views), 2).transpose(1, 0, 2)


def solve(
    x, fn, training, marks, views=(0, 1), mode="local", temporal=0.18, dual_weight=2.5
):
    """Optimize only the supplied views. Joint spatial and temporal regularization."""
    if not set(marks) <= set(training):
        raise ValueError("No held-out marks")
    times = np.array([k[0] for k in training])
    if np.any(np.diff(times) <= 0) or any(
        len(p) != len(views) for p in training.values()
    ):
        raise ValueError("Supply only the selected view(s), in increasing frame order")
    # Frame-independent smooth image losses, priors and strain/bending terms.
    # The actual XA pairs are evenly sampled, omitted times may be irregular.
    terms = []
    for lines in training.values():
        per_view = []
        for v, line in zip(views, lines, strict=True):
            limits, move, cost = local._objective(
                x, lambda y, v=v: fn(y)[v], [line], mode
            )

            # Two cones constrain depth together. Strengthen both data terms
            # without weakening the single-view ray-depth prior in prediction.
            def view(y, v=v):
                return fn(y)[v]

            image = (
                local._image_loss(view(x), [line])
                if len(views) == 2 and dual_weight > 1
                else None
            )
            per_view.append((cost, view, image))
        terms.append(per_view)
    n = len(training)
    # Difference in velocity in mm per source interval over consecutive samples.
    vel = np.diff(np.eye(n), axis=0) / np.diff(times)[:, None]
    accel = np.diff(vel, axis=0)
    marks_by_frame = [marks.get(k) for k in training]

    def obj(z):
        z = z.reshape(n, -1)
        value = 0.0
        grad = np.zeros_like(z)
        coords = []
        for i, items in enumerate(terms):
            y, back = move(z[i])
            for cost, view, image in items:
                val, g = cost(z[i])
                if image:
                    xy, jac = local._projection(view, y)
                    extra, grad_im = image(xy)
                    val += (dual_weight - 1) * extra
                    g += (dual_weight - 1) * back(np.einsum("nij,ni->nj", jac, grad_im))
                value += val / len(items)
                grad[i] += g / len(items)
            coords.append(y - x)
            if marks_by_frame[i] is not None:
                pred, jac = zip(
                    *(local._projection(lambda p: fn(p)[v], y) for v in views),
                    strict=True,
                )
                loss, g = root_loss(pred, marks_by_frame[i])
                weight = 0.22 * dual_weight if len(views) == 2 else 0.22
                value += weight * loss
                grad[i] += weight * back(np.einsum("vnij,vni->nj", jac, g))
        if len(accel) and temporal:
            # Mean squared acceleration over the trunk, not control points.
            delta = np.asarray(coords).reshape(n, -1)
            acc = accel @ delta
            h = temporal / (len(x) * 3**2)
            value += 0.5 * h * np.sum(acc**2)
            for i, g in enumerate((h * accel.T @ acc).reshape(n, len(x), 3)):
                grad[i] += move(z[i])[1](g)
        return value, grad.ravel()

    cap = np.tile(limits, n)
    fitted = minimize(
        obj,
        np.zeros_like(cap),
        method="L-BFGS-B",
        jac=True,
        bounds=list(zip(-cap, cap, strict=True)),
        options=dict(maxiter=155, ftol=1.0e-8, gtol=1.0e-5),
    )
    if not fitted.success or not np.isfinite(fitted.fun):
        raise RuntimeError(f"Motion optimization {fitted.message}")
    curves = np.stack([move(z)[0] for z in fitted.x.reshape(n, -1)])
    qc = audit(x, curves)
    if qc["max_mm"] > 8:
        raise ValueError("3D displacement exceeds the preset 8 mm limit")
    return curves, dict(
        qc,
        at_bound=bool((np.abs(fitted.x) >= 0.985 * cap).any()),
        iterations=int(fitted.nit),
    )


def audit(x, curves):
    delta = np.linalg.norm(curves - x, axis=-1)
    speed = np.linalg.norm(np.diff(curves, axis=0), axis=-1)
    edges = np.linalg.norm(np.diff(curves, axis=1), axis=-1)
    ref = np.linalg.norm(np.diff(x, axis=0), axis=-1)
    return dict(
        max_mm=float(delta.max()),
        max_step_mm=float(speed.max()) if len(speed) else None,
        median_step_mm=float(np.median(speed)) if len(speed) else None,
        strain_p95_pct=float(np.percentile(abs(edges / ref - 1), 95) * 100),
        length_change_pct=float(100 * abs(edges.sum(axis=1) / ref.sum() - 1).max()),
    )


def interpolate(times, values, t):
    times = np.asarray(times, float)
    if len(times) < 2 or not (
        np.all(np.diff(times) > 0) and np.min(t) >= times[0] and np.max(t) <= times[-1]
    ):
        raise ValueError("Cannot extrapolate or bridge missing windows")
    return PchipInterpolator(times, np.stack(values), axis=0, extrapolate=False)(t)


def root_transfer(projected, marks, v):
    """Choose arclength from just one XA root, predict that sample on its mate."""
    q = projected[v]
    delta = np.diff(q, axis=0)
    vec = marks[:, v, None, :] - q[:-1]
    u = np.clip((vec * delta).sum(-1) / np.maximum((delta**2).sum(-1), 1.0e-9), 0, 1)
    j = np.argmin(((vec - u[..., None] * delta) ** 2).sum(-1), axis=1)
    target = projected[1 - v]
    pred = target[j] + u[np.arange(len(j)), j, None] * (target[j + 1] - target[j])
    return np.linalg.norm(pred - marks[:, 1 - v], axis=-1).tolist()
