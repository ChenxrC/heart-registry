"""G4D. Continuous shape, two asynchronous clocks and a shared pose correction."""

import numpy as np
from scipy.interpolate import CubicSpline, BSpline
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.spatial.transform import Rotation

if __package__:
    from . import rca_g_cine_fit as fit, rca_g_4d_drr as drr
else:
    import rca_g_cine_fit as fit
    import rca_g_4d_drr as drr


def rotation(u):
    return Rotation.from_rotvec(u / 42.0).as_matrix().T


def shape_basis(x):
    arc = np.r_[0.0, np.linalg.norm(np.diff(x, axis=0), axis=1).cumsum()]
    knots = np.r_[np.zeros(4), 1 / 3, 2 / 3, np.ones(4)]
    shape = BSpline(knots, np.eye(6), 3)(arc / arc[-1]) @ helmert(6).T
    return shape - shape.mean(0)


def shape(z, x, modes, basis):
    """Local residual has zero mean. The three CTA shapes span a closed triangle."""
    w = softmax([z[0], z[1], 0.7])[:2]
    residual = basis @ z[5:].reshape(-1, 3)
    y = x + np.einsum("i,ijk->jk", w, modes) + z[2:5] + residual

    def back(g):
        dw = np.einsum("ijk,jk->i", modes, g)
        return np.r_[w * (dw - w @ dw), g.sum(0), (basis.T @ g).ravel()]

    return y, w, residual, back


def penalty(y, x, rays, *, displacement_weight=1.0):
    """Physical limits apply before pose correction, in the reference CTA frame."""
    delta = y - x
    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    extra = np.maximum(0, norm - 6.0)
    val = 0.5 * np.sum((delta / 4.0) ** 2) / len(x) + 0.5 * np.mean((extra / 0.45) ** 2)
    grad = (delta / 16 + delta * extra / np.maximum(norm, 1.0e-7) / 0.45**2) / len(x)
    val *= displacement_weight
    grad *= displacement_weight
    if rays is not None:
        depth = (delta * rays).sum(1, keepdims=True)
        val += 0.5 * np.mean((depth / 0.8) ** 2)
        grad += rays * depth / (0.8**2 * len(x))
    edges = np.diff(y, axis=0)
    ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
    le = np.maximum(np.linalg.norm(edges, axis=1), 1.0e-8)
    strain = le / ds - 1.0
    factor = 1.0 / (0.048**2 * ds.sum())
    val += 0.5 * factor * (ds @ strain**2)
    ge = edges * (factor * strain / le)[:, None]
    grad[1:] += ge
    grad[:-1] -= ge
    return val, grad


class Trajectory:
    def __init__(self, x, modes, fn, times, params, pose, lag, stats):
        self.x, self.modes, self.fn = x, modes, fn
        self.stats, self.lag, self.pose = stats, lag, pose
        self.basis = shape_basis(x)
        self.spline = CubicSpline(times, params, bc_type="natural")

    def at(self, t):
        z = self.spline(t)
        y, w, local, _ = shape(z, self.x, self.modes, self.basis)
        return y, w, z[2:5], local

    def world(self, y):
        return y @ rotation(self.pose[3:]) + self.pose[:3]

    def project(self, y):
        return self.fn(self.world(y))

    def time(self, k, v):
        return k[0] + (0.5 - v) * self.lag


def solve(
    x,
    modes,
    fn,
    items,
    marks,
    drr_weight=0.65,
    frozen=None,
    check=False,
    lock_lag=False,
    elastic=None,
    evidence=None,
    *,
    temporal_weight=1.0,
    displacement_weight=1.0,
):
    """items contains only allowed (pair, view) -> (native line, probability) observations.

    With a frozen training trajectory, fit the observed side only, keeping pose and lag.
    Single-view samples have their own clock. No mark from a test pair is accepted.
    """
    if not all(
        np.isfinite(w) and w >= 0 for w in (temporal_weight, displacement_weight)
    ):
        raise ValueError("Invalid diagnostic regularization weight")
    keys = sorted({k for k, v in items})
    views = sorted({v for k, v in items})
    single = len(views) == 1
    if (
        len(keys) < 2
        or any((k, v) not in items for k in keys for v in views)
        or not set(marks) <= set(keys)
        or any(k[1] - k[0] != 7 for k in keys)
        or (single and (marks or frozen is None))
    ):
        raise ValueError("Unexpected training split")
    times = np.asarray([k[0] for k in keys], float)
    n = len(times)
    clock = CubicSpline(times, np.eye(n), bc_type="natural")
    rays = None
    if single:
        _, jac = fit.local._projection(lambda y: frozen.project(y)[views[0]], x)
        rays = np.cross(jac[:, 0], jac[:, 1])
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1.0e-8)
    basis = shape_basis(x)
    curvature = np.diff(helmert(6).T, n=2, axis=0)
    terms = {}
    for (k, v), (line, score) in items.items():
        if evidence is not None:
            terms[k, v] = evidence(k, v, fn, line, score)
            continue
        im = fit.local._image_loss(fn(x)[v], [line])
        term = drr.build(x, fn, v, score, line) if drr_weight else None
        terms[k, v] = (im, term, 1.0)
    if elastic is not None:
        elastic = np.asarray(elastic, dtype=float)
        if (
            elastic.shape != (15, 15)
            or not np.isfinite(elastic).all()
            or not np.allclose(elastic, elastic.T)
            or np.linalg.eigvalsh(elastic)[0] < -1.0e-10
        ):
            raise ValueError("Invalid reduced elastic energy")
    # Temporal differences on unequal knots, scaled per nominal XA interval.
    velocity = np.diff(np.eye(n), axis=0) / np.diff(times)[:, None]
    accel = np.diff(velocity, axis=0)
    cap = np.r_[
        np.tile(np.r_[4.0, 4.0, [5.0] * 3, [4.0] * 15], n), [2.0] * 3, [1.65] * 3, 1.8
    ]
    budget = list(zip(-cap, cap))
    init = np.zeros(len(cap))
    if frozen is not None:
        init[-7:] = np.r_[frozen.pose, 4 * frozen.lag]
        budget[-7:] = [(a, a) for a in init[-7:]]
    elif lock_lag:
        budget[-1] = (0.0, 0.0)
    prior = np.r_[[12.0] * 2, [12.0] * 3, [15.0] * 15]
    rate = np.r_[[9.0] * 2, [13.0] * 3, [17.0] * 15]
    jerk = np.r_[[7.0] * 2, [7.0] * 3, [15.0] * 15]
    pose_sigma = np.r_[[1.3] * 3, [1.1] * 3, 1.15]

    def obj(param):
        z = param[:-7].reshape(n, 20)
        pose = param[-7:-1]
        lag = param[-1] / 4.0
        rot = rotation(pose[3:])
        dr = np.array(
            [
                (rotation(pose[3:] + d) - rotation(pose[3:] - d)) / 2.0e-5
                for d in np.eye(3) * 1.0e-5
            ]
        )
        gpose = param[-7:] / pose_sigma**2
        value = 0.5 * (param[-7:] @ gpose)
        grad = z / prior**2
        value += 0.5 * np.sum(grad * z)
        if elastic is not None:
            force = z[:, 5:] @ elastic
            value += 0.5 * np.sum(z[:, 5:] * force)
            grad[:, 5:] += force
        for mat, scale in ((velocity, rate), (accel, jerk)):
            raw = mat @ z
            value += temporal_weight * 0.5 * np.sum((raw / scale) ** 2)
            grad += temporal_weight * (mat.T @ (raw / scale**2))
        cur = z[:, 5:].reshape(n, 5, 3)
        bend = curvature @ cur
        value += 0.5 * np.sum(bend**2) / 160.0
        grad[:, 5:] += ((curvature.T @ bend) / 160.0).reshape(n, -1)
        for k in keys:
            samples = []
            for v in views:
                slope = 0.0 if single else 0.5 - v
                t = k[0] + slope * lag
                b = clock(t)
                y, _, _, back = shape(b @ z, x, modes, basis)
                world = y @ rot + pose[:3]
                xy, jac = fit.local._projection(lambda a: fn(a)[v], world)
                samples.append((xy, jac, y, world, back, b, t, slope))
            if k in marks:
                val, groot = fit.root_loss([s[0] for s in samples], marks[k])
                value += 0.22 * val
            for v, (q, jac, y, world, back, b, t, slope) in zip(views, samples):
                geo, signal, confidence = terms[k, v]
                factor = confidence / len(views)
                if geo is None:
                    gxy = np.zeros_like(q)
                else:
                    val, gxy = geo(q)
                    value += val * factor
                    gxy *= factor
                if k in marks:
                    gxy += 0.22 * groot[v]
                gw = np.einsum("nij,ni->nj", jac, gxy)
                if signal:
                    s, gs = signal(world)
                    value += s * drr_weight * factor
                    gw += gs * (drr_weight * factor)
                gpose[:3] += gw.sum(0)
                gpose[3:6] += np.einsum("ab,iab->i", y.T @ gw, dr)
                val, g = penalty(y, x, rays, displacement_weight=displacement_weight)
                h = (0.86 if single else 0.41) / len(views)
                value += h * val
                gz = back(gw @ rot.T + h * g)
                grad += b[:, None] * gz
                if slope:
                    gpose[-1] += slope * 0.25 * (gz @ (clock(t, 1) @ z))
        return float(value), np.r_[grad.ravel(), gpose]

    if check:
        rng = np.random.default_rng(183)
        z = init + rng.normal(size=len(init)) * 0.27
        g = obj(z)[1]
        for _ in range(4):
            d = rng.normal(size=len(init))
            fd = (obj(z + d * 1.0e-5)[0] - obj(z - d * 1.0e-5)[0]) / 2.0e-5
            np.testing.assert_allclose(fd, g @ d, atol=3.0e-5, rtol=2.0e-4)

    def run(start):
        result = minimize(
            obj,
            start,
            method="L-BFGS-B",
            jac=True,
            bounds=budget,
            options=dict(maxiter=145, ftol=2.0e-7, gtol=5.0e-5, maxls=35),
        )
        if not result.success or not np.isfinite(result.fun):
            raise ValueError(result.message)
        return result

    sol = run(init)
    lag_cont = sol.x[-1] / 4.0
    nit = sol.nit
    # Refine motion again at the closest 1/8-frame lag for synchronous display/metrics.
    if not single and frozen is None and not lock_lag:
        snapped = np.clip(np.round(lag_cont * 8) / 8, -0.375, 0.375)
        budget[-1] = (4.0 * snapped, 4.0 * snapped)
        sol = run(sol.x)
        nit += sol.nit
    p = sol.x
    stats = dict(
        iterations=nit,
        at_bound=bool(np.any(np.abs(p[:-1]) >= 0.99 * cap[:-1])),
        time_at_bound=bool(abs(lag_cont) >= 0.449),
        lag_continuous=float(lag_cont),
        lag=float(p[-1] / 4),
        pose_shift_mm=float(np.linalg.norm(p[-7:-4])),
        pose_angle_deg=float(np.rad2deg(np.linalg.norm(p[-4:-1]) / 42.0)),
    )
    return Trajectory(
        x, modes, fn, times, p[:-7].reshape(n, -1), p[-7:-1], float(p[-1] / 4), stats
    )
