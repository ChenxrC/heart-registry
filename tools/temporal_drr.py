"""Synthetic image-domain temporal DRR experiment. No patient data or network I/O.

World, camera coordinates and distances are in millimetres. Frames and pixels
are zero-based internally. The web report displays one-based frame numbers.
"""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

SIZE = 96
PIXEL = 1.25  # effective spacing on the isocentre plane, not detector pitch
SOD = 740.0
SID = 1080.0
COUNT = 25
K = 12
CT_TIMES = np.array([0.45, 0.57, 0.69])
HOLD = np.arange(2, COUNT, 5)
TRAIN = np.setdiff1d(np.arange(COUNT), HOLD)
T = np.arange(COUNT) / COUNT
DISPLAY = np.arange(100) / 100
ANGLES = [(0.0, 0.0), (44.0, -12.0), (-54.0, 24.0)]
DELAY = 0.42  # generator only, in frame intervals
EXPOSURE = 0.012  # one synthetic cycle = 1 s
DEFAULT = "cuda" if torch.cuda.is_available() else "cpu"


def tree():
    """Compact curved vessel phantom with shared junctions and tapered widths."""
    xyz = []
    radii = []
    paths = []

    def add(nodes, n, widths, parent=None):
        u = np.linspace(0, 1, len(nodes))
        cs = CubicSpline(u, nodes, axis=0, bc_type="natural")
        dense = np.linspace(0, 1, 1201)
        arc = np.r_[0, np.linalg.norm(np.diff(cs(dense), axis=0), axis=1).cumsum()]
        h = np.interp(np.linspace(0, arc[-1], n), arc, dense)
        curve = cs(h)
        path = []
        for j, point in enumerate(curve):
            if j == 0 and parent is not None:
                path.append(parent)
                continue
            path.append(len(xyz))
            xyz.append(point)
            radii.append(widths[0] + (widths[1] - widths[0]) * j / (n - 1))
        paths.append(path)

    add(
        [
            [9, 39, -10],
            [-11, 34, -3],
            [-24, 19, 8],
            [-25, -3, 14],
            [-18, -26, 12],
            [-3, -35, 6],
            [19, -29, -5],
            [34, -16, -12],
        ],
        74,
        [2.15, 1.42],
    )
    for j, arm, n, width in [
        (17, [[-6, 17, 6], [4, 8, 7], [5, -5, 3], [14, -14, -1]], 30, 1.33),
        (35, [[-33, -10, 7], [-40, -18, 0.5], [-40, -29, -5]], 19, 1.19),
        (57, [[12, -20, 4], [20, -15, 8], [23, -3, 9], [29, 6, 8]], 23, 1.18),
        (86, [[13, 12, 1], [24, 14, -5], [33, 20, -8]], 19, 1.1),
    ]:
        add([xyz[j], *arm], n, [width, 0.83], j)
    return np.array(xyz), np.array(radii), paths


def modes(x):
    """Linear map from six amplitudes in mm to displacements at all samples."""
    u, v, w = (x / 40).T
    a = np.stack([np.tile(row, (len(x), 1)) for row in np.eye(3)])
    return np.concatenate(
        [
            a,
            np.array(
                [
                    np.c_[u, v * 0.72, w],
                    np.c_[-v, u, 0.25 * u * v],
                    np.c_[0.45 * u * v, 0.28 * v * v, np.sin(2.6 * u) + 0.55 * v],
                ]
            ),
        ]
    )


def truth(t, x):
    """Non-spline waveform and additional local motion absent in the estimator."""
    shape = np.shape(t)

    def raw(phase):
        z = 2 * np.pi * np.atleast_1d(phase).reshape(-1)
        a = np.column_stack(
            [
                3.9 * np.sin(z + 0.34) + 0.92 * np.sin(2 * z - 0.1),
                4.6 * np.cos(z - 0.6) + 1.05 * np.sin(3 * z),
                4.2 * np.sin(z - 1.1) + 1.3 * np.cos(2 * z),
                2.65 * np.cos(z - 0.25) + 0.71 * np.cos(2 * z + 0.23),
                2.95 * np.sin(z + 0.37) + 0.9 * np.sin(3 * z - 0.7),
                2.05 * np.sin(2 * z - 0.55) + 0.63 * np.cos(4 * z + 0.4),
            ]
        )
        regional = np.exp(-((x - [4, 5, 6]) ** 2).sum(1) / 300)
        extra = 0.92 * np.sin(3 * z + 1.12) + 0.48 * np.sin(5 * z)
        return np.einsum("fm,mnc->fnc", a, modes(x)) + extra[:, None, None] * regional[
            None, :, None
        ] * [0.5, -0.38, 1.0]

    return (x + raw(t) - raw(0.57)).reshape(*shape, len(x), 3)


def spline(t, knots=K):
    """Uniform periodic cubic B-spline. Differentiable w.r.t. time."""
    u = t * knots
    j = torch.floor(u)
    a = u - j
    w = (
        torch.stack(
            [
                (1 - a) ** 3,
                3 * a**3 - 6 * a**2 + 4,
                -3 * a**3 + 3 * a**2 + 3 * a + 1,
                a**3,
            ],
            -1,
        )
        / 6
    )
    ind = (j.long()[..., None] + torch.arange(-1, 3, device=t.device)) % knots
    return t.new_zeros((*t.shape, knots)).scatter_add(-1, ind, w)


def camera(view):
    # Columns of the transformed points are camera x (right), y (up), z (depth).
    return Rotation.from_euler("yx", ANGLES[view], degrees=True).as_matrix().T


def project(x, v):
    a = x @ camera(v)
    return SIZE / 2 - 0.5 + a[..., :2] * [1, -1] * (SOD / PIXEL) / (SOD + a[..., 2:3])


def rays(points, view, sigma, peak, half=8):
    """Differentiable cone-beam line integral for a batch [B,N,3] of centres.

    Compute squared distance from each centre to the ray with slopes u,v
    using perpendicular offsets near the centre. The finite segment correction
    is negligible at these source and detector distances. Local support is
    truncated in a fixed-size pixel window, without rounding the Gaussian itself.
    """
    m = points.new_tensor(camera(view))
    x, y, z = (points @ m).unbind(-1)
    z = z + SOD
    f = SOD / PIXEL
    c = (SIZE - 1) / 2
    ix = (x / z * f + c).detach().round().long()
    iy = (-y / z * f + c).detach().round().long()
    h = torch.arange(-half, half + 1, device=x.device)
    j = ix[..., None, None] + h
    i = iy[..., None, None] + h[:, None]
    inside = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE)
    idx = (i * SIZE + j).clamp(0, SIZE * SIZE - 1)
    u = (j.to(x.dtype) - c) / f
    v = (c - i.to(x.dtype)) / f
    dx = x[..., None, None] - u * z[..., None, None]
    dy = y[..., None, None] - v * z[..., None, None]
    d2 = (
        dx.square()
        + dy.square()
        - (u * dx + v * dy).square() / (1 + u.square() + v.square())
    )
    sigma = sigma[..., None, None]
    mass = (
        peak[..., None, None]
        * sigma
        * (2 * np.pi) ** 0.5
        * torch.exp(-0.5 * d2 / sigma.square())
    )
    flat = points.new_zeros((len(points), SIZE * SIZE))
    return flat.scatter_add(1, idx.flatten(1), (mass * inside).flatten(1)).reshape(
        -1, SIZE, SIZE
    )


def integrate(tau):
    """Combine the incident photon-normalized intensities, then take minus log."""
    return -torch.logsumexp(-tau, dim=1) + np.log(tau.shape[1])


def exposure(t, n):
    return (
        t[..., None]
        + ((torch.arange(n, device=t.device, dtype=t.dtype) + 0.5) / n - 0.5) * EXPOSURE
    )


def phantom(device):
    x, r, paths = tree()
    sigma = r * 0.8
    lengths = np.zeros(len(x))
    for path in paths:
        lengths[path] = np.maximum(
            lengths[path], np.linalg.norm(np.gradient(x[path], axis=0), axis=1)
        )
    peak = 0.15 * lengths / (np.sqrt(2 * np.pi) * sigma) * np.sqrt(r / 1.5)
    return (
        x,
        r,
        paths,
        torch.as_tensor(sigma, dtype=torch.float32, device=device),
        torch.as_tensor(peak, dtype=torch.float32, device=device),
    )


def simulate(device, seed, *, true_lag=DELAY):
    """Generate contrast-only projections, not a real XA appearance model."""
    x, r, paths, sigma, peak = phantom(device)
    noisy = []
    clean = []
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for v in range(3):
            centre = T + (true_lag / COUNT if v == 1 else 0.0)
            tt = exposure(torch.as_tensor(centre, dtype=torch.float64), 5).numpy()
            moved = torch.tensor(truth(tt, x), device=device, dtype=torch.float32)
            # Spatial contrast variation and unmodelled local opacification.
            w = 1 + 0.11 * np.cos(2 * np.pi * centre[:, None] + x[None, :, 1] * 0.08)
            w[:, 74:] *= 1 - 0.42 * (
                0.5 + 0.5 * np.sin(2 * np.pi * centre[:, None] * 2 + 0.8 * v)
            )
            amp = peak * torch.tensor(w, device=device, dtype=peak.dtype)
            tau = rays(
                moved.flatten(0, 1), v, sigma, amp.repeat_interleave(5, 0), half=10
            )
            ideal = integrate(tau.reshape(COUNT, 5, SIZE, SIZE)).cpu().numpy()
            gain = 0.85 + 0.22 * np.cos(2 * np.pi * centre + v * 0.8)
            # Two low contrast intervals in different views.
            gain *= 1 - 0.64 * np.exp(
                -(((np.arange(COUNT) - (10 + 4 * v)) / 1.15) ** 2)
            )
            ideal = gaussian_filter(ideal, (0, 0.68, 0.68)) * gain[:, None, None]
            background = gaussian_filter(rng.normal(size=ideal.shape), (0, 6, 6))
            img = ideal + 0.060 * background + rng.normal(0, 0.013, ideal.shape)
            noisy.append(img.astype("f"))
            clean.append(ideal.astype("f"))
    return np.array(noisy), np.array(clean)


def periodic(t, values, tq):
    t = np.asarray(t)
    f = CubicSpline(
        np.r_[t, t[0] + 1.0],
        np.concatenate((values, values[:1])),
        bc_type="periodic",
        axis=0,
    )
    return f(np.mod(np.asarray(tq) - t[0], 1) + t[0])


def blur(images, std):
    if not std:
        return images
    w = int(np.ceil(3 * std))
    h = torch.arange(-w, w + 1, dtype=images.dtype, device=images.device)
    a = torch.softmax(-0.5 * (h / std) ** 2, dim=0)
    x = F.conv2d(images[:, None], a.reshape(1, 1, 1, -1), padding=(0, w))
    return F.conv2d(x, a.reshape(1, 1, -1, 1), padding=(w, 0))[:, 0]


def normalized(image):
    a = image.flatten(1)
    return F.normalize(a - a.mean(dim=1, keepdim=True), dim=1)


def fit(images, times, ct, sigma, peak, method, device):
    """Only images from the two training views and the three reference shapes enter here."""
    from scipy.linalg import helmert

    if method not in ("joint", "fixed", "frame") or images.shape != (
        2,
        len(times),
        SIZE,
        SIZE,
    ):
        raise ValueError("Supply only paired training images and nominal times")

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    origin = ct[1]
    basis = modes(origin)
    ct_coefs = np.linalg.lstsq(
        basis.reshape(6, -1).T, (ct - origin).reshape(3, -1).T, rcond=None
    )[0].T
    # Orthonormal contrasts remove the constant mode of the reference-subtracted spline.
    contrasts = tensor(helmert(K).T)
    first = spline(tensor(CT_TIMES[1]))

    def design(t):
        return (spline(t) - first) @ contrasts

    def move(q):
        return ref + (q @ model).reshape(*q.shape[:-1], len(origin), 3)

    ref = tensor(origin)
    model = tensor(basis.reshape(6, -1))
    ct_obs = tensor(ct)
    t = tensor(times)
    lag_free = method == "joint"
    init = periodic(CT_TIMES, ct_coefs, times)
    if method == "frame":
        initial = init
    else:
        initial = np.linalg.lstsq(design(t).cpu().numpy(), init, rcond=None)[0]
    guess = initial.ravel()
    bounds = [(-18.0, 18.0)] * len(guess)
    if lag_free:
        guess = np.r_[guess, 0.0]
        bounds += [(-1.0, 1.0)]
    log = []
    targets = tensor(images.reshape(-1, SIZE, SIZE))

    def evaluate(z):
        if lag_free:
            theta = z[:-1].reshape(-1, 6)
            lag = z[-1]
        else:
            theta = z.reshape(-1, 6)
            lag = 0.0
        if method == "frame":
            q = theta.expand(2, -1, -1)[:, :, None, :]
            prior = 0.0
        else:
            ta = torch.stack([t, t + lag / COUNT])
            q = design(exposure(ta, 3)) @ theta
            fit_ct = move(design(tensor(CT_TIMES)) @ theta)
            p = contrasts @ theta
            bend = p.roll(-1, 0) - 2 * p + p.roll(1, 0)
            prior = (
                0.002 * (fit_ct - ct_obs).square().sum(-1).mean()
                + 0.0006 * bend.square().mean()
            )
        xyz = move(q)
        simulated = []
        for v in (0, 1):
            line = rays(xyz[v].flatten(0, 1), v, sigma, peak)
            simulated.append(integrate(line.reshape(len(t), -1, SIZE, SIZE)))
        render = normalized(blur(torch.cat(simulated), level))
        # Avoid cancellation near NCC=1. The two row vectors have unit norm.
        data = 0.5 * (render - obs).square().sum(1).mean()
        # Small ridge on physical amplitudes, shared across estimators.
        return data + prior + 0.000003 * q.square().mean()

    for level, iters in [(2.7, 48), (1.25, 42), (0.65, 44)]:
        obs = normalized(blur(targets, np.sqrt(max(level**2 - 0.65**2, 0))))

        def cost(z_np):
            z = tensor(z_np).requires_grad_()
            loss = evaluate(z)
            grad = torch.autograd.grad(loss, z)[0]
            return float(loss.detach()), grad.cpu().numpy().astype(float)

        sol = minimize(
            cost,
            guess,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=iters, maxcor=14, ftol=5.0e-8, gtol=5.0e-6, maxls=25),
        )
        if not np.isfinite(sol.fun) or (not sol.success and sol.status != 1):
            raise ArithmeticError(
                (method, level, sol.message, sol.nit, sol.fun, max(abs(sol.jac)))
            )
        guess = sol.x.copy()
        log.append(
            dict(loss=float(sol.fun), n=int(sol.nit), converged=bool(sol.success))
        )
    lag = float(guess[-1]) if lag_free else 0.0
    weights = guess[:-1] if lag_free else guess
    weights = weights.reshape(-1, 6)

    def estimate(grid):
        if method == "frame":
            q = periodic(times, weights, grid)
        else:
            q = design(tensor(grid)).cpu().numpy() @ weights
        return origin + np.einsum("...m,mnj->...nj", q, basis)

    return estimate, dict(
        lag=lag,
        levels=log,
        bound=bool(np.max(abs(weights)) >= 17.99 or abs(lag) >= 0.999),
    )


def distances(x):
    norm = np.linalg.norm(x, axis=-1)
    return dict(
        rms=float((norm**2).mean() ** 0.5),
        mean=float(norm.mean()),
        p95=float(np.percentile(norm, 95)),
        maximum=float(norm.max()),
    )


def evaluate_results(est, x, sigma, peak, images, device):
    actual = truth(DISPLAY, x)
    predicted = est(DISPLAY)
    residual = predicted - actual
    d2 = (np.roll(residual, 1, 0) + np.roll(residual, -1, 0) - 2 * residual) * len(
        DISPLAY
    ) ** 2
    held = T[HOLD]
    src = est(T)
    target = truth(T, x)
    c = project(src, 2) - project(target, 2)
    # Third view additionally evaluated in the intensity domain, without any refit.
    with torch.no_grad():
        xx = est(exposure(torch.as_tensor(T), 3).numpy())
        line = rays(
            torch.tensor(xx, dtype=torch.float32, device=device).flatten(0, 1),
            2,
            sigma,
            peak,
        )
        projection = blur(integrate(line.reshape(COUNT, -1, SIZE, SIZE)), 0.65)
        corr = (
            (
                normalized(projection)
                * normalized(torch.tensor(images[2], device=device))
            )
            .sum(1)
            .cpu()
            .numpy()
        )
    return dict(
        all_mm=distances(residual),
        hold_mm=distances(est(held) - truth(held, x)),
        acc_mm_s2=distances(d2),
        third_px=distances(c),
        third_ncc=float(corr.mean()),
        rms_t=np.sqrt((residual**2).sum(-1).mean(-1)).tolist(),
        hold_by_frame=np.sqrt(
            ((est(held) - truth(held, x)) ** 2).sum(-1).mean(-1)
        ).tolist(),
        third_by_frame=np.sqrt((c**2).sum(-1).mean(-1)).tolist(),
    )


def solve_run(device, seed, folder):
    started = time.monotonic()
    x, r, paths, sigma, peak = phantom(device)
    noisy, clean = simulate(device, seed)
    ct = truth(CT_TIMES, x)
    methods = {"cta": lambda times: periodic(CT_TIMES, ct, times)}
    diagnostics = {}
    for method in ("frame", "fixed", "joint"):
        estimated, log = fit(
            noisy[:2, TRAIN].copy(), T[TRAIN], ct, sigma, peak, method, device
        )
        diagnostics[method] = log
        methods[method] = estimated
        print(method, "fit", round(time.monotonic() - started, 2), log, flush=True)
    results = {
        k: evaluate_results(est, x, sigma, peak, noisy, device)
        for k, est in methods.items()
    }
    for k, y in results.items():
        print(
            k,
            "all/hold/third/acc/C-NCC",
            *[
                round(y[key]["rms"], 4)
                for key in ("all_mm", "hold_mm", "third_px", "acc_mm_s2")
            ],
            round(y["third_ncc"], 4),
            flush=True,
        )
    summary = dict(
        seed=seed,
        diag=diagnostics,
        metrics=results,
        delay=DELAY,
        seconds=time.monotonic() - started,
    )
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"score_{seed}.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2), encoding="utf8"
    )
    return methods, summary, noisy, clean


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=730)
    parser.add_argument("--device", default=DEFAULT)
    args = parser.parse_args()
    solve_run(args.device, args.seed, args.out)
