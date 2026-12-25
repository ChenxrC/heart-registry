"""Sensitivity to unique exposure times. S3 is a step index, not a physiological clock."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_decomp_run as run
else:
    import rca_g_decomp_run as run


class ClockFit:
    """An S2 exposure is observed once. Interpolate the 3D points, never XA intensities."""

    def __init__(self, problem, pairs, anchors):
        from copy import copy

        if problem.n != len(pairs) or [k[1] for k in pairs] != list(
            range(1, problem.n + 1)
        ):
            raise ValueError("S3 is not the unit step clock")
        if not set(anchors) <= set(pairs):
            raise ValueError("Missing landmark anchors")
        self.pr = copy(problem)
        self.pr.obs = []
        locations = defaultdict(list)
        for i, v, w, geo, sig in problem.obs:
            locations[v, pairs[i][v]].append((i, w, geo, sig))
        self.keys = sorted(locations)
        self.k2 = sum(v == 0 for v, t in self.keys)
        self.base = []
        self.free = []
        for r, (v, t) in enumerate(self.keys):
            q = locations[v, t]
            if any(q[0][2] is not a[2] or q[0][3] is not a[3] for a in q):
                raise ValueError("Different evidence for one exposure")
            times = [item[0] for item in q]
            self.base.append(np.mean(times))
            fixed = any(pairs[i] in anchors for i in times)
            if v == 0 and t not in (1, self.k2) and not fixed:
                self.free.append(r)
            self.pr.obs.append((r, v, sum(item[1] for item in q), q[0][2], q[0][3]))
        self.base = np.array(self.base)
        if (np.diff(self.base[: self.k2]) < 1).any():
            raise ValueError("Invalid S2 times")
        self.spline = CubicSpline(
            np.arange(problem.n), np.eye(problem.n), bc_type="natural"
        )
        self.npar = problem.n * problem.dim

    def unpack(self, p):
        z = p[: self.npar].reshape(self.pr.n, -1)
        tau = np.zeros(len(self.keys))
        if len(p) > self.npar:
            tau[self.free] = p[self.npar :]
        return z, tau

    def objective(self, p):
        z, delta = self.unpack(p)
        t = self.base + delta
        value, gz, gt = self.pr.objective(z, (self.spline(t), self.spline(t, 1)))
        # A local correction in units of S3 steps, with fixed endpoints and manual anchors.
        if len(p) == self.npar:
            return value, gz.ravel()
        u = np.diff(delta[: self.k2])
        value += 0.5 * np.sum((delta / 0.65) ** 2) + 0.5 * np.sum((u / 0.75) ** 2)
        gt += delta / 0.65**2
        gt[1 : self.k2] += u / 0.75**2
        gt[: self.k2 - 1] -= u / 0.75**2
        return value, np.r_[gz.ravel(), gt[self.free]]

    def solve(self, initial=None):
        p = self.pr
        bound = np.tile(p.bound, p.n)
        start = (
            np.zeros(self.npar)
            if initial is None
            else np.r_[initial, np.zeros(len(self.free))]
        )
        if initial is not None:
            bound = np.r_[bound, np.full(len(self.free), 0.45)]
        res = minimize(
            self.objective,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(-bound, bound)),
            options=dict(maxiter=400, ftol=1.0e-8, gtol=5.0e-5, maxls=36),
        )
        if not res.success:
            raise ValueError(res.message)
        z, delta = self.unpack(res.x)
        t = self.base + delta
        if (
            np.min(np.diff(t[: self.k2])) < 0.09999
            or min(t) < 0
            or max(t) > self.pr.n - 1
        ):
            raise ValueError("Clock inversion or extrapolation")
        y = p.evaluate(z)[0]
        obs = (self.spline(t) @ y.reshape(len(y), -1)).reshape(-1, *p.x.shape)
        for i, v, _, geo, sig in p.obs:
            grid = sig._opt if geo is not None else sig.grid
            if (obs[i] @ p.p[v, 2, :3] + p.p[v, 2, 3]).min() < grid.z_min:
                raise ValueError("Motion outside calibrated support")
        return res.x, dict(
            times=t + 1,
            delta=delta,
            knots=y,
            exposures=obs,
            nit=res.nit,
            obj=res.fun,
            hits=(np.abs(z) >= p.bound * 0.999).any(1),
        )


def evaluate(root, scale):
    x, modes, fn, _, pairs, cases, _, _ = run.read(root)
    pr = run.d.Problem(x, modes, fn, cases)
    for a in (pr.prior, pr.vel, pr.acc):
        a *= scale
    anchored = [(12, 19), (13, 20), (14, 21), (15, 22)]
    clock = ClockFit(pr, pairs, anchored)
    out = {"scale": scale, "n_exposures": len(clock.keys), "models": {}}
    start = None
    for name in ("mid", "refined"):
        start, sol = clock.solve(start)
        hits = {}
        for j, (v, t) in enumerate(clock.keys):
            hits[v, t] = dict(p=fn(sol["exposures"][j])[v], time=sol["times"][j])
        errors = []
        rows = []
        for k, c in zip(pairs, cases, strict=True):
            a = [hits[v, t] for v, t in enumerate(k)]
            px = [
                run.fit.score(a[v]["p"], c[v][0])["mean"]
                if c[v][0] is not None
                else None
                for v in range(2)
            ]
            errors.append(px)
            rows.append(
                dict(
                    times=[r["time"] for r in a],
                    px=px,
                    p=[run.fit.preview(r["p"]).round(4) for r in a],
                )
            )
        s = run.aggregate(pairs, errors)
        jump = np.median(np.linalg.norm(np.diff(sol["knots"], axis=0), axis=2), axis=1)
        delta = sol["delta"][: clock.k2]
        s.update(
            max_jump=jump.max(),
            max_delta=np.abs(delta).max(),
            n_bounds=int(np.sum(np.abs(delta) >= 0.4499)),
            deltas=delta,
            n_free=len(clock.free),
            iterations=sol["nit"],
            cost=sol["obj"],
            motion_bounds=np.flatnonzero(sol["hits"]) + 1,
        )
        out["models"][name] = dict(summary=s, steps=rows)
        print(
            "Clock",
            scale,
            name,
            s["iterations"],
            np.round([s["mean"], s["s2"], s["s3"], s["max_jump"], s["max_delta"]], 4),
            "n_bounds",
            s["n_bounds"],
            "15",
            np.round(errors[14], 2),
            "S2 time",
            rows[14]["times"][0],
            flush=True,
        )
    if (
        out["models"]["refined"]["summary"]["cost"]
        > out["models"]["mid"]["summary"]["cost"] + 1e-7
    ):
        raise ValueError("Nested solution did not improve")
    run.json_out(root / f"rca_g_decomp_01/clock_{scale}.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scale", type=int, choices=(1, 2, 4))
    p.add_argument(
        "root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
        nargs="?",
    )
    args = p.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.root, args.scale)
