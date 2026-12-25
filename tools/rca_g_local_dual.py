"""Supplemental two-view fit. Both XA images contribute to one 3-D motion.

The two observed trunk curves are training data. Only landmarks excluded
from this fit can be used as a separate correspondence check.
"""

import numpy as np
from scipy.optimize import minimize

if __package__:
    from . import rca_g_local_fit as single
else:
    import rca_g_local_fit as single


def _objective(x, fn, obs, mode):
    """Average both image terms and both conservative ray-depth priors.

    Taking the mean also preserves the scale of shared displacement, strain
    and bending terms. Each view sees the same spline or rigid parameters.
    """
    if len(obs) != 2 or mode not in ("rigid", "local"):
        raise ValueError("Expected two sets of lines and a shared motion model")

    def view(i):
        def project(points):
            pair = fn(points)
            if len(pair) != 2:
                raise ValueError("Expected two projections")
            return pair[i]

        return project

    limits, move, left = single._objective(x, view(0), obs[0], mode)
    _, _, right = single._objective(x, view(1), obs[1], mode)

    def cost(z):
        a, da = left(z)
        b, db = right(z)
        return 0.5 * (a + b), 0.5 * (da + db)

    return limits, move, cost


def fit_pair(curve, fn, obs, mode="local"):
    """Return the shared XYZ curve (mm) in memory and scalar diagnostics.

    fn(XYZ) projects to S2 and S3 in native pixels. obs holds two lists of
    observed trunk polylines. Failed trials keep the undeformed input.
    """
    info = dict(
        status="invalid_input",
        converged=False,
        at_bound=False,
        max_mm=0.0,
        length_change_pct=0.0,
        strain_p95_pct=0.0,
    )
    try:
        x = np.asarray(curve, dtype=float).copy()
    except (TypeError, ValueError):
        return curve, info
    try:
        if x.ndim != 2 or x.shape[1] != 3 or len(x) < 4 or not np.isfinite(x).all():
            return x, info
        ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
        if ds.min() < 1.0e-8:
            return x, info
        limits, move, cost = _objective(x, fn, obs, mode)
        result = minimize(
            cost,
            np.zeros_like(limits),
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(-limits, limits, strict=True)),
            options=dict(maxiter=120, gtol=1.0e-6, ftol=1.0e-10),
        )
        info["at_bound"] = bool(np.any(np.abs(result.x) >= 0.985 * limits))
        if not result.success or not np.isfinite(result.fun):
            info["status"] = "not_converged"
            return x, info
        y, _ = move(result.x)
        lengths = np.linalg.norm(np.diff(y, axis=0), axis=1)
        shift = np.linalg.norm(y - x, axis=1).max()
        if not np.isfinite(y).all() or lengths.min() < 1.0e-8 or shift > 8.0:
            info["status"] = "rejected"
            return x, info
        info.update(
            status="ok",
            converged=True,
            max_mm=float(shift),
            length_change_pct=float(100.0 * (lengths.sum() / ds.sum() - 1.0)),
            strain_p95_pct=float(np.percentile(np.abs(lengths / ds - 1.0) * 100.0, 95)),
        )
        return y, info
    except (
        ValueError,
        TypeError,
        FloatingPointError,
        OverflowError,
        np.linalg.LinAlgError,
    ):
        return x, info
