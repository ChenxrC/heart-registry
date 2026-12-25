"""Conditional rigid heart motion in the fixed CT frame. No displacement of vessel or cameras."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .ray_drr import rotation_jacobian


def estimate(surfaces, center, points, keep, target=1.5, *, conservative=False):
    """A single global rotation, local pre-rotation translations, and acceleration prior."""
    train = points[:, keep]
    t = len(train)
    if len(surfaces) != t or t < 3 or train.shape[1] < 10:
        raise ValueError("Missing heart supports")
    time = np.diff(np.eye(t), n=2, axis=0)
    prior = np.vstack(
        [
            np.diag(np.r_[np.full(3, 1 / 6.0), np.full(3 * t, 1 / 6.0)]),
            np.c_[np.zeros((3 * (t - 2), 3)), np.kron(time, np.eye(3)) / 3.0],
        ]
    )
    if conservative:
        # Stronger prior fixed before comparison: 2 deg on common angles and 4 mm on each translation.
        prior[:3] *= 3.0
        prior[3 : 3 + t * 3] *= 1.5
    scale = 4.0 * np.sqrt(train.shape[1] / 10.0)
    last = None

    def calc(q):
        nonlocal last
        if last is not None and np.array_equal(q, last[0]):
            return last[1:]
        rot = Rotation.from_rotvec(q[:3], degrees=True).as_matrix()
        dt = q[3:].reshape(t, 3)
        J = np.zeros((t, train.shape[1], len(q)))
        y = []
        for k, (a, s) in enumerate(zip(train, surfaces)):
            delta = a - center
            x = delta @ rot + center - dt[k]
            dist, normal = s.query(x)
            J[k, :, 3 + 3 * k : 6 + 3 * k] = -normal
            J[k, :, :3] = np.cross(normal @ rot.T, delta) @ np.deg2rad(rotation_jacobian(q[:3]))
            y.append(dist - target)
        residual = np.r_[np.ravel(y) / scale, prior @ q]
        jac = np.vstack([J.reshape(-1, len(q)) / scale, prior])
        last = (q.copy(), residual, jac)
        return residual, jac

    fit = least_squares(
        lambda x: calc(x)[0],
        np.zeros(3 + 3 * t),
        jac=lambda x: calc(x)[1],
        loss="linear" if conservative else "soft_l1",
        bounds=(-15.0, 15.0),
        max_nfev=60,
        ftol=1e-6,
    )
    if not fit.success:
        raise ValueError("Position fit did not converge")
    R = Rotation.from_rotvec(fit.x[:3], degrees=True).as_matrix()
    trans = fit.x[3:].reshape(t, 3)
    return (
        R,
        trans,
        dict(
            shift_lps_mm=(trans @ R.T).tolist(),
            norm_mm=np.linalg.norm(trans, axis=1).tolist(),
            degrees=fit.x[:3].tolist(),
            rotation_deg=float(np.linalg.norm(fit.x[:3])),
            bound_hit=bool(np.any(abs(fit.x) > 14.99)),
        ),
    )


def apply(vertices, center, R, tr):
    return (vertices - center + tr[:, None]) @ R.T + center


def evaluate(surfaces, center, points, R, tr):
    return np.stack(
        [
            s.query((p - center) @ R + center - u)[0]
            for p, s, u in zip(points, surfaces, tr, strict=True)
        ]
    )
