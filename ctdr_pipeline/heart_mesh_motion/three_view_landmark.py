"""Three-view XA landmark audit with a frozen nominal camera hypothesis.

The native image is reflected horizontally relative to the project camera.
A pair alone defines the prediction. The minimax check is post-evaluation.
"""

from itertools import product
import numpy as np
from scipy.optimize import linprog

from .geometry import project_lps
from .paired_vessel import focal, midpoint, rays


def native_point(crop, normalized):
    bounds = np.asarray(crop, dtype=float)
    if (
        bounds.shape != (4,)
        or not np.isfinite(bounds).all()
        or (bounds[:2] < 0).any()
        or (bounds[2:] > 512).any()
        or (bounds[2:] <= bounds[:2]).any()
    ):
        raise ValueError("Invalid crop")
    if (
        not isinstance(normalized, list)
        or len(normalized) != 2
        or any(type(z) not in (int, float) or not 0 <= z <= 1 for z in normalized)
    ):
        raise ValueError("Invalid preview point")
    return bounds[:2] + (bounds[2:] - bounds[:2]) * np.asarray(normalized) - 0.5


def reflect(q):
    return np.asarray(q) * [-1.0, 1.0] + [511.0, 0.0]


def project(camera, x):
    y, z = project_lps(np.atleast_2d(x), camera)
    if np.any(
        z >= np.dot(camera.n_lps, camera.detector_center_lps_mm - camera.source_lps_mm)
    ):
        raise ValueError("Point past detector")
    return reflect(y)


def predict(cameras, marks):
    """Only two annotations enter this function, no third ray or patient prior."""
    if len(cameras) != 2 or len(marks) != 2:
        raise ValueError("Exactly two observations required")
    a, b = cameras
    u, v = reflect(np.asarray(marks, dtype=float))[:, None, :]
    center, gap = midpoint(a, b, u, v)
    unit = []
    ends = []
    for cam, pt in zip((a, b), (u, v), strict=True):
        direction = rays(cam, pt)[0]
        direction /= np.linalg.norm(direction)
        unit.append(direction)
        source = cam.source_lps_mm
        ends.append(source + direction * (direction @ (center[0] - source)))
    if not np.allclose(
        np.mean(ends, axis=0), center[0], atol=1.0e-7, rtol=0
    ) or not np.isclose(np.linalg.norm(ends[0] - ends[1]), gap[0], atol=1.0e-7):
        raise ValueError("Ray/closest-point inconsistency")
    angle = np.degrees(np.arccos(np.clip(abs(unit[0] @ unit[1]), 0.0, 1.0)))
    return dict(
        xyz_model_mm=center[0].tolist(),
        gap_model_mm=float(gap[0]),
        rays_deg=float(angle),
        endpoints_model_mm=np.asarray(ends).tolist(),
        directions=np.asarray(unit).tolist(),
    )


def component_floor(cameras, points, iterations=23):
    """Global minimax per-coordinate pixel residual at fixed cameras.

    At each allowed error d, intersect viewing frusta of the square pixel
    intervals. Positive depth makes the six constraints per camera linear.
    No point from this separate diagnostic is used for the held-out score.
    """
    points = np.asarray(points, dtype=float)
    if (
        points.shape != (len(cameras), 2)
        or not np.isfinite(points).all()
        or len(cameras) < 2
    ):
        raise ValueError("Invalid observations")
    # Normalize by positive depth z0 in the first view. Cartesian constraints
    # nearly vanish at a shared source even for incompatible observations.
    # Variables are the first detector's two pixel offsets and SID0/z0.
    ref = cameras[0]
    sid0 = ref.n_lps @ (ref.detector_center_lps_mm - ref.source_lps_mm)
    fx, fy = focal(ref)
    base = ref.n_lps
    inv_depth = np.array([0.0, 0.0, 1.0 / sid0])
    G = []
    H = []
    g = []
    h = []
    for cam, xy in zip(cameras, points, strict=True):
        src, n = cam.source_lps_mm, cam.n_lps
        sid = n @ (cam.detector_center_lps_mm - src)
        # (X - src)/z0 = base + transform @ variables
        transform = np.column_stack(
            (ref.u_lps / fx, ref.v_lps / fy, (ref.source_lps_mm - src) / sid0)
        )
        depth = n @ transform
        G.extend([1.0e-4 * inv_depth - depth, depth - (sid - 1.0e-4) * inv_depth])
        H.extend([np.zeros(3)] * 2)
        g.extend([n @ base, -n @ base])
        h.extend([0.0, 0.0])
        for axis, offset, scale in zip(
            [cam.u_lps, cam.v_lps],
            cam.principal_xy_px - reflect(xy),
            focal(cam),
            strict=True,
        ):
            row = scale * axis + offset * n
            G.extend([row @ transform, -row @ transform])
            H.extend([depth, depth])
            g.extend([-row @ base, row @ base])
            h.extend([-n @ base, -n @ base])
    G, H, g, h = map(np.asarray, [G, H, g, h])

    def feasible(d):
        opt = linprog(
            [0.0, 0.0, 1.0],
            A_ub=G - d * H,
            b_ub=g - d * h,
            bounds=[
                (None, None),
                (None, None),
                (sid0 / (sid0 - 1.0e-4), sid0 / 1.0e-4),
            ],
            method="highs",
            options={"primal_feasibility_tolerance": 1.0e-9},
        )
        if opt.status == 2:
            return False
        if not opt.success:
            raise ValueError("Frustum test failed")
        x, y, k = opt.x
        point = ref.source_lps_mm + (sid0 / k) * (
            base + ref.u_lps * (x / fx) + ref.v_lps * (y / fy)
        )
        error = max(
            np.max(np.abs(project(c, point)[0] - p))
            for c, p in zip(cameras, points, strict=True)
        )
        if error > d + 0.0001:
            raise ValueError("Invalid feasible solution")
        return True

    low, high = 0.0, 512.0
    if not feasible(high):
        raise ValueError("No common field")
    for _ in range(iterations):
        test = (low + high) / 2
        if feasible(test):
            high = test
        else:
            low = test
    return [low, high]


def evaluate(cameras, xy, pair, held):
    """Use the preplanned pair, only then score the third observation."""
    if (
        len(cameras) != 3
        or set(cameras) != set(xy)
        or len(pair) != 2
        or len(set(pair)) != 2
        or set(pair) != (set(cameras) - {held})
    ):
        raise ValueError("Invalid split")
    inputs = [cameras[k] for k in pair]
    obs = [xy[k] for k in pair]
    fit = predict(inputs, obs)
    predicted = {k: project(cam, fit["xyz_model_mm"])[0] for k, cam in cameras.items()}
    rows = {}
    for k in cameras:
        residual = predicted[k] - xy[k]
        rows[k] = dict(
            role="held" if k == held else "input",
            observed_xy=xy[k].tolist(),
            predicted_xy=predicted[k].tolist(),
            delta_xy=residual.tolist(),
            error_px=float(np.linalg.norm(residual)),
        )
    primary = rows[held]["error_px"]
    # A deliberately specified discrete stress test. Never fit with the held click.
    step = 2.0 * 388.0 / 240.0
    grid = np.stack(list(product([-step, 0.0, step], repeat=6))).reshape(-1, 3, 2)
    order = [*pair, held]
    variants = np.stack([xy[k] for k in order]) + grid
    a, b = reflect(variants[:, :2]).transpose(1, 0, 2)
    centers, _ = midpoint(*inputs, a, b)
    errors = np.linalg.norm(project(cameras[held], centers) - variants[:, 2], axis=1)
    if not np.isclose(errors[len(errors) // 2], primary):
        raise ValueError("Bad perturbation origin")
    return dict(
        pair=pair,
        held=held,
        fit=fit,
        views=rows,
        held_error_px=primary,
        perturbation=dict(
            preview_px=2,
            native_px=step,
            grid_count=len(errors),
            range_px=[float(errors.min()), float(errors.max())],
        ),
        pair_component_floor_px=component_floor(inputs, obs),
        all_component_floor_px=component_floor(
            [cameras[k] for k in order], [xy[k] for k in order]
        ),
    )
