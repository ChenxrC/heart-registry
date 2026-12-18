"""Experimental RCA-to-CT attachment. One shared XA-to-LPS transform, no per-view refit."""

from dataclasses import replace

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .fused_motion import detector_jacobian
from .geometry import project_lps

STATIONS = [0, 95, 150, 215, 300, 400, 500]


def matrix(parameters, pivot):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(np.deg2rad(parameters[3:])).as_matrix()
    transform[:3, 3] = pivot + parameters[:3] - transform[:3, :3] @ pivot
    return transform


def move(points, transform):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def transform_camera(cam, transform):
    def vector(v):
        return (transform[:3, :3] @ v).tolist()

    return replace(
        cam,
        source_lps_mm=move(cam.source_lps_mm, transform).tolist(),
        detector_center_lps_mm=move(cam.detector_center_lps_mm, transform).tolist(),
        u_lps=vector(cam.u_lps),
        v_lps=vector(cam.v_lps),
        n_lps=vector(cam.n_lps),
        geometry_accepted=False,
    )


class Surface:
    """A signed distance query and a fixed barycentric material correspondence."""

    def __init__(self, vertices, faces):
        import pyvista
        import vtk

        self.v = np.asarray(vertices, dtype=float)
        self.f = np.asarray(faces)
        a, b, c = self.v[self.f].transpose(1, 0, 2)
        if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:
            self.f = self.f[:, ::-1]
        mesh = pyvista.PolyData(self.v, np.c_[np.full(len(faces), 3), self.f].ravel())
        if mesh.n_open_edges:
            raise ValueError("Surface must be closed")
        self.field = vtk.vtkImplicitPolyDataDistance()
        self.field.SetInput(mesh)
        self.mesh = mesh

    def query(self, x):
        q = np.empty_like(x, dtype=float)
        d = np.array([self.field.EvaluateFunctionAndGetClosestPoint(i, j) for i, j in zip(x, q)])
        normal = (x - q) / np.where(np.abs(d) > 1e-8, d, 1.0)[:, None]
        for k in np.flatnonzero(np.abs(d) <= 1e-8):
            self.field.EvaluateGradient(x[k], normal[k])
        return d, normal

    def bind(self, x):
        cells, closest = self.mesh.find_closest_cell(x, return_closest_point=True)
        idx = self.f[cells]
        a, b, c = self.v[idx].transpose(1, 0, 2)
        B = np.stack([b - a, c - a], axis=2)
        Bt = B.transpose(0, 2, 1)
        uv = np.linalg.solve(Bt @ B, Bt @ (closest - a)[:, :, None])[:, :, 0]
        weights = np.column_stack([1.0 - uv.sum(1), uv])
        if weights.min() < -1e-6 or weights.max() > 1 + 1e-6:
            raise ValueError("Material attachment outside triangle")
        np.testing.assert_allclose((self.v[idx] * weights[:, :, None]).sum(1), closest, atol=1e-6)
        return idx, weights


def edge_residual(vertices, faces, cam, edge):
    """True left projected triangle boundary on the observed S1 detector rows."""
    samples = np.asarray(edge)
    x, y = project_lps(vertices, cam)[0].T
    i, j = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    # A closed oriented mesh contains both directions of every edge.
    keep = (y[i] <= samples[:, 1].max()) & (y[j] > samples[:, 1].min()) & (y[i] < y[j])
    i, j = i[keep], j[keep]
    out = []
    for row in np.unique(samples[:, 1]):
        k = (y[i] <= row) & (y[j] > row)
        if not np.any(k):
            return np.full(len(samples), 512.0)
        a, b = i[k], j[k]
        out.append((x[a] + (row - y[a]) * (x[b] - x[a]) / (y[b] - y[a])).min())
    return np.asarray(out)[np.searchsorted(np.unique(samples[:, 1]), samples[:, 1])] - samples[:, 0]


def static_pose(surface, reference, radii, cam, edge, *, corridor):
    """Robust multistart fit. All seven XA pairs share these six parameters."""
    corridor = np.asarray(corridor, dtype=float)
    if corridor.shape != (len(STATIONS), 3) or not np.isfinite(corridor).all():
        raise ValueError("Expected a finite LPS corridor at the seven trunk stations")
    pivot = reference.mean(0)

    def residual(t):
        T = matrix(t, pivot)
        q = move(reference, T)
        gap = surface.query(q[::5])[0] - radii[::5] - 0.45
        arc = edge_residual(surface.v, surface.f, transform_camera(cam, T), edge)
        region = q[STATIONS] - corridor
        return np.r_[gap * (1 + 0.65 * (gap < 0)), 0.65 * t, 0.6 * region.ravel(), 0.29 * arc]

    seeds = [[0] * 6, [-15, -13, -18, 4, 7, 0], [-6, -30, -18, 10, -12, 15], [-9, -28, -16, 0, 0, 25]]
    fits = [
        least_squares(
            residual,
            seed,
            bounds=([-35, -46, -34, -32, -32, -32], [35, 15, 20, 32, 32, 32]),
            loss="soft_l1",
            f_scale=5,
            max_nfev=65,
            ftol=1e-5,
        )
        for seed in seeds
    ]
    best = min(fits, key=lambda fit: fit.cost)
    return matrix(best.x, pivot), best.x, [float(fit.cost) for fit in fits]


def basis(n, intervals):
    knots = np.r_[np.zeros(3), np.linspace(0, 1, intervals + 1), np.ones(3)]
    return BSpline.design_matrix(np.linspace(0, 1, n), knots, 3).toarray()


def optimize_path(
    original,
    radii,
    surface,
    cams,
    offset,
    strength,
    *,
    traces=None,
    target=None,
    anchors=(),
    steps=24,
    manual=(),
    manual_weight=10.0,
):
    """Damped Gauss-Newton over smooth offsets, preserving ordered observations."""
    stride = 5
    samples = np.arange(0, len(original), stride)
    if len(original) != 501 or len(radii) != 501 or strength <= 0:
        raise ValueError("Expected a sampled 501-point trunk and positive weight")
    B = basis(len(original), 22)
    b = B[samples]
    db = np.diff(b, axis=0)
    ref = original[samples]
    desired_length = np.linalg.norm(np.diff(ref, axis=0), axis=1)
    curve = np.kron(np.diff(b, n=2, axis=0), np.eye(3))
    k = np.zeros((b.shape[1], 3))
    ordered = np.full(len(b), 0.22 if traces is not None else 0.65)
    ordered[[0, -1]] = 0.92
    for index in anchors:
        ordered[np.argmin(abs(samples - index))] = 1.0
    inputs = []
    for i, cam in enumerate(cams):
        uv = project_lps(ref - offset, cam)[0]
        obs = None
        if traces is not None:
            xy = gaussian_filter1d(np.asarray(traces[i], float), 1.0, axis=0)
            tangent = np.gradient(gaussian_filter1d(xy, 3.0, axis=0), axis=0)
            normals = np.column_stack([-tangent[:, 1], tangent[:, 0]])
            normals /= np.maximum(1e-7, np.linalg.norm(normals, axis=1))[:, None]
            obs = (xy, cKDTree(xy), normals)
        inputs.append((cam, uv, obs))

    def design(M, g):
        return (M[:, :, None] * g[:, None, :]).reshape(len(M), -1)

    for _ in range(steps):
        x = ref + b @ k
        d, normal = surface.query(x)
        gap = d - radii[samples] - 0.56
        w = 24.0 * (gap < -0.16)
        G = design(b, normal)
        A = [G * strength, G * w[:, None]]
        e = [gap * strength, (gap + 0.16) * w]
        for cam, uv0, obs in inputs:
            uv = project_lps(x - offset, cam)[0]
            J = detector_jacobian(x - offset, cam)
            for j in range(2):
                A.append(design(b, J[:, j]) * ordered[:, None])
                e.append((uv - uv0)[:, j] * ordered)
            if obs is not None:
                xy, tree, n = obs
                near = tree.query(uv)[1]
                A.append(design(b, np.einsum("ni,nij->nj", n[near], J)))
                e.append(((uv - xy[near]) * n[near]).sum(1))
        # Evaluate each reviewed takeoff at its exact sample, not the nearest stride.
        for j, xy, reliability, direction in manual:
            pt = original[j : j + 1] + B[j : j + 1] @ k - offset
            for k_view, (cam, mark) in enumerate(zip(cams, xy)):
                J = detector_jacobian(pt, cam)[0]
                delta = project_lps(pt, cam)[0][0] - mark
                A.append(np.kron(B[j : j + 1], J) * manual_weight * reliability)
                e.append(delta * manual_weight * reliability)
                if direction is not None:
                    vec = direction[k_view]
                    upstream = original[j - 12 : j - 11] + B[j - 12 : j - 11] @ k - offset
                    residual = (project_lps(upstream, cam)[0] - project_lps(pt, cam)[0])[0]
                    unit = vec / np.linalg.norm(vec)
                    defect = residual - unit * np.linalg.norm(residual)
                    jac = np.kron(B[j - 12 : j - 11], detector_jacobian(upstream, cam)[0]) - np.kron(
                        B[j : j + 1], J
                    )
                    A.append(
                        1.9
                        * (np.eye(2) - np.outer(unit, residual / max(np.linalg.norm(residual), 1e-8)))
                        @ jac
                    )
                    e.append(1.9 * defect)
        if target is not None:
            # Tangential motion is allowed. Normal slippage is more expensive.
            diff = x - target[samples]
            A.extend([np.kron(b, np.eye(3)) * 0.58, design(b, normal) * 1.3])
            e.extend([diff.ravel() * 0.58, (diff * normal).sum(1) * 1.3])
        seg = np.diff(x, axis=0)
        length = np.linalg.norm(seg, axis=1)
        A.append(design(db, seg / np.maximum(1e-8, length)[:, None]) * 50.0)
        e.append((length - desired_length) * 50.0)
        scale = 90.0
        A.append(scale * curve)
        e.append(scale * (curve @ k.ravel()))
        A = np.vstack(A)
        e = np.concatenate(e)
        step = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * 2.0, -A.T @ e).reshape(k.shape)
        norm = np.linalg.norm(b @ step, axis=1).max()
        k += step * min(0.50, 1.6 / max(norm, 1e-7))
        if norm < 0.003:
            break
    return original + B @ k


def follow(surface, vertices, static):
    ids, weights = surface.bind(static)
    shift = ((vertices[:, ids] - surface.v[ids]) * weights[None, :, :, None]).sum(2)
    return static + gaussian_filter1d(shift, 8, axis=1), ids, weights


def branch_pose(
    original,
    radii,
    surface,
    cams,
    offset,
    root,
    traces,
    main,
    R,
    strength=6,
    *,
    directions=None,
    margin=1.05,
):
    """Rotate about the takeoff, progressively separating the tubes outside the junction."""
    local = original - original[0]

    def curve(t):
        return local @ Rotation.from_rotvec(t).as_matrix().T + root

    views = [(c, project_lps(original - offset, c)[0], cKDTree(xy)) for c, xy in zip(cams, traces)]
    from scipy.spatial.distance import cdist

    arc = np.r_[0.0, np.linalg.norm(np.diff(original, axis=0), axis=1).cumsum()]
    trunk_margin = (radii[:, None] + R[None, :] + margin) * np.minimum(arc[:, None] / 6, 1.0)

    def objective(t):
        p = curve(t)
        gap = surface.query(p)[0] - radii - 0.52
        terms = [strength * gap, 2 * strength * np.minimum(gap + 0.15, 0), t * 32.0]
        terms.append(110.0 * np.minimum((cdist(p, main) - trunk_margin).min(axis=1), 0))
        for c, baseline, tree in views:
            uv = project_lps(p - offset, c)[0]
            terms.extend([(uv - baseline).ravel() * 0.44, tree.query(uv)[0]])
        if directions is not None:
            for vec, (cam, _, _) in zip(directions, views):
                uv = project_lps(p[[0, 15]] - offset, cam)[0]
                delta = uv[1] - uv[0]
                terms.append(3.0 * (delta - vec * np.linalg.norm(delta) / np.linalg.norm(vec)))
        return np.concatenate(terms)

    seeds = [[0.0, 0.0, 0.0], [0.8, 0.8, 0.0], [1.35, 1.25, -0.25], [1.5, 1.4, -0.85]]
    fits = [least_squares(objective, x, bounds=(-1.95, 1.95), max_nfev=45) for x in seeds]
    return curve(min(fits, key=lambda x: x.cost).x)


def refine_clearance(series, radii, queries, interpolate, *, branch=False, passes=3):
    """Spread the clearance deficit across neighbours in space and both keys in time."""
    from scipy.ndimage import maximum_filter1d

    out = series.copy()
    sigma = 11
    for _ in range(passes):
        need = np.zeros(out.shape[:2])
        normals = np.zeros_like(out)
        sample = interpolate(out)
        for t, surface in queries:
            d, n = surface.query(sample(t))
            deficit = np.maximum(radii + 0.30 - d, 0.0)
            i, j = int(t), int(np.ceil(t))
            need[i] = np.maximum(need[i], deficit)
            need[j] = np.maximum(need[j], deficit)
            if i == j:
                normals[i] = n
        if need.max() < 0.02:
            break
        magnitude = gaussian_filter1d(
            maximum_filter1d(need, sigma + 2, axis=1), sigma, axis=1, mode="nearest"
        )
        normal = gaussian_filter1d(normals, sigma, axis=1, mode="nearest")
        if branch:
            magnitude *= np.minimum(np.arange(len(radii)) / 18.0, 1.0)
        out += magnitude[:, :, None] * normal
    return out


def branch_interpolator(trunk, roots, start, curves):
    """Use the same moving takeoff and smoothstep interpolation as the viewer."""

    def sample(t):
        i, j = int(t), int(np.ceil(t))
        w = (t - i) ** 2 * (3.0 - 2.0 * (t - i))
        u = roots[i] + w * (roots[j] - roots[i])
        y = trunk(start + t)
        origin = y[int(u)] * (1 - u % 1) + y[int(np.ceil(u))] * (u % 1)
        return origin + (curves[i] - curves[i, 0]) * (1 - w) + (curves[j] - curves[j, 0]) * w

    return sample


def segment_bounds(x, radii, surface, trunk=None, main_radii=None, junction=6.0):
    """Conservative bounds on the complete triangulated display tube at one time.

    Every point between rings lies within half a segment length plus the
    larger of the two radii of the segment midpoint. Trim the initial
    junction only for the branch versus trunk check.
    """
    from scipy.spatial.distance import cdist

    def balls(points, r):
        length = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return (points[1:] + points[:-1]) * 0.5, length * 0.5 + np.maximum(r[1:], r[:-1]), length

    mid, size, length = balls(x, radii)
    out = dict(shell_lower_mm=float((surface.query(mid)[0] - size).min()))
    if trunk is not None:
        main, extent, _ = balls(trunk, main_radii)
        keep = length.cumsum() >= junction
        if not np.any(keep):
            raise ValueError("Side branch shorter than the excluded junction")
        gaps = cdist(mid[keep], main) - size[keep, None] - extent[None, :]
        out["trunk_lower_mm"] = float(gaps.min())
    return out
