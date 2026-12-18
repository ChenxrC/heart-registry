"""Synthetic checks, independent of access to the case data."""

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import attachment as at
from ctdr_pipeline.heart_mesh_motion import fused_motion as fm
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps


def camera():
    return CameraData(
        [0, 0, -130],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 144],
        [125.0, 127.0],
        [0.425, 0.356],
        (256, 256),
        {},
        True,
    )


def test_shared_pose_preserves_rotated_offset_not_original_camera():
    c = camera()
    pts = np.array([[1, 3, 7], [5, -4, 6], [0, 0, 8.0]])
    offset = np.array([1.0, -2.0, 0.5])
    T = at.matrix(np.array([5, 3, 6, 12, 4, -5]), pts.mean(0))
    x = at.move(pts, T) - T[:3, :3] @ offset
    c2 = at.transform_camera(c, T)
    assert not c2.geometry_accepted
    np.testing.assert_allclose(at.move(at.move(pts, T), np.linalg.inv(T)), pts, atol=1e-10)
    uv = project_lps(pts - offset, c)[0]
    np.testing.assert_allclose(project_lps(x, c2)[0], uv)
    assert np.linalg.norm(project_lps(x, c)[0] - uv) > 10


def test_signed_side_and_triangle_motion():
    pytest.importorskip("pyvista")
    v = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    x = np.array([[0.25, 0.25, -0.4], [0.25, 0.25, 0.1]])
    for faces in (f, f[:, ::-1]):
        surface = at.Surface(v, faces)
        d, n = surface.query(x)
        np.testing.assert_allclose(d, [0.4, -0.1])
        np.testing.assert_allclose(n, [[0, 0, -1]] * 2, atol=1e-10)
        target, idx, w = at.follow(surface, np.array([v, v + [3, 2, 1]]), x)
        np.testing.assert_allclose(target[1] - x, [[3.0, 2.0, 1.0]] * 2)
        np.testing.assert_allclose((v[idx] * w[:, :, None]).sum(1), [[0.25, 0.25, 0]] * 2)
    with pytest.raises(ValueError, match="closed"):
        at.Surface(v, f[:3])


def test_ordered_basis_reproduces_translation():
    b = at.basis(501, 22)
    np.testing.assert_allclose(b.sum(1), 1.0)
    assert b.min() >= 0 and b[0, 0] == b[-1, -1] == 1


class Plane:
    def __init__(self, z):
        self.z = z

    def query(self, x):
        return x[:, 2] - self.z, np.tile([0.0, 0.0, 1.0], (len(x), 1))


def test_path_maintains_observed_shape_while_correcting_depth():
    x = np.column_stack([np.linspace(-15, 15, 501), np.zeros((501, 2))])
    r = np.ones(501)
    views = [camera(), camera()]
    traces = [project_lps(x, c)[0] for c in views]
    y = at.optimize_path(x, r, Plane(0.2), views, np.zeros(3), 7.0, traces=traces, anchors=[45, 367])
    assert np.all(y[:, 2] > 1.2)
    assert np.all(np.diff(y[:, 0]) > 0)
    assert abs(np.linalg.norm(np.diff(y, axis=0), axis=1).sum() - 30.0) < 1.0
    with pytest.raises(ValueError):
        at.optimize_path(x, r[:-1], Plane(0.0), views, np.zeros(3), 7.0)


def test_subframe_clearance_moves_both_endpoints():
    x = np.zeros((2, 81, 3))
    x[:, :, 2] = 2.0
    queries = [(0, Plane(0.0)), (0.5, Plane(1.5)), (1, Plane(0.0))]

    def interp(y):
        return fm.smooth_spline(y)[0]

    y = at.refine_clearance(x, np.ones(81), queries, interp)
    assert np.all(y[:, :, 2] > 2.5)
    assert (x[:, :, 2] == 2).all()
    z = at.refine_clearance(x, np.ones(81), queries, interp, branch=True)
    np.testing.assert_array_equal(z[:, 0], x[:, 0])
    assert np.all(z[:, -1, 2] > 2.5)


def test_moving_takeoff_is_exact_at_fractional_indices():
    trunk = lambda t: np.column_stack([np.arange(12), np.full(12, t), np.zeros(12)])
    curves = np.array([[[4.0, 0.0, 0.0], [4.0, 1.0, 0.0]], [[7.0, 1.0, 0.0], [7.0, 2.0, 0.0]]])
    path = at.branch_interpolator(trunk, [4, 7], 0, curves)
    for t in np.linspace(0, 1, 25):
        points = path(t)
        np.testing.assert_allclose(points[0], [4 + 3 * t * t * (3 - 2 * t), t, 0.0])
        np.testing.assert_allclose(points[1] - points[0], [0.0, 1.0, 0.0])


def test_segment_clearance_distinguishes_nonlocal_branch_collision():
    u = np.arange(21, dtype=float)
    line = np.column_stack([u, np.zeros(len(u)), np.ones(len(u)) * 3])
    away = line + [0, 4, 0]
    r = np.full(len(u), 0.75)
    out = at.segment_bounds(line, r, Plane(0.0), away, r)
    assert out["shell_lower_mm"] == pytest.approx(1.75)
    assert out["trunk_lower_mm"] == pytest.approx(1.5)
    away[10, 1] = 0.0
    assert at.segment_bounds(line, r, Plane(0.0), away, r)["trunk_lower_mm"] < 0
    assert at.segment_bounds(line, r, Plane(2.5))["shell_lower_mm"] < 0
    with pytest.raises(ValueError, match="shorter"):
        at.segment_bounds(line[:3], r[:3], Plane(0.0), away, r)
