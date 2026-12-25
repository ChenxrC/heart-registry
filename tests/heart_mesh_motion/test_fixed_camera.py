"""CPU checks for fixed-camera study. No local case or graphics driver required."""

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf
from ctdr_pipeline.heart_mesh_motion import fixed_vessel as fv
from ctdr_pipeline.heart_mesh_motion import fused_motion as fm
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.radial_motion import fan
from ctdr_pipeline.heart_mesh_motion.ray_drr import pose, reference, rotation_jacobian


def camera():
    return CameraData(
        [0, 0, -100],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 100],
        [255.5, 255.5],
        [0.5, 0.5],
        (512, 512),
        {},
    )


def test_ordered_reconstruction_and_degenerate_view():
    c = camera()
    b = pose(c, np.zeros(3), [0, 0, 0, 0, 60, 0])
    x = np.zeros((101, 3))
    x[:, 1] = np.linspace(-21, 22, len(x))
    views = [project_lps(x, q)[0] for q in (c, b)]
    uv, mid, gap = fv.correspond([c, b], views, 41, len(x))
    np.testing.assert_allclose(x, mid, atol=1e-8)
    assert gap.max() < 1e-8 and np.min(np.diff(uv[:, :, -1], axis=1)) > 0
    with pytest.raises(ValueError, match="separation"):
        fv.correspond([c, c], views, 41)
    with pytest.raises(ValueError, match="path"):
        fv.resample(np.zeros((4, 2)), 17)


def test_background_translation_and_reflection_round_trip():
    x = np.array([[0.0, 22.0], [511.0, 355.0], [123.0, 223.0]])
    delta = np.array([-16, 3])
    fixed = fv.pixels(x - delta, True)
    np.testing.assert_allclose(fixed[0], [495, 19])
    np.testing.assert_allclose(fv.pixels(fixed, True) + delta, x)


def test_right_edge_when_reflected():
    v = np.array([[-7.0, -7.0, -10.0], [0.0, 6.0, 20.0], [9.0, -7.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    m = fm.arc_support(v, faces, camera(), [252, 255, 260], right=True)
    uv = project_lps(m @ v, camera())[0]
    np.testing.assert_allclose(uv[:, 1], [252, 255, 260])
    assert (uv[:, 0] > 255.5).all() and (m.toarray()[:, 0] == 0).all()


def test_open_arc_hole_farthest_and_depth():
    uv = np.array([[2.0, -1.0], [2.0, 1.0], [3.0, 1.0], [3.0, -1.0]])
    r, m = fan(
        uv,
        [[0, 1], [1, 2], [2, 3]],
        [0.0, 0.0],
        [[1.0, 0.0], [0.0, 1.0]],
        np.array([1.0, 1.0, 2.0, 4.0]),
    )
    assert r[0] == 3 and np.isnan(r[1])
    np.testing.assert_allclose(m.toarray()[0], [0, 0, 2 / 3, 1 / 3])


def test_mask_excludes_held_pixels_even_after_filtering():
    rng = np.random.default_rng(4)
    x, y, dr = rng.normal(size=(3, 64, 64)).astype("f4")
    use = np.ones_like(x, dtype=bool)
    use[12:27] = False
    metric = bf.MaskedNCC(x, use, 0.85, 4.0)
    score, g = metric.value_grad(y)
    assert not g[~use].any()
    y[~use] = 1e6
    assert metric.value_grad(y)[0] == score
    dh = 0.005
    finite = (metric.value_grad(y + dh * dr)[0] - metric.value_grad(y - dh * dr)[0]) / (2 * dh)
    assert np.isclose((g * dr).sum(), finite, atol=2e-5)


def test_reference_integrator_at_principal_ray():
    v = np.ones((31, 31, 31))
    val = reference(v, np.eye(3), np.full(3, 15.0), camera(), np.zeros(3), 1, 20, 90.5, 1.0)
    np.testing.assert_allclose(val, [[20]])


def test_rotation_chain_derivative():
    x = np.array([3.0, -4.0, 2.0])
    base = camera()
    pivot = np.array([1.0, 0.0, 2.0])

    def f(r):
        return pose(base, pivot, np.r_[np.zeros(3), r]).source_lps_mm

    for j in range(3):
        off = np.eye(3)[j] * 1e-4
        y = (f(x + off) - f(x - off)) / 2e-4
        np.testing.assert_allclose(
            y, np.cross(np.deg2rad(rotation_jacobian(x)[:, j]), f(x) - pivot), atol=1e-7
        )
