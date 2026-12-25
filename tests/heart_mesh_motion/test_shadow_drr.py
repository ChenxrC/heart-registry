"""Numerical guarantees of the local S7 model, without a CUDA device or patient data."""

from types import SimpleNamespace
import numpy as np
import pytest
from ctdr_pipeline.heart_mesh_motion import shadow_drr as sd


def test_native_direction_and_no_depth_component():
    c = SimpleNamespace(u_lps=[-1.0, 0.0, 0.0], v_lps=[0.0, 0.0, -1.0])
    b = sd.basis(c)
    p = np.array([0.0, 3.0, 9.0])
    xyz = np.array([p, p + [60, 20, 0], p + [0, 0, -60], p])
    move = sd.factors(xyz, np.array([1.0, 1.0, 1.0, 0.0]), p, b, [2.0, -1.0, 3.0, 0.5])
    np.testing.assert_allclose(move, [[2, 0, 1], [5, 0, 1], [2, 0, 0.5], [0, 0, 0]])


def test_jacobian_matches_numeric_world_difference():
    # Weight affine in LPS, oblique camera. Use the actual backward map.
    b = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, -1.0]])
    p = np.array([3.0, 8.0, -4.0])
    x = p + [12.0, 1.0, 4.0]
    q = np.array([2.0, -10.0, 1.0, 2.0])
    g = np.array([0.012, -0.003, 0.007])

    def inverse(y):
        w = 0.5 + (y - x) @ g
        return y - sd.factors(y[None], np.array([w]), p, b, q)[0]

    j = np.stack([(inverse(x + d) - inverse(x - d)) / 0.002 for d in 0.001 * np.eye(3)])
    stats = sd.checks((((x - p) @ b.T / 60)[None], np.array([0.5]), (g @ b.T)[None]), q)
    assert stats["sampled_det_min"] == pytest.approx(np.linalg.det(j), abs=1e-8)


def test_active_volume_and_edges():
    w = np.zeros((13, 16, 20), dtype="f4")
    w[2:11, 3:12, 2:18] = 1
    args = (
        (np.diag([1.0, 1.0, -1.0]), np.zeros(3)),
        np.zeros(3),
        np.eye(3)[:2],
        [np.zeros(4)],
    )
    assert sd.full_checks(w, *args) == [
        dict(sampled_det_min=1.0, sampled_det_max=1.0, sampled_peak_mm=0.0)
    ]
    w[0, 0, 0] = 1
    with pytest.raises(ValueError):
        sd.full_checks(w, *args)


def test_masked_motion_cannot_see_held_rows():
    y, x = np.indices((512, 512))
    a = np.random.default_rng(12).normal(size=(512, 512)).astype("f4")
    train, held = sd.split(20.0 * ((x - 240) ** 2 + (y - 355) ** 2 < 90**2))
    assert not (train & held).any()
    b = a.copy()
    b[held] = 1e4
    np.testing.assert_array_equal(sd.high_motion(a, train), sd.high_motion(b, train))
    assert sd.gain(a, -a, train) == pytest.approx(sd.gain(b, -a, train))
    match = sd.motion_scores([a], [b], train)
    assert match["motion_rmse"] == 0 and match["ncc"] == pytest.approx(1.0)


def test_leave_one_out_and_nonperiodic_smoothing():
    params = np.arange(28, dtype=float).reshape(7, 4)
    np.testing.assert_allclose(sd.smooth(params), params, atol=1e-10)
    a = sd.omit(params, 3)
    params[3] = 1e6
    np.testing.assert_array_equal(a, sd.omit(params, 3))
    with pytest.raises(ValueError):
        sd.omit(params, 0)
    with pytest.raises(ValueError):
        sd.omit(params, 6)


def test_time_matrix_detects_swap_and_ignores_fit_pixels():
    from experiments.heart_mesh_dynamic.probes.shade_review import phase_matrix

    raw = np.random.default_rng(82).normal(size=(3, 64, 64)).astype("f4")
    sim = raw[[2, 0, 1]] - raw.mean(0)
    mask = np.indices((64, 64))[1] < 31
    sim[:, ~mask] = 1e8
    result = phase_matrix(raw, sim, mask)
    assert result["nearest_1based"] == [2, 3, 1]
    assert result["own_best_count"] == 0
    np.testing.assert_allclose(np.min(result["gray_rmse"], 1), 0, atol=1.0e-6)
