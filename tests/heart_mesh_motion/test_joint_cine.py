import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import joint_cine as jc
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps


def example():
    cameras = [
        CameraData(
            [0, 0, -100],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 150],
            [128, 128],
            [0.45, 0.35],
            (256, 256),
            {},
        ),
        CameraData(
            [-100, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 0],
            [100, 0, 0],
            [128, 128],
            [0.35, 0.45],
            (256, 256),
            {},
        ),
    ]
    x = np.linspace(-8, 8, 101)
    base = np.column_stack([x, x * 0.65, 2 * np.sin(x * 0.3)])
    truth = base[None, :, :] + np.arange(5)[:, None, None] * np.array([0.2, -0.3, 1.5])
    xy = np.array([[project_lps(p, c)[0] for p in truth] for c in cameras])
    return cameras, base, truth, xy


def test_two_views_recover_unobserved_normal_motion():
    cams, base, truth, xy = example()
    fit = jc.solve_window(cams, xy, base, [{}] * 5, prior=0)
    np.testing.assert_allclose(fit, truth, atol=1e-7)
    np.testing.assert_allclose(np.ptp(fit @ cams[0].n_lps, axis=0), 6.0, atol=1e-7)
    swapped = jc.solve_window(cams[::-1], xy[::-1], base, [{}] * 5, prior=0)
    np.testing.assert_allclose(fit, swapped, atol=1e-7)


def test_degenerate_or_incomplete_input_is_rejected():
    cams, base, truth, xy = example()
    with pytest.raises(ValueError, match="angular"):
        jc.solve_window([cams[0]] * 2, xy[[0, 0]], base, [{}] * 5)
    with pytest.raises(ValueError, match="inputs"):
        jc.solve_window(cams, xy, base, [{}] * 4)
    xy[1, 2, 1, 0] = np.nan
    with pytest.raises(ValueError, match="inputs"):
        jc.solve_window(cams, xy, base, [{}] * 5)


def test_contact_requires_both_sides_and_consistent_geometry():
    cams, _, _, xy = example()
    curves = xy[:, 0]
    assert jc.screen_contact(cams, curves, curves[:, 45], True)["used"]
    assert not jc.screen_contact(cams, curves, curves[:, 45], False)["used"]
    assert not jc.screen_contact(cams, curves, [None, curves[1, 45]], True)["used"]
    wrong = np.array([curves[0, 10], curves[1, 90]])
    assert not jc.screen_contact(cams, curves, wrong, True)["used"]
    error = curves[:, 50].copy()
    error[1, 0] += 60
    assert jc.screen_contact(cams, curves, error, True)["reason"] == "ray_gap"


def test_clock_monotone_no_extrapolation_and_independent_check_not_fit():
    t = np.arange(9)
    a = np.sin(t * np.pi / 4)
    b = np.sin((t + 0.33 * np.sin(t * np.pi / 8)) * np.pi / 4)
    u, row = jc.time_map(a, b, a, b)
    assert row["warped_r"] > row["fixed_r"]
    assert u[0] == 0 and u[-1] == t[-1]
    assert np.all(np.abs(np.diff(u) - 1) < 0.450001)
    assert row["max_shift_frames"] <= 0.651
    v, _ = jc.time_map(a, b, np.cos(t), -a)
    np.testing.assert_allclose(u, v)
    identity, _ = jc.time_map(a, a, a, a)
    np.testing.assert_allclose(identity, t, atol=1e-6)
    with pytest.raises(ValueError, match="varying"):
        jc.time_map(a, np.zeros_like(a), a, b)


def test_observed_trace_order_is_checked():
    _, _, _, xy = example()
    tr = xy[0, 0]
    assert jc.ordered_xy(tr, tr).shape == tr.shape
    with pytest.raises(ValueError, match="reversed"):
        jc.ordered_xy(tr, tr[::-1])
