"""Numerical checks for asynchronous morphology transfer and soft XA links."""

import numpy as np
import pytest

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
    )


def test_detector_jacobian_includes_depth():
    c = camera()
    x = np.array([[12.0, 7.0, -13.0], [1.0, -5.0, 8.0]])
    j = fm.detector_jacobian(x, c)
    for k, d in enumerate(np.eye(3) * 1e-4):
        finite = (project_lps(x + d, c)[0] - project_lps(x - d, c)[0]) / 2e-4
        np.testing.assert_allclose(j[:, :, k], finite, rtol=1e-7, atol=1e-8)


def test_support_is_perspective_correct():
    v = np.array([[-7.0, -7.0, -10.0], [0.0, 6.0, 20.0], [9.0, -7.0, 0.0]])
    c = camera()
    f = np.array([[0, 1, 2]])
    y = np.arange(100, 145, 5)
    M = fm.arc_support(v, f, c, y)
    projected = project_lps(M @ v, c)[0]
    np.testing.assert_allclose(projected[:, 1], y)
    np.testing.assert_allclose(M.sum(axis=1), 1.0)
    assert np.all(M.toarray()[:, 2] == 0.0)
    with pytest.raises(ValueError, match="outside"):
        fm.arc_support(v, f, c, [12])


def test_s7_permutation_does_not_pair_exposure_times():
    rng = np.random.default_rng(83)
    samples = rng.normal(size=(7, 80, 3)) + np.arange(7)[:, None, None] * [1.0, 0.5, 0.2]

    def covariance(x):
        ref, basis, fraction = fm.motion_prior(x)
        assert fraction[: len(basis)].sum() >= 0.95
        vectors = basis.reshape(len(basis), -1)
        return ref, vectors.T @ vectors

    a, U = covariance(samples)
    b, V = covariance(samples[[4, 5, 2, 1, 6, 0, 3]])
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(U, V, atol=1e-11)
    with pytest.raises(ValueError, match="motion"):
        fm.motion_prior(np.ones_like(samples))


def test_unobserved_frame_and_robust_weight():
    a = np.ones((10, 1))
    y = np.repeat(np.linspace(-3.0, 3.0, 7)[:, None], 10, axis=1)
    y[3] = np.nan
    y[6, -1] = -1000.0
    coef = fm.solve(a, y, np.ones(10), prior=0.03)
    assert np.all(np.isfinite(coef)) and np.all(np.diff(coef[:, 0]) > 0.0)
    assert abs(coef[3, 0]) < 0.15
    np.testing.assert_allclose(np.delete(coef, 3, axis=0).mean(0), 0.0, atol=1e-8)
    with pytest.raises(ValueError):
        fm.solve(a, y, np.zeros(10))
    with pytest.raises(ValueError):
        fm.solve(a, y * float("nan"), np.ones(10))


def test_mesh_interpolation_no_endpoint_jump():
    x = np.array([0.0, 1.0, 4.0, 1.0, 2.0, 1.0, -1.0])[:, None, None] * np.ones((1, 3, 3))
    spline, d = fm.smooth_spline(x)
    np.testing.assert_allclose(d[[0, -1]], 0.0)
    np.testing.assert_allclose(spline(np.arange(7)), x)
    for t in range(6):
        sample = spline(np.linspace(t, t + 1, 17))
        assert np.all(sample >= np.minimum(x[t], x[t + 1]) - 1e-10)
        assert np.all(sample <= np.maximum(x[t], x[t + 1]) + 1e-10)
