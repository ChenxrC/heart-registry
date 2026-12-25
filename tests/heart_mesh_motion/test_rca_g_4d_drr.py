"""Checks use synthetic points and known cameras only."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.spatial.transform import Rotation

from tools import rca_g_4d_drr as drr


_CAM = [np.eye(3), Rotation.from_euler("xy", [-15, 25], degrees=True).as_matrix()]
_PP = np.array([257.5, 251.7])
_FOCAL = np.array([3920.0, 4030.0])
_SOD = 800.0
_SHIFT = np.array([-2.5, 1.5, 8.5])


def cameras(x):
    points = [x @ r.T + _SHIFT for r in _CAM]
    return [_PP + _FOCAL * p[:, :2] / (_SOD + p[:, 2:]) for p in points]


def samples():
    t = np.linspace(-1.0, 1.0, 77)
    return np.c_[18 * t, 10 * np.cos(3 * t), 7 * np.sin(2 * t)]


@pytest.mark.parametrize("v", [0, 1])
def test_direct_attenuation_agrees_with_independent_ray_quadrature(v):
    """Test both near and off axis. Pixel centres respect offset and crop scale."""
    x = samples()
    xy = cameras(x)[v]
    drr_image = drr.build(x, cameras, v, None, xy).render(x)
    ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
    sigma = drr._SIGMA
    weights = 0.5 * (np.r_[0.0, ds] + np.r_[ds, 0.0]) / (2 * np.pi * sigma**2)
    centres = x @ _CAM[v].T + _SHIFT
    centres[:, 2] += _SOD
    assert drr_image.shape == (240, 240)
    assert np.min(drr_image) >= 0
    assert np.max(drr_image) < 1
    for k in [0, 26, 55, 74]:
        i, j = np.floor((xy[k] - 61.5) / 388 * 240).astype(int)
        q = 61.5 + (np.array([i, j]) + 0.5) / 240 * 388
        direction = np.r_[(q - _PP) / _FOCAL, 1.0]

        def field(z):
            r2 = np.sum((centres - z * direction) ** 2, axis=1)
            return weights @ np.exp(-0.5 * r2 / sigma**2)

        # Explicit panels force sampling the narrow vessel on a long ray.
        tau = quad(field, 0, 1080, points=np.arange(750, 850, 5))[0]
        expected = -np.expm1(-tau * np.linalg.norm(direction))
        # Analytic implementation tapers only the tails from 4 to 5 sigma.
        assert drr_image[j, i] == pytest.approx(expected, abs=3e-5)


@pytest.mark.parametrize("v", [0, 1])
def test_cost_gradient_with_probability_map_and_three_exposure_samples(v):
    rng = np.random.default_rng(17)
    x = samples()
    observed = cameras(x + np.array([0.72, 1.37, -0.4]))[v]
    loss = drr.build(x, cameras, v, rng.random((240, 240)), observed)
    for z, func in [
        (x, loss),
        (np.stack([x, x + [0.8, 0.63, 0.0], x + [1.1, 0.73, 0.02]]), loss.exposed),
    ]:
        val, g = func(z)
        assert 0 < val < 1
        assert z.shape == g.shape
        assert np.linalg.norm(g) > 1e-5
        for _ in range(2):
            direction = rng.normal(size=z.shape)
            h = 1e-5
            finite_diff = (func(z + h * direction)[0] - func(z - h * direction)[0]) / (
                2 * h
            )
            assert finite_diff == pytest.approx(np.sum(g * direction), abs=2e-8)


def test_reference_alignment_exposure_normalization_and_rejection():
    x = samples()
    observed = cameras(x)[0]
    loss = drr.build(x, cameras, 0, None, observed)
    value, grad = loss(x)
    assert value < loss(x + [2, 0, 0])[0]
    value2, grad2 = loss.exposed(np.stack([x, x, x]))
    assert value == pytest.approx(value2)
    np.testing.assert_allclose(grad2.sum(0), grad, atol=1e-12)
    with pytest.raises(ValueError):
        drr.build(x, cameras, 0, np.zeros((240, 240)), observed)
    with pytest.raises(ValueError):
        drr.build(x, cameras, 0, np.zeros((512, 512)), observed)
    with pytest.raises(ValueError):
        drr.build(x, cameras, 3, None, observed)
    with pytest.raises(ValueError):
        loss(x[:-1])
    with pytest.raises(ValueError):
        loss(x + [0, 0, -700])


def test_gate_rejects_unrelated_bright_foreground_and_tapers_endpoints():
    obs = np.array([[155.0, 255.5], [355.0, 255.5]])
    target, confidence = drr._target(np.ones((240, 240)), obs)
    assert target[120, 120] > 0.99
    assert target[185, 120] < 1e-7
    assert confidence[120, 120] == 1
    assert confidence[120, 20] < 1e-7


def test_crop_boundaries_do_not_wrap_to_opposite_detector_edge():
    x = samples() + [-34, 0, 0]
    loss = drr.build(x, cameras, 0, None, cameras(x)[0])
    image = loss.render(x)
    assert image[:, :10].max() > 0.1
    assert image[:, -10:].max() == 0
