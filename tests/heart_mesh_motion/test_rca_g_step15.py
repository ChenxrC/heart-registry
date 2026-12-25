"""Non-patient regressions for the step 14.750 diagnostics."""

import numpy as np
import pytest
from tools import rca_g_step15_geometry as geo, rca_g_4d_fit as model


def cameras():
    left = np.array([[180.0, 0, 0, 0], [0, 180, 0, 0], [0, 0, 1.0, 1.0]])
    right = left.copy()
    right[0, -1] = -23
    return left, right


def test_projection_recovered_on_unseen_positions():
    rng = np.random.default_rng(12)
    p = rng.uniform(-0.25, 0.25, (150, 3))
    for cam in cameras():
        xy = geo.project(cam, p)
        fit = geo.projection_matrix(p[:100], xy[:100])
        np.testing.assert_allclose(geo.project(fit, p[100:]), xy[100:], atol=1e-7)


def test_missing_intersections_are_not_zero_votes():
    left, right = cameras()
    t = np.linspace(-0.2, 0.2, 21)
    x = np.c_[t * t, t, t * 0]
    a, b = geo.project(left, x), geo.project(right, x)
    all_ok = geo.direction(left, right, a, b, x)
    assert all_ok["valid"] == 21 and all_ok["median_mm"] == 0.0
    cropped = geo.direction(left, right, a, b[2:-2], x)
    assert cropped["valid"] == 17 and cropped["n"] == 21
    missing = geo.direction(left, right, a, b + [0.0, 100.0], x)
    assert missing["valid"] == 0 and missing["median_mm"] is None


def test_negative_depth_is_rejected():
    left, right = cameras()
    a = np.c_[np.arange(5), np.arange(5)]
    result = geo.direction(left, right, a, a + [23, 0], np.eye(3))
    assert result["valid"] == 0
    assert result["nonpositive_or_invalid_depth_intersections"] > 0


@pytest.mark.parametrize("w", [0.0, 0.3, 1.0])
def test_displacement_ablation_retains_strain_gradient(w):
    rng = np.random.default_rng(114)
    x = rng.normal(size=(13, 3)).cumsum(axis=0)
    y = x * 1.04 + [7.0, 2.0, 0.0]
    d = rng.normal(size=x.shape)

    def obj(y):
        return model.penalty(y, x, None, displacement_weight=w)

    v, g = obj(y)
    assert v > 0
    fd = (obj(y + 1e-6 * d)[0] - obj(y - 1e-6 * d)[0]) / 2e-6
    np.testing.assert_allclose(fd, np.sum(d * g), atol=1e-6)
    if w == 0:
        np.testing.assert_allclose(g.sum(0), 0, atol=1e-9)
        np.testing.assert_allclose(obj(x + [10, 2, 0])[0], 0, atol=1e-10)
