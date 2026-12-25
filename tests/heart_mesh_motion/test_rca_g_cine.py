"""Synthetic invariants for G registration. No network or clinical data."""

import numpy as np
import pytest
from tools import rca_g_cine_fit as fit


def test_pair_gradient_and_symmetry():
    rng = np.random.default_rng(10)
    p = rng.normal(size=(2, 12, 2)) * 3
    roots = rng.normal(size=(2, 2, 2))
    loss, gradient = fit.root_loss(p, roots)
    assert loss == pytest.approx(fit.root_loss(p[::-1], roots[:, ::-1])[0])
    h = 1.0e-5
    for _ in range(4):
        direction = rng.normal(size=p.shape)
        fd = (
            fit.root_loss(p + h * direction, roots)[0]
            - fit.root_loss(p - h * direction, roots)[0]
        ) / (2 * h)
        assert fd == pytest.approx((gradient * direction).sum(), abs=1.0e-8)


def test_shared_abscissa_for_roots():
    p = np.array([[[0.0, 0.0], [10.0, 0.0]], [[7.0, 0.0], [7.0, 5.0]]])
    assert fit.root_loss(p, np.array([[[2.0, 0.0], [7.0, 1.0]]]))[0] == 0
    assert fit.root_loss(p, np.array([[[2.0, 0.0], [7.0, 4.0]]]))[0] > 0
    np.testing.assert_allclose(
        fit.root_transfer(p, np.array([[[2.0, 0.0], [7.0, 1.0]]]), 0), [0.0]
    )


def test_detector_pixel_conversion_and_symmetric_metric():
    points = np.array([[5.0, 120.0], [130.0, 20.0], [226.0, 195.0]])
    np.testing.assert_allclose(
        fit.preview(fit.proj.native(points)), points, atol=1.0e-10
    )
    a = np.array([[110.0, 200.0], [280.0, 200.0]])
    b = a + [0.0, 4.0]
    result = fit.score(a, b)
    assert result["mean"] == pytest.approx(4)
    assert result["p95"] == pytest.approx(4)
    assert result["visible"] == 1


def test_interpolation_passes_knots_and_rejects_extrapolation():
    t = [12, 13, 15]
    y = np.array([[0.0, 5.0], [2.0, 4.0], [3.0, 1.0]])
    out = fit.interpolate(t, y, [12, 13, 14, 15])
    np.testing.assert_allclose(out[[0, 1, 3]], y)
    assert 2 < out[2, 0] < 3
    with pytest.raises(ValueError):
        fit.interpolate(t, y, 15.1)
    with pytest.raises(ValueError):
        fit.interpolate([12, 15, 13], y, 13)


def test_motion_rejects_held_data():
    with pytest.raises(ValueError, match="No held-out marks"):
        fit.solve(None, None, {(12, 19): [None]}, {(13, 20): None}, (0,))
    with pytest.raises(ValueError, match="selected view"):
        fit.solve(None, None, {(12, 19): [None, None]}, {}, (0,))
