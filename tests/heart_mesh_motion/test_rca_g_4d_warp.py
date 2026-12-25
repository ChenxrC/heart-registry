"""Synthetic tests for CTA transport. No subject images or files."""

import json
import numpy as np
import pytest

from tools import rca_g_4d_warp as warp


PITCH = np.array([1.2, 0.95, 0.8])
SHAPE = (60, 80, 88)
CENTER = (np.array(SHAPE) - 1) * PITCH / 2


def _phantom(shift=(0, 0, 0), scale=1.0):
    axes = np.ogrid[tuple(slice(0, n) for n in SHAPE)]
    z, y, x = [
        (a * h - d - c) / scale
        for a, h, d, c in zip(axes, PITCH, shift, CENTER, strict=True)
    ]
    labels = np.zeros(SHAPE, dtype=np.uint8)
    labels[(z / 16) ** 2 + (y / 21) ** 2 + (x / 18) ** 2 < 1] = 1
    labels[(z - 3) ** 2 + (y + 5) ** 2 + (x - 6) ** 2 < 8**2] = 2
    labels[(z + 7) ** 2 + (y - 6) ** 2 + (x + 7) ** 2 < 5**2] = 3
    return np.array([-95, 85, 495, 370], dtype=np.int16)[labels], labels


@pytest.mark.parametrize(
    "shift,scale", [([3.6, -5.7, 3.2], 1.0), ([2.1, -2.35, 1.61], 1.14)]
)
def test_zyx_forward_points_anisotropic_pitch_and_pullback(shift, scale):
    before, labels = _phantom()
    moving, targets = _phantom(shift, scale)
    for a in before, labels, moving, targets:
        a.setflags(write=False)
    delta, qc = warp.register(before, moving, labels, targets, PITCH)
    anchors = np.array([[0.0, 0.0, 0.0], [3, -5, 6], [-7, 6, -7], [9, -9, 11]])
    expected = np.asarray(shift) + (scale - 1.0) * anchors
    actual = delta(CENTER + anchors)
    assert np.max(np.linalg.norm(actual - expected, axis=1)) < 1.8
    assert qc["fold_fraction"] == 0 and qc["jacobian_min"] > 0
    assert qc["mean_dice_after"] > 0.88
    assert qc["mean_dice_before"] < qc["mean_dice_after"]
    assert qc["dice_after"][3:] == [None] * 4
    assert qc["hu_mae_after"] < qc["hu_mae_before"] / 3
    json.dumps(qc, allow_nan=False)
    with pytest.raises(ValueError, match="outside"):
        delta(np.full((1, 3), -100.0))
    with pytest.raises(ValueError, match="finite"):
        delta(np.full((1, 3), np.nan))


def test_identical_phases_do_not_move():
    image, mask = _phantom()
    delta, qc = warp.register(image, image, mask, mask, PITCH)
    np.testing.assert_allclose(delta(CENTER[None]), 0, atol=1.0e-7)
    assert qc["mean_dice_after"] == qc["mean_dice_before"] == 1
    assert qc["jacobian_min"] == qc["jacobian_max"] == 1
    assert qc["hu_mae_before"] == qc["hu_mae_after"] == 0


def test_jacobian_uses_physical_pitch_and_detects_reflection():
    basis = np.indices((8, 10, 13), dtype=float).transpose(1, 2, 3, 0) * PITCH
    matrix = np.array([[1.2, 0.15, 0.18], [0, 0.9, 0.15], [0.2, 0.2, -0.75]])
    field = basis @ (matrix - np.eye(3)).T + [2.0, 3.0, 7.0]
    assert np.linalg.det(matrix) < 0
    np.testing.assert_allclose(
        warp._jacobian(field, PITCH), np.linalg.det(matrix), atol=1.0e-6
    )


def test_input_checks():
    img, mask = _phantom()
    with pytest.raises(ValueError, match="pitch"):
        warp.register(img, img, mask, mask, [1, 1, 0])
    with pytest.raises(ValueError, match="3D grid"):
        warp.register(img, img[:-1], mask, mask, PITCH)
    with pytest.raises(ValueError, match="label"):
        warp.register(img, img, mask, mask * 9, PITCH)
    with pytest.raises(ValueError, match="No cardiac"):
        warp.register(img, img, mask * 0, mask * 0, PITCH)


def test_folds_are_never_returned(monkeypatch):
    img, mask = _phantom()

    def reverse(fixed, target, spacing):
        field = np.zeros(fixed.shape + (3,), dtype=np.float32)
        field[..., 0] = (
            fixed.shape[0] - 1 - 2 * np.arange(fixed.shape[0])[:, None, None]
        ) * spacing[0]
        return field, [1]

    monkeypatch.setattr(warp, "_pyramid", reverse)
    with pytest.raises(ArithmeticError, match="folds"):
        warp.register(img, img, mask, mask, PITCH)


def test_bernstein_matches_direct_determinants():
    rng = np.random.default_rng(713)
    A, B = rng.normal(size=(2, 9, 3, 3))
    weights = rng.dirichlet(np.ones(3), size=37)
    coeff = warp._bernstein_coefficients(A, B)
    actual = warp._basis(*weights.T) @ coeff
    expected = np.stack(
        [np.linalg.det(a * A + b * B + c * np.eye(3)) for a, b, c in weights]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert np.all((coeff.min(axis=0) <= actual) & (actual <= coeff.max(axis=0)))


def test_mixed_positive_affine_on_anisotropic_grid():
    _, mask = _phantom()
    qc = warp.mixed_jacobians(
        lambda p: 0.2 * p + [3, 2, 1], lambda p: -0.3 * p + [5, -5, 0], mask, PITCH
    )
    assert qc["num_weights"] == 66
    assert qc["simplex_certified"] and qc["fold_fraction"] == 0
    assert qc["worst_weights"] == [0, 1]
    assert qc["jacobian_min"] == pytest.approx(0.7**3)
    assert qc["bernstein_max"] == pytest.approx(1.2**3)
    json.dumps(qc, allow_nan=False)


def test_mixed_fold_despite_positive_endpoints():
    # Both det diag(-2,-.5,1) and det I are +1. At the midpoint det = -1/8.
    _, mask = _phantom()
    qc = warp.mixed_jacobians(
        lambda p: p * [-3, -1.5, 0], lambda p: 0 * p, mask > 0, PITCH
    )
    assert not qc["simplex_certified"]
    assert qc["jacobian_min"] == pytest.approx(-0.125)
    assert qc["fold_fraction"] == 1
    assert qc["worst_weights"][0] == 0.5
