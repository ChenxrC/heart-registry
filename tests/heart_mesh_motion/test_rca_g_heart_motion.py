"""Deterministic synthetic checks of S3-clock transfer and 3D surface blending."""

import numpy as np
import pytest
from tools import rca_g_heart_motion as heart


def test_bounded_interpolation_at_observed_shapes():
    sequence = np.tile([45.0, 57.0, 69.0], 12)
    steps = np.arange(1, 36.25, 0.25)
    w = heart.weights(sequence, steps)
    np.testing.assert_allclose(w[::4], np.tile(np.eye(3), (12, 1)))
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert w.min() >= 0 and w.max() <= 1
    assert np.all(w[:, 0] * w[:, 2] == 0)


@pytest.mark.parametrize("bad", [[0, 1], [3, 2], [1, np.nan], [12, 12], [33, 39], []])
def test_invalid_time(bad):
    with pytest.raises(ValueError):
        heart.weights(np.full(36, 57), bad)


def test_robust_translation_ignores_local_error_and_does_not_repeat_phase():
    x = np.arange(0, 1.1, 0.1)
    ref = (
        np.stack([x, x**2, x**3], axis=-1)[:, None, :]
        * np.linspace(2, 7, 60)[None, :, None]
    )
    shift = x[:, None] * [1, -2, 3]
    observation = ref + shift[:, None]
    np.testing.assert_allclose(heart.common_shift(ref, observation), shift, atol=1.0e-9)
    observation[:, 1] += np.array([140.0, -300.0, 150.0])
    assert (
        np.max(np.linalg.norm(heart.common_shift(ref, observation) - shift, axis=1))
        < 0.05
    )


def test_temporal_regularization():
    ref = np.zeros((13, 10, 3))
    measured = ref.copy()
    measured[6, :, 1] = 2.5
    z = heart.common_shift(ref, measured)
    assert 0 < z[6, 1] < 2.5
    assert z[5, 1] > 0 and z[7, 1] > 0
    np.testing.assert_allclose(z, z[::-1], atol=1.0e-8)
    assert np.linalg.norm(np.diff(z, axis=0, n=2)) < np.linalg.norm(
        np.diff(measured[:, 0], axis=0, n=2)
    )


def test_modes_change_shape_and_keep_correspondence():
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    s = heart.Surface("x", v, f, np.stack([v * 0.1, -v * 0.1]))
    model = heart.Motion([s], np.eye(3), np.array([[0, 1, 0], [0, 2, 0], [0, 3, 0]]))
    metrics = heart.check(model)["x"]
    assert metrics["flips"] == 0 and metrics["correction"]["vertices"] == 0
    np.testing.assert_allclose(model.at(None)[0][0], v)
    for i, scale in enumerate([1.1, 1.0, 0.9]):
        q, faces = model.at(i)[0]
        np.testing.assert_allclose(q, v * scale + [0, i + 1, 0])
        np.testing.assert_array_equal(f, faces)


def test_slender_face_fix_changes_modes_only():
    v = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.01, 0.0]])
    mode = np.zeros((2, 3, 3))
    mode[1, 2, 1] = -0.2
    s = heart.Surface("narrow", v.copy(), np.array([[0, 1, 2]]), mode.copy())
    result = heart.stabilize(s, np.eye(3))
    assert result["vertices"] == 1
    np.testing.assert_array_equal(s.xyz, v)
    np.testing.assert_array_equal(s.modes[:, :2], mode[:, :2])
    assert s.shape([0, 0, 1])[2, 1] > 0
