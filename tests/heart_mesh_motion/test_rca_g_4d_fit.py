"""Synthetic geometry only. No G volumes, annotations or detector files needed."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from tools import rca_g_4d_fit as joint


def cameras(x):
    a = Rotation.from_euler("y", 52, degrees=True).apply(x)
    return [256.0 + 3700 * p[:, :2] / (800 + p[:, 2:]) for p in (x, a)]


def scene():
    u = np.linspace(-1.0, 1.0, 63)
    x = np.c_[21 * u, 12 * np.cos(u * 3.0), 8 * np.sin(u * 2.0)]
    modes = np.array([x * [0.03, -0.02, 0.01], x * [-0.03, 0.07, -0.01]])
    return x, modes


def test_convex_mixture_and_zero_mean_local():
    x, modes = scene()
    basis = joint.shape_basis(x)
    rng = np.random.default_rng(15)
    for _ in range(30):
        z = rng.normal(size=20) * 4
        y, w, local, back = joint.shape(z, x, modes, basis)
        assert np.min(w) >= 0 and w.sum() <= 1 + 1.0e-12
        np.testing.assert_allclose(local.mean(0), 0, atol=1.0e-12)
        np.testing.assert_allclose(
            y.mean(0), (x + w[0] * modes[0] + w[1] * modes[1]).mean(0) + z[2:5]
        )
        np.testing.assert_allclose(back(np.ones_like(y))[2:5], len(x))


def test_clock_sign():
    x, modes = scene()
    tr = joint.Trajectory(
        x, modes, cameras, [12.0, 13.0], np.zeros((2, 20)), np.zeros(6), -0.125, {}
    )
    # At S2 frame 12 the S3 coordinate is 18.875.
    assert tr.time((12, 19), 0) == pytest.approx(tr.time((12, 19), 1) - 0.125)
    np.testing.assert_allclose(tr.project(x), cameras(x))


def test_reject_incomplete_views_or_held_forks():
    x, modes = scene()
    keys = [(12, 19), (13, 20)]
    items = {(k, v): (cameras(x)[v], None) for k in keys for v in range(2)}
    with pytest.raises(ValueError, match="training split"):
        joint.solve(x, modes, cameras, items, {(14, 21): np.zeros((2, 2, 2))})
    items.pop((keys[0], 0))
    with pytest.raises(ValueError, match="training split"):
        joint.solve(x, modes, cameras, items, {})


def test_joint_gradient_and_frozen_one_sided_prediction():
    x, modes = scene()
    keys = [(12, 19), (13, 20), (15, 22)]
    shifts = [
        np.array([0.2, -1.7, 0.2]),
        np.array([1.0, 0.5, -0.4]),
        np.array([0.4, 1.8, 0.1]),
    ]
    items = {
        (k, v): (cameras(x + s)[v], None)
        for k, s in zip(keys, shifts)
        for v in range(2)
    }
    marks = {
        k: np.stack([items[k, v][0][[17, 40]] for v in range(2)], axis=1) for k in keys
    }
    with threadpool_limits(limits=1):
        a = joint.solve(x, modes, cameras, items, marks, check=True)
        for k, v in items:
            pred = a.project(a.at(a.time(k, v))[0])[v]
            assert (
                joint.fit.score(pred, items[k, v][0])["mean"]
                < joint.fit.score(cameras(x)[v], items[k, v][0])["mean"]
            )
        source = {
            ((t, t + 7), 0): (cameras(x + [0.1, 1.0, 0.2])[0], None) for t in (16, 17)
        }
        b = joint.solve(x, modes, cameras, source, {}, frozen=a)
    np.testing.assert_array_equal(b.pose, a.pose)
    assert b.lag == a.lag
