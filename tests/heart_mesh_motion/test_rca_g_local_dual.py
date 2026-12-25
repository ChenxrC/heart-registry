"""Synthetic two-view tests. No data files or saved geometry."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools import rca_g_local_dual as dual


def views(x):
    # The y coordinate is pure depth in the first orthographic view.
    return [255.5 + 7.0 * x[:, [0, 2]], 255.5 + 7.0 * x[:, [1, 2]]]


@pytest.fixture
def phantom():
    z = np.linspace(-23, 23, 101)
    curve = np.column_stack([z * 0, z * 0, z])
    truth = curve.copy()
    truth[:, :2] = np.cos(np.pi * z[:, None] / 23.0) * [1.25, 1.5]
    roots = [10, 50, 90]
    # No root annotations or branch directions in either contour. Also skip
    # the exact sampled points at the known simulated takeoff positions.
    obs = [[q] for q in views(np.delete(truth, roots, axis=0))]
    return curve, obs, roots, truth[roots]


def test_shared_deformation_improves_unlabelled_takeoffs_in_both_views(phantom):
    x, obs, roots, known = phantom
    first, _ = dual.single.fit(x, lambda points: views(points)[0], obs[0])
    np.testing.assert_allclose(first[:, 1], 0.0, atol=1.0e-6)
    local, info = dual.fit_pair(x, views, obs)
    rigid, control = dual.fit_pair(x, views, obs, "rigid")
    assert info["converged"] and control["converged"]
    assert not info["at_bound"] and info["status"] == "ok"
    np.testing.assert_allclose(control["length_change_pct"], 0.0, atol=1.0e-8)
    assert np.all(np.abs(local[roots, 1] - known[:, 1]) < np.abs(known[:, 1]))
    for project_id in range(2):

        def errors(points):
            delta = views(points[roots])[project_id] - views(known)[project_id]
            return np.linalg.norm(delta, axis=1)

        assert np.all(errors(local) < errors(x))
        assert np.all(errors(local) < errors(rigid))
    assert np.all(x[:, :2] == 0)
    assert all(np.isscalar(v) for v in info.values())
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("mode", ["local", "rigid"])
def test_order_invariant_and_same_weight_as_single_for_duplicate_view(phantom, mode):
    x, obs, *_ = phantom
    primary, _ = dual.fit_pair(x, views, obs, mode)
    reverse, _ = dual.fit_pair(x, lambda p: views(p)[::-1], obs[::-1], mode)
    np.testing.assert_allclose(reverse, primary, atol=1.0e-7)
    duplicate, _ = dual.fit_pair(x, lambda p: [views(p)[0]] * 2, [obs[0]] * 2, mode)
    only, _ = dual.single.fit(x, lambda p: views(p)[0], obs[0], mode)
    np.testing.assert_allclose(duplicate, only, atol=1.0e-7)


@pytest.mark.parametrize("mode", ["local", "rigid"])
def test_shared_gradient(phantom, mode):
    x, obs, *_ = phantom
    limits, _, cost = dual._objective(x, views, obs, mode)
    rng = np.random.default_rng(52)
    z = rng.uniform(-0.2, 0.2, size=limits.shape)
    d = rng.normal(size=z.shape)
    _, grad = cost(z)
    eps = 1.0e-6
    numerical = (cost(z + eps * d)[0] - cost(z - eps * d)[0]) / (2 * eps)
    np.testing.assert_allclose(grad @ d, numerical, atol=1.0e-5)


def test_invalid_model_or_missing_view_does_not_silently_use_one_view(phantom):
    x, obs, *_ = phantom
    for fn, target, mode in [
        (views, obs, "shift"),
        (views, obs[:1], "local"),
        (views, [obs[0], []], "rigid"),
        (lambda p: views(p)[:1], obs, "local"),
        (lambda p: [views(p)[0], np.zeros((len(p), 2))], obs, "local"),
    ]:
        unchanged, info = dual.fit_pair(x, fn, target, mode)
        assert info["status"] == "invalid_input" and not info["converged"]
        np.testing.assert_array_equal(unchanged, x)


@pytest.mark.parametrize(
    "success,reason", [(False, "not_converged"), (True, "rejected")]
)
def test_failure_or_oversized_shift_keeps_reference(
    phantom, monkeypatch, success, reason
):
    x, obs, *_ = phantom

    def fake(cost, z, **kwargs):
        z[:3] = 5.0
        return SimpleNamespace(x=z, fun=0.0, success=success)

    monkeypatch.setattr(dual, "minimize", fake)
    unchanged, info = dual.fit_pair(x, views, obs)
    assert info["at_bound"] and not info["converged"] and info["status"] == reason
    np.testing.assert_array_equal(unchanged, x)
