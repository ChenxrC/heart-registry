"""Synthetic checks of the separated basis, time derivatives, and repeated exposures."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from scipy.spatial.transform import Rotation
from tools import rca_g_decomp as d
from tools import rca_g_decomp_synthetic as synth
from tools import rca_g_decomp_run as run
from tools.rca_g_decomp_clock import ClockFit
from tools.rca_g_decomp_missing import remove_s3


def test_hidden_view_keeps_source_confidence_and_array_identity():
    line, image = object(), object()
    a = {0: (line, image, 0.5), 1: (None, image, 1.0)}
    b, c = remove_s3([(10, 15), (10, 16)], [a, a], {15})
    assert c is a
    assert b == {0: (line, image, 0.25)}
    assert b[0][2] / len(b) == c[0][2] / len(c)


def test_mode_orthogonality_and_knots():
    x, modes, *_ = synth.trajectory("mixed")
    m, b, q = d.components(x, modes)
    np.testing.assert_allclose(m.reshape(2, -1) @ q, 0, atol=1e-9)
    np.testing.assert_allclose(
        b.reshape(len(b), -1) @ np.column_stack([q, m.reshape(2, -1).T]), 0, atol=1e-9
    )
    values, grad = d.interpolate(np.array([-1.0, 0.0, 1.0]), m)
    np.testing.assert_allclose(
        values, np.stack([m[0], np.zeros_like(x), m[1]]), atol=1e-10
    )
    np.testing.assert_allclose(grad[1], (m[1] - m[0]) * 0.5)


def test_no_rigid_component_survives():
    x = synth.reference()
    modes = np.stack(
        [
            Rotation.from_rotvec([0.06, -0.08, i]).apply(x) + [2, -1, 4] - x
            for i in (0.02, 0.11)
        ]
    )
    m, *_ = d.components(x, modes)
    np.testing.assert_allclose(m, 0, atol=1e-9)


@pytest.mark.parametrize("fractional", [False, True])
def test_gradients(fractional):
    x, modes, pts, _ = synth.trajectory("mixed")
    cases = synth.observations(pts, False)[:4]
    # One weak frame and one repeated exposure. Each repeated input has half weight.
    a, s, w = cases[1][0]
    cases[1][0] = (a, s, w * 0.5)
    cases[2][0] = cases[1][0]
    cases[2][1] = (None, cases[2][1][1], 0.25)
    with threadpool_limits(limits=1):
        problem = d.Problem(x, modes, synth.project, cases)
        rng = np.random.default_rng(54)
        z = rng.normal(size=(4, problem.dim)) * 0.14
        if fractional:
            experiment = ClockFit(problem, [(1, 1), (2, 2), (2, 3), (3, 4)], [])
            assert len(experiment.keys) == 7
            assert experiment.pr.obs[1][2] == pytest.approx(w / 2)
            np.testing.assert_allclose(experiment.base[:3], [0, 1.5, 3])
            p = np.r_[z.ravel(), 0.23]
            objective = experiment.objective
        else:
            p = z
            objective = problem.objective
        cost, g = objective(p)
        assert np.isfinite(cost)
        vectors = [rng.normal(size=p.shape) for _ in range(3)]
        if fractional:
            vectors.append(np.eye(len(p))[-1])
        for v in vectors:
            eps = 2e-6
            numeric = (objective(p + v * eps)[0] - objective(p - v * eps)[0]) / (
                2 * eps
            )
            np.testing.assert_allclose(numeric, np.sum(g * v), rtol=3e-4, atol=2e-5)


def test_exposure_aggregation():
    ans = run.aggregate([(1, 1), (1, 2), (2, 3)], [[4.0, 5.0], [6.0, None], [9.0, 7.0]])
    assert ans["n_dual"] == 2
    assert ans["dual"] == pytest.approx(6.25)
    assert ans["mean"] == pytest.approx((5 + 9 + 5 + 7) / 4)


def test_shapley_splits_interaction():
    v = {
        name: 12 - 2 * ("rigid" in k) - 6 * ({"phase", "rigid"} <= set(k))
        for name, k in d.GROUPS.items()
    }
    assert run.shapley(v) == pytest.approx(dict(phase=3.0, local=0.0, rigid=5.0))
