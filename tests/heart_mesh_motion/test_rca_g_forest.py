"""Unit checks for the space-time graph and exposure isolation, without G files."""

import numpy as np
import pytest

from tools import rca_g_forest as tree
from tools import rca_g_forest_synthetic as syn
from tools import rca_g_forest_validate as cv
from tools.rca_g_forest_run import GuidedClock


def check_gradient(solver, initial):
    rng = np.random.default_rng(778)
    y, g = solver.objective(initial)
    assert np.isfinite(y)
    for direction in rng.normal(size=(5, len(initial))):
        h = 2.0e-6
        f1 = solver.objective(initial + h * direction)[0]
        f2 = solver.objective(initial - h * direction)[0]
        assert g @ direction == pytest.approx(
            (f1 - f2) / (2 * h), rel=2.0e-6, abs=1.0e-6
        )


def test_joint_space_time_gradient_and_attach():
    layout, seed, roots, truth = syn.phantom(4)
    cameras = [syn.camera(-36), syn.camera(36)]
    clocks, signals = syn.observations(truth, cameras, "both")
    groups = tree.traces(layout, seed, cameras, clocks, signals)
    solver = tree.TreeFit(layout, seed, cameras, clocks, signals, groups, guarded=True)
    z = np.random.default_rng(33).normal(size=solver.shape) * 0.15
    check_gradient(solver, z.ravel())
    sampled = layout.split(solver.exposures(solver.points(z)))
    for k, r in roots.items():
        np.testing.assert_allclose(sampled[k][:, 0], sampled["M"][:, r], atol=1e-12)


def test_contact_gradient_and_recovery():
    # Branch travels back near the main trunk. Move its free tip toward the trunk.
    x = np.column_stack((np.arange(20), np.zeros((20, 2))))
    a = np.array(
        [
            [1, 0, 0],
            [1, 1, 0],
            [1, 2, 0],
            [2, 3, 0],
            [3, 3, 0],
            [4, 3, 0],
            [5, 3, 0],
            [6, 3, 0],
            [7, 2.8, 0],
            [8, 2.5, 0],
            [9, 2.3, 0],
            [10, 2.2, 0],
        ],
        float,
    )
    layout = tree.Layout({"M": x, "B1": a}, {"B1": 1})
    a[-3:, 1] -= [0.1, 0.4, 0.6]
    seed = {"M": x[None], "B1": a[None]}
    fit = tree.TreeFit(layout, seed, [], np.zeros((0, 1)), [], {}, guarded=True)
    i, j, limit = fit.contacts

    def gap(points):
        return np.min(np.linalg.norm(points[0, i] - points[0, j], axis=-1) - limit)

    assert gap(fit.seed) < -0.2
    check_gradient(fit, np.full(np.prod(fit.shape), 0.01))
    motion, report = fit.solve()
    assert gap(layout.join(motion)) > -0.05
    assert report["final"] < report["initial"]


def test_reject_target_exposures_in_training():
    with pytest.raises(ValueError, match="source-only"):
        cv.predict(
            {}, {}, None, None, [(1, 1), (2, 2)], 0, {(3, 1): None}, {(3, 2): None}
        )


def test_clock_accepts_only_nearby_free_reliable_guides():
    clock = GuidedClock.__new__(GuidedClock)
    clock.free = [1, 2, 3]
    clock.keys = [(0, t) for t in range(1, 5)]
    clock.base = np.arange(4, dtype=float)
    clock.guide(
        [
            dict(frame=t, s3=q, usable=ok, confidence=0.6)
            for t, q, ok in [(1, 1, True), (2, 2.3, True), (3, 5, True), (4, 4, False)]
        ]
    )
    assert clock.trusted == [2]
    np.testing.assert_allclose(clock.weights, [2.4, 0, 0])
    np.testing.assert_allclose(clock.targets, [0.3, 0, 0])
