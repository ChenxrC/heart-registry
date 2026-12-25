"""Synthetic sequence isolation and temporal path tests. No patient files."""

import copy
import itertools
import json

import numpy as np
import pytest

from tools import rca_h_projection as core
from tools import rca_h_protocol as protocol


def test_runs_respects_absolute_indices_and_gaps():
    assert protocol.runs([]) == []
    assert protocol.runs([1, 2, 4, 5, 9]) == []
    keys = [7, 2, 6, 13, 3, 11, 12, 4, 14, 17]
    assert [r.tolist() for r in protocol.runs(keys)] == [[2, 3, 4], [11, 12, 13, 14]]
    assert [r.tolist() for r in protocol.runs(keys, min_count=4)] == [[11, 12, 13, 14]]


def test_ordered_search_agrees_with_exhaustive_cost():
    # Directly enumerate the allowed half-step, one-step and 1.5-step moves.
    # The first and last columns are not prescribed.
    rng = np.random.default_rng(2026)
    for n, m in [(1, 3), (3, 4), (4, 7), (5, 9)]:
        c = rng.uniform(size=(n, m))
        c[0, 0] = np.inf
        before = c.copy()
        expected = min(
            sum(c[row, j] for row, j in enumerate(path))
            for path in itertools.combinations(range(m), n)
            if all(step <= 3 for step in np.diff(path))
        )
        p = protocol.order_path(c)
        assert len(p) == n and all(1 <= step <= 3 for step in np.diff(p))
        assert c[np.arange(n), p].sum() == pytest.approx(expected)
        np.testing.assert_array_equal(c, before)


def test_ordered_search_rejects_infeasible_alignment():
    assert protocol.order_path(np.empty((0, 5))) is None
    assert protocol.order_path(np.zeros((5, 4))) is None
    # Every row has a match but the only transition is forbidden.
    for start, end in [(3, 3), (2, 1), (0, 4)]:
        c = np.full((2, 5), np.inf)
        c[0, start] = c[1, end] = 0
        assert protocol.order_path(c) is None
    c = np.full((4, 9), np.inf)
    c[np.arange(4), [1, 2, 4, 7]] = 0
    assert protocol.order_path(c) == [1, 2, 4, 7]


def _case(indices=(1, 2, 3, 7, 8, 9)):
    def cam(angle):
        return core._cam(dict(angles=[angle, 0], pitch=[0.27, 0.27], sid=1050, sod=800))

    # A horizontal vessel with the same vertical direction on all detectors.
    # Distinct source runs and views cannot be joined into a synthetic long run.
    vessel = np.zeros((72, 3))
    vessel[:, 0] = np.linspace(-15.0, 15.0, len(vessel))
    model = core.Fitted({1: cam(-25), 2: cam(40)}, lambda _: vessel)
    for view in (1, 2):
        k = np.array(indices, dtype=int)
        states = np.zeros((len(k), 3))
        states[:, 2] = np.linspace(-5.0, 5.0, len(k))
        if view == 2:
            states[:, 2] *= -1.0
        k.flags.writeable = states.flags.writeable = False
        model._states[view] = (k, states)
        model._frames[view] = int(k[-1] + 1)
    model.summary = {"views": {"1": {"n": len(indices)}, "2": {"n": len(indices)}}}
    return model, cam(0)


def _targets(model, cam, times):
    def line(t):
        return core._preview(core.proj.project(model._at(1, t), cam))

    return {
        "paths": [None if t is None else line(t) for t in times],
        "quality": np.ones(len(times)),
    }


@pytest.mark.parametrize("missing", ["absent", "low_quality", "short_path"])
def test_missing_target_cannot_bridge_adjacent_pairs(missing):
    model, cam = _case()
    xa = _targets(model, cam, [1.0, 1.5, 2.0, 2.5, 3.0])
    if missing == "absent":
        xa["paths"][2] = None
    elif missing == "low_quality":
        xa["quality"][2] = 0.19
    else:
        xa["paths"][2] = xa["paths"][2][:2]
    ordinary = core.score(model, cam, xa)
    assert ordinary["usable"] == 4
    assert ordinary["candidate_states"] == 20
    result = protocol.ordered(model, cam, xa)
    assert result["source_runs"] == 4
    assert result["eligible_runs"] == result["matched_runs"] == 0
    assert result["ordered"]["n"] == result["paired_n"] == 0
    assert result["ordered"]["failed"] == 5
    assert result["ordered"]["mean_px"] is None
    assert result["static"]["mean_px"] is None
    assert result["paired_delta_px"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "indices,source_count", [((1, 2, 4, 5), 0), ((1, 2, 3, 7, 8, 9), 4)]
)
def test_source_runs_are_never_stitched(indices, source_count):
    model, cam = _case(indices)
    # Six target frames cannot fit within a 3-source-frame (5 half-step) grid.
    xa = _targets(model, cam, [1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    result = protocol.ordered(model, cam, xa)
    assert result["source_runs"] == source_count
    assert result["eligible_runs"] == 1 and result["matched_runs"] == 0
    assert result["ordered"]["failed"] == 6
    assert result["ordered"]["mean_px"] is None


def test_ordered_uses_only_matching_runs_and_never_refits(monkeypatch):
    model, cam = _case()
    xa = _targets(model, cam, [1.0, 1.5, 3.0, None, 7.0, 8.0, 9.0, None, 1.0, 2.0])
    state = copy.deepcopy(model._states)
    summary = copy.deepcopy(model.summary)
    before = model.project(1, 2.5).copy()

    def refit_forbidden(*args, **kwargs):
        raise AssertionError("Evaluation cannot invoke a fit")

    monkeypatch.setattr(core, "fit", refit_forbidden)
    result = protocol.ordered(model, cam, xa)
    assert result["uses_held_contour"]
    assert result["eligible_runs"] == result["matched_runs"] == 2
    assert result["paired_n"] == 6
    assert result["ordered"]["mean_px"] < 0.01
    assert result["ordered"]["coverage"] == 0.6
    assert result["static"]["n"] == 6
    moved = copy.deepcopy(xa)
    for p in moved["paths"]:
        if p is not None:
            p[:, 1] += 25
    assert protocol.ordered(model, cam, moved)["ordered"]["mean_px"] > 5.0
    assert result == protocol.ordered(model, cam, xa)
    assert model.summary == summary
    np.testing.assert_array_equal(model.project(1, 2.5), before)
    for view in (1, 2):
        for actual, expected in zip(model._states[view], state[view], strict=True):
            np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="new direction"):
        protocol.ordered(model, model._cams[1], xa)
