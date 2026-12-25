"""Synthetic centreline checks. No patient data or server access."""
import copy
import json

import numpy as np
import pytest

from tools.rca_e_phase_paths import build


def scene():
    origin = np.array([100., 200., 300.])  # ZYX
    xyz, side = {}, {}
    for p in (67, 74, 81):
        d = (p - 74) * np.array([.1, -.2, .5])
        xyz[p] = np.array([[0., 0., 0.], [1., 2., 3.], [2., 3., 4.]]) + d
        branch = xyz[p][1] + np.array([[0., 0., 0.], [0., 1., 0.], [0., 2., 0.]])
        side[p] = branch[:, ::-1] + origin
    return dict(origin=origin, xyz=xyz, side=side)


def test_measured_and_intermediate_knots():
    state = scene()
    original = copy.deepcopy(state)
    paths, arms, q = build(state)
    assert list(paths) == list(arms) == list(range(67, 82))
    assert q["interpolated_count"] == 12
    assert q["geometry_ok"] and q["linear_supported"]
    assert not q["independent_midpoint"]
    assert q["midpoint"]["root_mm"] == 0.
    for key in ("trunk", "arm"):
        row = q["midpoint"][key]
        assert row["mean_mm"] == row["p95_mm"] == 0.
        assert row["beats_both_endpoints"]
        assert q["geometry"][key]["min_edge_ratio"] == 1.
    for p in paths:
        shift = (p - 74) * np.array([.1, -.2, .5])
        np.testing.assert_allclose(paths[p], original["xyz"][74] + shift, atol=1e-10)
        np.testing.assert_allclose(arms[p][0], paths[p][1], atol=1e-10)
        if p in original["xyz"]:
            np.testing.assert_array_equal(paths[p], original["xyz"][p])
            np.testing.assert_array_equal(
                arms[p], (original["side"][p] - original["origin"])[:, ::-1])
            assert not np.shares_memory(paths[p], state["xyz"][p])
            assert not np.shares_memory(arms[p], state["side"][p])
    # All per-sample arrays, voxel positions and transforms stay out of QC.
    def check_scalar_tree(value):
        if isinstance(value, dict):
            for child in value.values():
                check_scalar_tree(child)
        else:
            assert isinstance(value, (float, int, str, bool))

    check_scalar_tree(json.loads(json.dumps(q, allow_nan=False)))


def test_nonlinear_midpoint_fails_endpoint_comparison():
    state = scene()
    shift = np.array([1., -2., 5.])
    state["xyz"][74] += shift
    state["side"][74] += shift[::-1]
    paths, arms, q = build(state)
    assert q["geometry_ok"] and not q["linear_supported"]
    assert q["midpoint"]["trunk"]["mean_mm"] == pytest.approx(np.linalg.norm(shift))
    assert q["midpoint"]["root_mm"] == pytest.approx(np.linalg.norm(shift))
    for p, a, b in ((70, 67, 74), (79, 74, 81)):
        u = (p - a) / 7.
        np.testing.assert_allclose(paths[p], (1-u)*paths[a] + u*paths[b])
        np.testing.assert_array_equal(arms[p][0], paths[p][1])


def test_edge_flip_between_grid_phases_detected():
    state = scene()
    state["side"][67][1:] = 2*state["side"][67][0] - state["side"][67][1:]
    _, arms, q = build(state)
    # A 180 degree reversal collapses at 70.5, not an integer grid phase.
    assert all(np.linalg.norm(line[1] - line[0]) > .1 for line in arms.values())
    assert q["geometry"]["arm"]["min_edge_ratio"] == 0.
    assert not q["geometry_ok"] and not q["linear_supported"]


def test_static_sequence_has_no_claimed_gain():
    state = scene()
    for p in (67, 81):
        for k in ("xyz", "side"):
            state[k][p] = state[k][74].copy()
    _, _, q = build(state)
    assert q["geometry_ok"] and q["linear_supported"]
    assert not q["midpoint"]["trunk"]["beats_both_endpoints"]


@pytest.mark.parametrize("problem", ["gap", "truncated", "nan", "repeated", "switched"])
def test_invalid_knots(problem):
    state = scene()
    if problem == "gap":
        state["side"][81][0, 0] += .01
    if problem == "truncated":
        state["xyz"][67] = state["xyz"][67][:-1]
    if problem == "nan":
        state["xyz"][74][0, 1] = np.nan
    if problem == "repeated":
        state["side"][81][2] = state["side"][81][1]
    if problem == "switched":
        state["side"][81][0] = state["xyz"][81][0][::-1] + state["origin"]
    with pytest.raises(ValueError):
        build(state)
