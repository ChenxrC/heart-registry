"""Synthetic CTA curves and synthetic XA projections only."""

import json

import numpy as np
import pytest

from tools import rca_validation_fit as vf


def _line(phase):
    return np.array(
        [
            [120.0, 100.0 + phase, 0.0],
            [180.0, 100.0 + phase, 0.0],
            [240.0, 100.0 + phase, 0.0],
        ]
    )


def _preview(native):
    return (native - 61.5) * (240 / 388) - 0.5


def _project(line):
    return [line[:, :2], line[:, :2]]


def _scene(train=57, test=59):
    paths = {k: _line(k) for k in range(45, 70)}
    rows = [[], []]
    for v in rows:
        for ph in (train, 48, test):
            q = _preview(paths[ph][:, :2])
            v.append(dict(ok=True, lines=[q], forks=[{"unused": "marker"}]))
    return paths, [None, None], rows, [(1, 1), (3, 3)], 2


def _solver(monkeypatch, opt=59, fn=_project):
    log = []

    def fake(path, observations, cams, train, shift, return_cost):
        assert train == [0, 1] and not shift and return_cost
        phase = int(path[0, 1] - 100)
        log.append((phase, observations))
        return fn, dict(
            training_cost=(opt - phase) ** 2,
            at_bound=phase == 69,
            converged=phase != 69,
            shift_norm_px=0.0,
        )

    monkeypatch.setattr(vf.proj, "fit", fake)
    return log


@pytest.mark.parametrize(
    "phases", [(45, 57, 69), (67, 74, 81), (17, 28, 33), (50, 51, 76), (1, 6, 10)]
)
def test_domains_preserve_knots(phases):
    a, mid, b = phases
    grids = vf._domains(phases)
    assert grids["joint"] == tuple(range(a, b + 1))
    assert grids["fixed"] == (mid,)
    assert grids["real"] == phases
    assert tuple(sorted(set(grids["matched"]))) == grids["matched"]
    assert set(phases) <= set(grids["matched"]) <= set(grids["joint"])
    assert len(grids["matched"]) == min(b - a + 1, 15)


@pytest.mark.parametrize(
    "phases",
    [(70, 65, 76), (0.0, 45, 93), (-3, 1, 5), (66, 66, 71), (1, 2), (1, 2, 102)],
)
def test_bad_phase_knots(phases):
    with pytest.raises(ValueError):
        vf._domains(phases)


def test_single_training_pass_never_fits_target(monkeypatch):
    log = _solver(monkeypatch, opt=58)
    result = vf.score(*_scene())
    assert result["status"] == "ok"
    assert result["scored_count"] == result["repeat_count"] == 1
    assert [ph for ph, _ in log] == list(range(45, 70))
    for phase, observations in log:
        for q in observations:
            np.testing.assert_allclose(q[0], _line(57)[:, :2])
    (row,) = result["trials"]
    assert row["train"] == [1, 1] and row["test"] == [3, 3]
    assert row["fixed"]["phase"] == row["real"]["phase"] == 57
    # 58 is absent from the equal-count subset. Ties prefer the middle knot.
    assert row["matched"]["phase"] == 57 and row["joint"]["phase"] == 58
    assert row["fixed"]["mean"] == pytest.approx(2.0, abs=0.03)
    assert row["joint"]["mean"] == pytest.approx(1.0, abs=0.03)
    assert result["summary"]["joint"]["improved"] == 1
    encoded = json.dumps(result, allow_nan=False)
    assert all(
        word not in encoded
        for word in (
            "marker",
            "lines",
            "angles",
            "transform",
            "shift_norm",
            "training_cost",
        )
    )
    other = vf.score(*_scene(test=49))
    assert other["trials"][0]["joint"]["phase"] == 58
    assert other["summary"]["joint"]["worse"] == 1


def test_segments_are_never_joined_or_assigned_by_camera_number(monkeypatch):
    log = _solver(monkeypatch, opt=57)
    data = _scene(test=57)
    for frame in data[2][0]:
        line = frame["lines"][0]
        frame["lines"] = [
            np.stack([line[0], 0.75 * line[0] + 0.25 * line[1]]),
            np.stack([line[1], line[2]]),
        ]
    result = vf.score(*data)
    assert [len(row) for row in log[0][1]] == [2, 1]
    trial = result["trials"][0]["fixed"]
    assert trial["test"][0] > 1 and trial["test"][1] < 0.01
    assert trial["mean"] == round(sum(trial["test"]) / 2, 4)
    assert trial["p95"][0] > trial["test"][0]


@pytest.mark.parametrize(
    "pairs,lag,reason",
    [
        ([], 2, "no_consensus_pairs"),
        ([(1, 2), (3, 3)], 2, "no_exact_repeat"),
        ([(1, 1), (2, 2)], 2, "no_exact_repeat"),
        ([(1, 1), (3, 3)], None, "no_reliable_lag"),
        ([(1, 1), (3, 3)], 0, "no_reliable_lag"),
        ([(1, 1), (3, 3)], True, "no_reliable_lag"),
        ([(1, 1), (3, 3)], 1.9, "no_reliable_lag"),
    ],
)
def test_no_repeats_no_fit(monkeypatch, pairs, lag, reason):
    log = _solver(monkeypatch)
    result = vf.score(None, None, _scene()[2], pairs, lag)
    assert not log and not result["summary"] and not result["trials"]
    assert result["reason"] == reason
    assert result["status"] == "unavailable" and not result["calibration_applied"]


@pytest.mark.parametrize(
    "pairs",
    [[(1, 0)], [(True, 2)], [(4, 1)], [(1, 1), (1, 2)], [(1, 3), (2, 2)], [(2,)]],
)
def test_invalid_dtw_indices(pairs):
    with pytest.raises(ValueError):
        vf.score(None, None, _scene()[2], pairs, 1)


def test_reject_unsupported_trajectory(monkeypatch):
    log = _solver(monkeypatch)
    data = _scene()
    data[2][0][0]["lines"] = []
    data[2][1][-1]["ok"] = False
    assert vf.score(*data)["reason"] == "no_supported_pairs"
    assert not log


def test_incomplete_cta_grid_does_not_interpolate_in_evaluation(monkeypatch):
    log = _solver(monkeypatch)
    data = _scene()
    data[0].pop(47)
    assert vf.score(*data)["reason"] == "invalid_or_missing_cta_paths"
    assert not log


def test_common_subset_excludes_unscorable_modes(monkeypatch):
    def outside(line):
        if int(line[0, 1]) == 158:
            return _project(line + 700)
        return _project(line)

    _solver(monkeypatch, opt=58, fn=outside)
    result = vf.score(*_scene())
    assert result["reason"] == "no_scorable_repeat"
    assert result["excluded"][0]["reason"] == "outside_preview"
    assert not result["summary"] and result["scored_count"] == 0
    json.dumps(result, allow_nan=False)


def test_solver_warnings_survive_aggregate(monkeypatch):
    _solver(monkeypatch, opt=69)
    result = vf.score(*_scene())
    r = result["summary"]["joint"]
    assert r["unconverged"] == r["at_bound"] == r["edge_phase"] == 1


def test_original_phase_range_and_disjoint_segments_reproduce_e_transfer(monkeypatch):
    knots = vf.protocol.KNOTS
    paths = {k: _line(k) for k in vf.protocol.GRID}
    old = [[], []]
    new = [[], []]
    for phase in (knots[0] + 1, knots[1] + 3):
        q = _line(phase)[:, :2]
        for i, parts in enumerate(([q], [q[:2], q[1:]])):
            old[i].append(dict(ok=True, native=parts))
            new[i].append(dict(ok=True, lines=[_preview(line) for line in parts]))
    _solver(monkeypatch, opt=knots[2] - 1)
    first, second = (1, 1), (2, 2)
    state = dict(cams=[None, None], tracks=old, paths=paths)
    previous = vf.protocol.train(state, first, False)
    actual = vf.score(paths, state["cams"], new, [first, second], 1, knots)
    (row,) = actual["trials"]
    assert row["matched"] == row["joint"]
    for mode, (_, phase, fn, _) in previous.items():
        held = vf.protocol.evaluate(state, second, fn, phase)
        assert row[mode]["phase"] == phase
        assert row[mode]["mean"] == vf.protocol.mean(held)
        assert row[mode]["test"] == vf.protocol.errors(held)


def test_true_projection_zero_motion_repeats():
    t = np.linspace(-1.0, 1.0, 24)
    path = np.stack([14 * t, 6 * np.cos(2 * t), 4 * np.sin(4 * t)], axis=1)
    paths = {k: path for k in range(10, 13)}
    cams = [
        dict(sod=810.0, sid=1070.0, pitch=[0.3, 0.3], angles=[angle, 5.0])
        for angle in (-15.0, 25.0)
    ]
    tracks = [
        [dict(ok=True, lines=[_preview(vf.proj.project(path, c))])] * 2 for c in cams
    ]
    result = vf.score(paths, cams, tracks, [(1, 1), (2, 2)], 1, (10, 11, 12))
    assert result["status"] == "ok"
    assert result["summary"]["joint"]["mean"] < 0.5
    assert result["trials"][0]["joint"]["phase"] == 11
    json.dumps(result, allow_nan=False)
