"""E timing contract on synthetic centre lines and filtered sequence indices.

No XA/CTA images, network, local artifacts or file outputs are used.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_e_dtw
    import rca_e_time
    import rca_e_time_fit
    import run_rca_e_time
    from xa_cardiac_phase import partial_dtw
    return SimpleNamespace(dtw=rca_e_dtw, time=rca_e_time, fit=rca_e_time_fit,
                           run=run_rca_e_time, match=partial_dtw)


def _dtw(api, with_pairs):
    # Filtered indices skip frames. Last pair is not stable at the low skip cost.
    def signal(n, idx, features):
        return dict(power=np.zeros(n), drift=[dict(ok=True)]*n, stabilized=True,
                    desc=(np.array(idx), np.array(features)[:, None], None))

    motions = [signal(27, [0, 11, 16, 26], [0., 2., 5., 9.]),
               signal(32, [2, 4, 19, 24, 31], [0., 23., 2., 5., 9.6])]
    return api.dtw._summary(motions, [100., 125.], lambda m: m["desc"], api.match,
                            include_pairs=with_pairs)


def _alignment(api, monkeypatch, data):
    # Fake both ends of the transport, including the previous aggregate.
    prev = dict(dtw=_dtw(api, False))
    store = MagicMock()
    store.__truediv__.return_value.read_bytes.return_value = json.dumps(prev).encode()
    args = SimpleNamespace(artifacts=store, remote_root=None, ranks=None)
    monkeypatch.setattr(api.run, "build_code", lambda *a, **kw: None)
    monkeypatch.setattr(api.run, "remote", lambda *a: json.dumps(data).encode())
    return api.run.alignment(None, args)


def test_dtw_filtered_to_one_based_intersection_and_tracking(api, monkeypatch):
    old = _dtw(api, False)
    assert all("pairs" not in row for row in [old["baseline"], *old["sensitivity"]])
    assert old["baseline"]["s4_17_to_s5"] == 25
    assert old["baseline"]["s5_20_to_s4"] == 12
    assert not old["baseline"]["anchors_paired"]
    pairs = _alignment(api, monkeypatch, _dtw(api, True))
    baseline = [(1, 3), (12, 20), (17, 25), (27, 32)]
    assert pairs == [baseline, baseline[:-1], baseline]

    # The first pair survives DTW but fails one view's tracking support.
    line = np.array([[9., 1.], [10., 2.]])
    seq = [[dict(lines=[line]*(i+1), stable=True, forks=[]) for _ in range(n)]
           for i, n in enumerate((27, 32))]
    tracks = [[dict(lines=r["lines"], ok=True, support=1., cycle_px=.1) for r in view]
              for view in seq]
    tracks[1][2]["ok"] = False
    tracker = SimpleNamespace(track=lambda *a: tracks)
    monkeypatch.setattr(api.time, "importlib", SimpleNamespace(reload=lambda _: tracker))
    state = dict(seq=seq, frames=None, pairs=pairs)
    api.time.track(state)
    assert state["consistent"] == set(baseline[:-1])
    assert state["valid"] == baseline[1:]
    assert state["robust"] == baseline[1:-1]


@pytest.mark.parametrize("bad", [(0, 3), (-1, 3), (1, 0), (12, 3), (14, 3),
                                 (1, 20), (1, 21), (1.5, 3), (1,), (1, 3, 4)])
def test_invalid_indices_in_sensitivity_rejected(api, monkeypatch, bad):
    data = _dtw(api, True)
    data["sensitivity"][0]["pairs"][0] = bad
    with pytest.raises(ValueError):
        _alignment(api, monkeypatch, data)


@pytest.mark.parametrize("bad", [(28, 32), (27, 33)])
def test_upper_bounds(api, monkeypatch, bad):
    data = _dtw(api, True)
    data["baseline"]["pairs"][-1] = bad
    with pytest.raises(ValueError, match="Invalid DTW pairs"):
        _alignment(api, monkeypatch, data)


def test_dtw_reproduction_guard(api, monkeypatch):
    data = _dtw(api, True)
    data["views"]["S5"]["frame_ms"] += 1
    with pytest.raises(ValueError, match="DTW changed"):
        _alignment(api, monkeypatch, data)


def test_recurrence_requires_same_lag_in_both_views(api):
    robust = [(15, 19), (8, 12), (9, 14), (1, 5), (1, 5), (16, 22)]
    assert api.fit.repeat_pairs(robust, 7) == [((1, 5), (8, 12)), ((8, 12), (15, 19))]
    for lag in (None, 0, -1):
        assert api.fit.repeat_pairs(robust, lag) == []


def test_segment_agreement_uses_both_directions_and_all_components(api):
    line = np.indices((8, 2))[0].astype(float)
    a = [line, line[:3]]
    b = [line, line]
    assert api.time.agreement(a, a) == 0.
    assert api.time.agreement(a, b) == api.time.agreement(b, a) > 6.
    with pytest.raises(ValueError):
        api.time.agreement(a, b[:1])


def test_phase_choice_common_phase_ties_and_missing_view(api):
    f = api.fit
    assert f.GRID == tuple(range(67, 82)) and f.KNOTS == (67, 74, 81)
    table = {p: [dict(mean_px=(p-q)**2) for q in (68, 74)] for p in f.GRID}
    assert [f.choose(table, view=i) for i in (0, 1)] == [68, 74]
    assert f.choose(table) == 71 and f.choose(table, f.KNOTS) == 74
    table[71][0]["mean_px"] = None
    assert np.isinf(f.mean(table[71]))
    assert f.choose(table) == 72
    flat = {p: [dict(mean_px=2.)]*2 for p in f.GRID}
    assert f.choose(flat) == 74
    assert f.choose(flat, (81, 67)) == 67


def _scene():
    paths = {p: np.array([[100., 100.+p, 0.], [120., 100.+p, 0.]])
             for p in range(67, 82)}
    arms = {p: x + [0., 3., 0.] for p, x in paths.items()}
    return dict(paths=paths, arms3=arms, cams=[None, None], tracks=[[], []])


def _observe(s, frame, phase):
    xy = s["paths"][phase][:, :2]
    mid = xy.mean(axis=0)
    for tracks, segments in zip(s["tracks"], [[xy], [np.vstack((xy[0], mid)), np.vstack((mid, xy[1]))]]):
        while len(tracks) < frame:
            tracks.append(None)
        tracks[frame-1] = dict(native=segments, ok=True, forks=[])


def _project(xyz):
    return [xyz[:, :2], xyz[:, :2]]


@pytest.mark.parametrize("bad", [(0, 1), (1, 0), (-1, 1), (2, 1), (1, 2), (True, 1),
                                 (1, 1.), (1,), (1, 1, 1)])
def test_observation_indices_are_one_based_and_bounded(api, bad):
    s = _scene()
    _observe(s, 1, 74)
    assert len(api.fit.obs(s, (1, np.int64(1)))) == 2
    with pytest.raises(ValueError, match="Invalid one-based frame number"):
        api.fit.obs(s, bad)


def test_unseen_profiles_exclude_both_partial_anchor_matches(api):
    s = _scene()
    for frame in (12, 17, 20, 25):
        _observe(s, frame, 67)
    _observe(s, 1, 74)
    s["robust"] = [api.fit.ANCHOR, *api.fit.CANDIDATES, (1, 1)]
    q = api.fit.profiles(s, _project)
    assert len(q["focus"]) == 3
    assert q["unseen"]["count"] == 1
    assert q["unseen"]["fixed"] < .1
    assert q["unseen"]["phase_agree"] == 1
    assert q["unseen"]["edges"] == 0
    assert q["unseen"]["fork_pairs"] == 0


def test_projection_profile_holds_opposite_view_and_rejects_empty_field(api):
    s = _scene()
    _observe(s, 1, 69)
    _observe(s, 2, 77)
    report = api.fit.table_summary(s, (1, 2), _project)
    assert [c["selected"] for c in report["cross"]] == [69, 77]
    assert [c["held"] for c in report["cross"]] == pytest.approx([8., 8.], abs=.02)
    assert report["best"] == report["profile"][report["best_phase"]-67]
    assert report["real_phase"] in api.fit.KNOTS
    with pytest.raises(ValueError, match="Out of field"):
        api.fit.table_summary(s, (1, 2), lambda x: _project(x+600.))
    s["tracks"][0][0]["ok"] = False
    with pytest.raises(ValueError, match="No supported pair"):
        api.fit.obs(s, (1, 2))


def test_no_held_pair_used_to_train_or_choose_phase(api, monkeypatch):
    s = _scene()
    pair, held = (1, 1), (8, 8)
    _observe(s, 1, 69)
    seen = []

    def pose(path, observations, cams, train, shift, return_cost):
        assert train == [0, 1] and return_cost
        assert all(o is r[0]["native"] for o, r in zip(observations, s["tracks"], strict=True))
        phase = int(path[0, 1] - 100)
        seen.append(phase)
        return _project, dict(training_cost=(phase-79)**2)

    monkeypatch.setattr(api.fit.proj, "fit", pose)
    # No held observations even exist until the full set of fits is frozen.
    fits = api.fit.train(s, pair, False)
    assert seen == list(api.fit.GRID)
    s.update(experiments={"model": {pair: fits}}, repeats=[(pair, held)])
    monkeypatch.setattr(api.fit.proj, "fit", lambda *a, **kw: pytest.fail("refit at test time"))
    for truth in (69, 81):
        _observe(s, 8, truth)
        report = api.fit.repeat_report(s, "model")
        row, = report["trials"]
        # Pose training prefers 79, frozen-pose time profiling prefers 69.
        for name, phase in dict(fixed=74, real=81, joint=79, real_only=67, time_only=69).items():
            assert row[name]["phase"] == phase
            assert row[name]["mean"] == pytest.approx(abs(phase-truth), abs=.1)
        assert report["summary"]["time_only"]["improved"] == int(truth == 69)
        json.dumps(report, allow_nan=False)
