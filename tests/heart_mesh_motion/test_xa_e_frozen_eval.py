"""Frozen projector checks with generated straight lines and blank images."""
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/"tools"))
    import rca_e_frozen_eval
    return rca_e_frozen_eval


def _pair(xyz):
    return xyz[:, :2] + [220, 210], xyz[:, :2] + [210, 190]


def _preview(x):
    return (x - 61.5) * 240/388 - .5


def _case():
    x = np.linspace(-90, 90, 91)
    xyz = {ph: np.column_stack([x, np.full_like(x, ph-74), np.zeros_like(x)])
           for ph in (67, 74, 81)}
    a, b = _pair(xyz[74])
    obs = [[a], [b[:25], b[-25:] + [0., 9.]]]
    origin = np.array([25., -17., 31.])
    side = origin + [[0., 0., 0.], [0., 10., 0.]]
    root = _preview(a[45])
    arm = dict(root=root, line=np.array([root, root+[0, 20]]), terminal=False, votes=3)
    arms = [arm, dict(arm, terminal=True), dict(arm, votes=2)]
    xa = [[_preview(q) for q in lines] for lines in obs]
    return dict(xyz=xyz, obs=obs, xa=(xa, []), origin=origin, side={74: side},
                forks=[arms, []], models={"adjusted": object()}, motion_summary={"old": True},
                dtw={"views": {"S4": {"frame_ms": 130.},
                               "S5": {"frame_ms": 130., "recurrence_frames": 7}}})


def test_compatible_metrics_gap_and_centered_fork(frozen, monkeypatch):
    s = _case()
    monkeypatch.setattr(frozen.proj, "fit", lambda *a, **k: pytest.fail("pose must remain frozen"))
    out = frozen.evaluate(s, _pair)
    json.dumps(out, allow_nan=False)
    for ph in (67, 74, 81):
        for i, name in enumerate(("S4", "S5")):
            legacy = frozen.proj.scores(_pair(s["xyz"][ph])[i], s["obs"][i])
            row = out["trunk"][str(ph)][name]
            assert {key: row[key] for key in legacy} == legacy
            assert row["xa_to_full_px"] == row["xa_to_ct_px"]
    assert out["trunk"]["74"]["S5"]["ct_to_xa_px"] > 10
    assert out["s5_74"]["proximal"]["xa_to_full_px"] < .25
    assert out["s5_74"]["distal"]["xa_to_full_px"] == pytest.approx(9., abs=.01)
    fork = out["forks"]["S4"]
    assert fork["matched"] and fork["matches_inside_gate"] == 1
    assert fork["total"] == 3 and fork["stable_interior"] == 1
    assert fork["best_error_px"] == fork["best_direction_deg"] == 0
    assert not out["forks"]["S5"]["matched"]
    assert out["forks"]["S5"]["best_error_px"] is None
    assert out["motion"] == {"status": "insufficient_frames"}


def test_entire_trunk_outside_preserves_directed_distance(frozen):
    s = _case()
    def shifted(xyz):
        a, b = _pair(xyz)
        return a + [0, 340], b + [0, 340]
    out = frozen.evaluate(s, shifted)
    json.dumps(out, allow_nan=False)
    for row in out["trunk"]["74"].values():
        assert row["status"] == "outside_preview"
        assert row["in_preview_fraction"] == 0
        for key in ("mean_px", "p95_px", "xa_to_ct_px", "ct_to_xa_px"):
            assert row[key] is None
        assert row["xa_to_full_px"] > 330
    assert out["s5_74"]["distal"]["xa_to_full_p95_px"] == pytest.approx(331., abs=.01)
    assert out["forks"]["S4"]["status"] == "outside_preview"
    assert out["forks"]["S4"]["matched"] is False


def test_partly_visible_full_directed_distance_and_opposite_direction(frozen):
    test = np.array([[80., 68.], [95., 68.]])
    pred = np.array([[80., 45.], [135., 80.]])
    row, _ = frozen._scores(pred, [test])
    assert 0 < row["in_preview_fraction"] < 1
    assert row["xa_to_full_px"] < row["xa_to_ct_px"]
    s = _case()
    s["side"][74][1, 1] -= 20.
    arm = frozen.evaluate(s, _pair)["forks"]["S4"]
    assert arm["status"] == "outside_gate" and arm["matched"] is False
    assert arm["best_error_px"] == 0 and arm["best_direction_deg"] == 180


def test_no_period_and_blank_images_never_report_motion(frozen):
    s = _case()
    s["short_frames"] = np.zeros((2, 5, 240, 240), np.uint8)
    original = s["models"]["adjusted"]
    s["dtw"]["views"]["S5"]["recurrence_frames"] = None
    assert frozen.evaluate(s, _pair)["motion"]["status"] == "no_period"
    cv2 = pytest.importorskip("cv2")
    threads = cv2.getNumThreads()
    s["dtw"]["views"]["S5"]["recurrence_frames"] = 7
    motion = frozen.evaluate(s, _pair)["motion"]
    for view in ("S4", "S5"):
        assert motion[view]["17"] == {"status": "insufficient_background"}
    assert cv2.getNumThreads() == threads
    assert s["models"]["adjusted"] is original and s["motion_summary"] == {"old": True}


@pytest.mark.parametrize("n", [7, 8])
def test_short_window_support_threshold(frozen, monkeypatch, n):
    pytest.importorskip("cv2")
    s = _case()
    s["short_frames"] = np.zeros((2, 5, 240, 240), np.uint8)
    def tracks(frames, points, lines, win):
        valid = np.arange(len(points)) < n
        return [(np.zeros_like(points), valid, .8) for _ in range(4)]
    monkeypatch.setattr(frozen.short, "displacement", tracks)
    result = frozen.evaluate(s, _pair)
    json.dumps(result, allow_nan=False)
    for view in ("S4", "S5"):
        trial = result["motion"][view]["17"]
        assert trial["supported"] == n
        assert ("estimate_mae_px" in trial) == (n >= 8)
