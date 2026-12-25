"""Synthetic projected vessel paths and negative controls. No research data."""
import cv2
import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion.xa_fork_probe import (
    assess, choose, fork_candidates, nearest_audit,
)


def test_distinct_left_to_right_split_and_absent_fork():
    score = np.zeros((150, 180), np.float32)
    cv2.line(score, (10, 75), (100, 75), .95, 7)
    assert not fork_candidates(score)
    cv2.line(score, (100, 75), (165, 40), .95, 5)
    cv2.line(score, (100, 75), (165, 110), .95, 5)
    forks = fork_candidates(score)
    root = choose(forks, "first")
    assert len(root["trunk"]) == 66 and len(root["arms"]) == 2
    assert root["arms"][0][-1,1] < root["arms"][1][-1,1]
    assert np.linalg.norm(root["trunk"][0]-[100., 75.]) < 7.
    with pytest.raises(ValueError):
        choose([], "first")
    with pytest.raises(ValueError):
        fork_candidates(np.full((10, 10), np.nan))


def test_view_two_cannot_change_reconstruction():
    cams = [dict(source=[x, 0, 0], n=[0, 0, 1], u=[1, 0, 0], v=[0, 1, 0],
                 f=[800., 800.], sid=1200.) for x in (-100., 100., 0.)]
    line = np.column_stack([np.linspace(30., -30., 70), np.zeros(70)])
    picks = [dict(trunk=255.5+line-np.array(cam["source"][:2])) for cam in cams]
    exact, model = assess(cams, picks, np.asarray)
    picks[-1]["trunk"][:, 1] += 40.
    shifted, modified = assess(cams, picks, np.asarray)
    np.testing.assert_array_equal(model["after"], modified["after"])
    assert exact["after"]["root_px"] == pytest.approx(0., abs=1e-6)
    assert shifted["after"]["root_px"] == pytest.approx(40.)
    assert shifted["after"]["mean_px"] == pytest.approx(40., abs=1e-4)
    assert shifted["after"]["root_relative_arc_mean_px"] == pytest.approx(
        exact["after"]["root_relative_arc_mean_px"], abs=1e-8)


def test_coincident_unrelated_track_is_not_target_success():
    score = np.zeros((140, 140), np.float32)
    for y in (20, 100):
        cv2.line(score, (10, y), (130, y), .95, 5)
    prediction = np.column_stack([np.arange(20, 115), np.full(95, 20)])
    fitted = {"projected_"+k: [None, None, prediction] for k in ("before", "after")}
    target = {"trunk": prediction+[0, 80]}
    audit = nearest_audit(fitted, score, target, np.asarray)["after"]
    assert all(v["mean_px"] < .5 for v in audit["any_skeleton"])
    assert audit["selected_track"]["mean_px"] >= 80.
    assert audit["selected_track"]["fraction_within_5_px"] == 0.
