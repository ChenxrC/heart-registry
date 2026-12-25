"""Projected synthetic forks only. No patient inputs or saved geometry."""

import json

import numpy as np
import pytest

from tools.rca_g_branch_match import match


def chord(roots, delta=(8.0, 0.0)):
    return np.stack([roots, roots + np.array(delta)], axis=1)


@pytest.fixture
def landmarks():
    r = np.array([[[117.4, 180], [220, 150]], [[255, 340], [300, 278]]])
    return r, r + [20, 0]


def test_order_and_public_report(landmarks):
    roots, dirs = landmarks
    a, b = roots
    p = [chord(b + [3, 4]), chord(a, (15, 0))]
    private, report = match(p, roots, dirs)
    assert private["best_pair"] == private["best_root_pair"] == (1, 0)
    assert private["assigned"] == private["nearest"] == {"A": 1, "B": 0}
    assert report["strict_pair_unique"] and report["root_pair_count"] == 1
    assert report["slots"]["B"]["root_px"] == [5.0, 5.0]
    for slot in report["slots"].values():
        assert slot["angle_deg"] == [0.0, 0.0]
        assert slot["assigned"] and not slot["ambiguous"]
        assert all(row["unique_pass"] for row in slot["cross"].values())
    encoded = json.dumps(report, allow_nan=False)
    assert "117.4" not in encoded and "best_pair" not in encoded


def test_gate_limits_and_directed_angles(landmarks):
    roots, dirs = landmarks
    a, b = roots
    predicted = [chord(a + [0, 15], (5, 5)), chord(b, (-10, 0))]
    private, report = match(predicted, roots, dirs)
    assert report["slots"]["A"]["angle_deg"] == [45.0, 45.0]
    assert report["slots"]["B"]["angle_deg"] == [180.0, 180.0]
    assert private["best_pair"] is None and private["assigned"] == {"A": 0, "B": None}
    assert report["slots"]["B"]["root_pass"] and not report["slots"]["B"]["strict_pass"]
    predicted[0][0, :, 1] += 0.001
    _, outside = match(predicted, roots, dirs)
    assert not outside["slots"]["A"]["root_pass"]
    assert outside["slots"]["A"]["cross"]["S2_to_S3"]["held_pass"]
    assert not outside["slots"]["A"]["cross"]["S2_to_S3"]["unique_pass"]


def test_non_nearest_candidate_can_be_only_strict_match(landmarks):
    roots, dirs = landmarks
    a, b = roots
    p = [chord(a, (-3, 0)), chord(a + [7, 0]), chord(b)]
    private, report = match(p, roots, dirs)
    slot = report["slots"]["A"]
    assert slot["root_ambiguous"] and not slot["ambiguous"]
    assert slot["nearest_root_pass"] and not slot["nearest_strict_pass"]
    assert slot["strict_pass"] and slot["assignment"]["root_px"] == [7, 7]
    assert private["nearest"]["A"] == 0 and private["assigned"]["A"] == 1


def test_never_splice_two_different_candidates(landmarks):
    roots, dirs = landmarks
    a, b = roots
    p = [chord(np.stack([a[0], b[1]])), chord(np.stack([b[0], a[1]]))]
    private, report = match(p, roots, dirs)
    assert not report["root_pair_count"] and not report["strict_pair_count"]
    for slot in report["slots"].values():
        assert not slot["root_pass"] and not slot["strict_pass"]
        for row in slot["cross"].values():
            assert row["source_pass"] and not row["held_pass"]
            assert row["held_root_px"] > 15
    assert private["assigned"] == {"A": None, "B": None}


def test_same_candidate_cannot_match_both_slots(landmarks):
    roots, _ = landmarks
    roots[1] = roots[0] + [0, 4]
    private, report = match([chord(roots[0])], roots, roots + [3, 0])
    assert report["conflict"] and report["root_conflict"]
    assert private["best_pair"] is None
    for slot in report["slots"].values():
        assert slot["ambiguous"] and slot["strict_pass"] and not slot["assigned"]
        for row in slot["cross"].values():
            assert row["source_reused"] and not row["unique_pass"]


def test_unique_pair_can_resolve_local_ambiguity(landmarks):
    roots, _ = landmarks
    roots[1] = roots[0] + [20, 0]
    predicted = [chord(roots[0] + [10, 0]), chord(roots[0] - [14, 0])]
    private, report = match(predicted, roots, roots + [5, 0])
    assert report["strict_pair_unique"] and report["slots"]["A"]["ambiguous"]
    assert private["nearest"] == {"A": 0, "B": 0}
    assert private["assigned"] == {"A": 1, "B": 0}


def test_multiple_feasible_pairs_are_not_forced(landmarks):
    roots, dirs = landmarks
    p = [chord(roots[0]), chord(roots[0] + [0, 1]), chord(roots[1])]
    private, report = match(p, roots, dirs)
    assert report["strict_pair_count"] == 2 and not report["strict_pair_unique"]
    assert private["best_pair"] == (0, 2)
    assert private["assigned"] == {"A": None, "B": 2}
    p[1] = p[0].copy()
    private, report = match(p, roots, dirs)
    assert private["best_pair"] is None and private["nearest"]["A"] is None
    assert report["slots"]["A"]["nearest_tied"]
    assert private["cross"]["A"]["S2_to_S3"] is None


@pytest.mark.parametrize("v,key", [(0, "S2_to_S3"), (1, "S3_to_S2")])
def test_changing_held_projection_and_clicks_cannot_select_candidate(landmarks, v, key):
    roots, dirs = landmarks
    p = np.stack([chord(roots[0]), chord(roots[0] + [5, 0]), chord(roots[1])])
    private, before = match(p, roots, dirs)
    assert private["cross"]["A"][key] == 0
    held = 1 - v
    p[0, held] += [10, 20]
    roots[0, held] += [5, 0]
    dirs[0, held] += [5, 0]
    private, after = match(p, roots, dirs)
    assert private["assigned"]["A"] == 1 and private["cross"]["A"][key] == 0
    assert before["slots"]["A"]["cross"][key]["held_pass"]
    assert not after["slots"]["A"]["cross"][key]["held_pass"]


def test_missing_angle_or_collapsed_chord_is_not_a_strict_match(landmarks):
    roots, dirs = landmarks
    dirs[0, 1] = np.nan
    p = [chord(roots[0]), chord(roots[1], (0, 0))]
    private, report = match(p, roots, dirs)
    assert report["root_pair_count"] == 1 and not report["strict_pair_count"]
    assert private["assigned"] == {"A": None, "B": None}
    assert report["slots"]["A"]["angle_deg"] == [0.0, None]
    assert report["slots"]["B"]["angle_deg"] == [None, None]
    assert private["cross"]["A"]["S3_to_S2"] is None
    row = report["slots"]["A"]["cross"]["S2_to_S3"]
    assert row["held_root_pass"] and not row["held_pass"]
    json.dumps(report, allow_nan=False)


def test_empty_and_malformed_inputs(landmarks):
    roots, dirs = landmarks
    private, report = match([], roots, dirs)
    assert not report["candidates"] and private["best_pair"] is None
    assert report["slots"]["A"]["root_px"] == [None, None]
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError):
        match([np.zeros((2, 2))], roots, dirs)
    with pytest.raises(ValueError):
        match([np.full((2, 2, 2), np.nan)], roots, dirs)
    with pytest.raises(ValueError):
        match([], roots[0], dirs)
    dirs[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        match([], roots, dirs)
