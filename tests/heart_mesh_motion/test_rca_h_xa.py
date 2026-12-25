"""No patient inputs or learned model required."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools import rca_h_xa as xa


def _tree():
    score = np.zeros((240, 240), np.float32)
    path = np.array(
        [[112, 54], [54, 54], [48, 98], [55, 166], [65, 194], [112, 194]], np.int32
    )
    cv2.polylines(score, [path], False, 1, 8)
    for x, y, a, b in [
        (85, 54, 95, 20),
        (88, 194, 114, 214),
        (48, 98, 87, 116),
        (55, 166, 27, 147),
    ]:
        cv2.line(score, (x, y), (a, b), 1, 4)
    return score


def test_tracking_keeps_missing_slots_and_counts_short_runs():
    a = _tree()
    b = np.roll(a, 5, axis=1)
    rows = xa._analyze(np.stack([a, b, np.zeros_like(a), a]), frame=1)
    assert rows["paths"][2] is None
    assert rows["quality"][2] == 0
    assert rows["forks"][2].shape == (0, 2)
    assert rows["summary"]["accepted_frames"] == [1, 2, 4]
    assert rows["summary"]["longest_run"] == 2
    assert rows["summary"]["adjacent_pairs"] == 1
    assert rows["summary"]["median_adjacent_p95_preview_px"] == pytest.approx(
        5, abs=0.3
    )
    assert rows["summary"]["candidate_only"]
    assert len(rows["forks"][0]) == 2
    np.testing.assert_allclose(
        rows["forks"][1] - rows["forks"][0], [[5, 0], [5, 0]], atol=1
    )
    assert all(0 <= q <= 1 for q in rows["quality"])
    json.dumps(rows["summary"], allow_nan=False)


def test_no_route_across_missing_middle():
    a = _tree()
    a[120:145, :] = 0
    rows = xa._analyze(a[None], frame=1, seeds=[[109, 54], [109, 194]])
    assert rows["paths"] == [None]
    assert rows["summary"]["reference"] is None
    assert rows["summary"]["rejected"] == {"template_unavailable": 1}


def test_fitting_stage_rejects_extra_view_before_inference(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("worker reached before view checks")

    monkeypatch.setattr(xa.xa, "infer", fail)
    development = {
        k: np.zeros((n, 240, 240), np.uint8) for k, n in xa.REFERENCES.items()
    }
    with pytest.raises(ValueError, match="S1 and S2"):
        xa.run({**development, 3: object()}, "unused")
    with pytest.raises(ValueError, match="one-based"):
        xa.run({**development, 1: development[1][:-1]}, "unused")


def test_eval_single_view_and_seed_validation(monkeypatch):
    a = _tree()
    stack = np.stack([np.zeros_like(a), a])
    frames = (stack * 255).astype(np.uint8)
    calls = []

    def worker(cmd, **kwargs):
        calls.append(kwargs["input"])
        return SimpleNamespace(stdout=stack.astype("<f4").tobytes())

    monkeypatch.setattr(xa.subprocess, "run", worker)
    seeds = [[109, 54], [109, 194]]
    with pytest.raises(ValueError, match="seeds"):
        xa.evaluate_view(frames, "unused", seeds=seeds)
    with pytest.raises(ValueError, match="one-based"):
        xa.evaluate_view(frames, "unused", frame=0)
    with pytest.raises(ValueError, match="seeds"):
        xa.evaluate_view(frames, "unused", frame=2, seeds=[[1, 1], [np.nan, 30]])
    assert not calls
    auto = xa.evaluate_view(frames, "unused")
    assert auto["summary"]["reference"] == 2
    manual = xa.evaluate_view(frames, "unused", frame=2, seeds=seeds)
    assert manual["summary"]["manual_endpoints"]
    assert manual["paths"][0] is None
    np.testing.assert_allclose(manual["paths"][1][[0, -1]], seeds, atol=3)
    assert calls == [frames.tobytes(), frames.tobytes()]
