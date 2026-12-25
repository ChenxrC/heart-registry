"""Synthetic guardrails for adjacency recovery. No real images or weights."""

import json

import cv2
import numpy as np
import pytest

from tools import rca_h_adjacency as adj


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


def _row(scores, indices):
    data = np.stack(scores)
    observed = np.zeros_like(data)
    observed[indices] = data[indices]
    result = adj.xa._analyze(observed, frame=indices[0] + 1)
    result["probs"] = data
    return result


def test_no_bridge_missing_frame_and_no_chain_beyond_three_hops():
    tree = _tree()
    offsets = (0, 0, 6, 0, 8, 14, 19, 25)
    scores = [np.roll(tree, dx, 1) for dx in offsets]
    scores[1] = np.zeros_like(tree)
    row = _row(scores, [3])
    out = adj.expand(row)
    assert out["summary"]["accepted_frames"] == [3, 4, 5, 6, 7]
    assert out["summary"]["adjacent_added_frames"] == [3, 5, 6, 7]
    assert out["summary"]["adjacent_pairs"] == 4
    assert out["summary"]["longest_run"] == 5
    assert out["summary"]["before_longest_run"] == 1
    assert out["summary"]["adjacent_rejected"] == {"no_signal": 1, "no_close_seed": 2}
    for i in (2, 4, 5, 6):
        delta = out["forks"][i] - row["forks"][3]
        np.testing.assert_allclose(delta, [[offsets[i], 0], [offsets[i], 0]], atol=1)
        assert row["paths"][i] is None
        assert row["quality"][i] == 0
        assert 0 < out["quality"][i] < 1
    np.testing.assert_array_equal(row["paths"][3], out["paths"][3])
    assert row["quality"][3] == out["quality"][3]
    json.dumps(out["summary"], allow_nan=False)
    with pytest.raises(ValueError, match="original"):
        adj.expand(out)


def test_unsupported_or_excessive_motion_not_recovered():
    tree = _tree()
    broken = tree.copy()
    broken[90:143] = 0
    row = _row([broken, tree, np.roll(tree, 63, 1)], [1])
    assert adj.expand(row)["summary"]["adjacent_added"] == 0


def test_competing_routes_disagree(monkeypatch):
    tree = _tree()
    row = _row([tree] * 3, [0, 2])
    # Two plausible proposals with a bounded, but inconsistent, displacement.
    proposals = iter([row["paths"][0], row["paths"][2] + [15, 0]])

    def propose(*args):
        return dict(line=next(proposals), quality=0.9), None

    monkeypatch.setattr(adj, "_attempt", propose)
    # Opposite orders must be rejected, even when they occupy the same pixels.
    assert not adj._compatible(row["paths"][0], row["paths"][2][::-1])
    out = adj.expand(row)
    assert out["summary"]["adjacent_rejected"] == {"neighbour_disagreement": 1}
    assert out["paths"][1] is None


def test_no_independent_segment_no_addition(monkeypatch):
    tree = _tree()
    row = _row([tree, tree], [0])
    monkeypatch.setattr(adj.xa, "_consensus", lambda *args, **kwargs: None)
    out = adj.expand(row)
    assert out["summary"]["adjacent_rejected"] == {"no_stable_skeleton": 1}
    assert out["paths"][1] is None
