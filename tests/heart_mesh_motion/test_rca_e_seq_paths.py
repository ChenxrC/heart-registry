"""Only synthetic XA probabilities and a simulated worker pipe."""
from types import SimpleNamespace

import numpy as np
import pytest

from tools import rca_e_seq_paths as seq


def tree(shape):
    a = np.zeros((240, 240), dtype=np.float32)
    left = 51 if shape in ("continuous", "broken") else 0
    a[51:60, left:202] = .95
    a[175:184, left:202] = .95
    if shape in ("continuous", "broken", "rim"):
        a[55:180, left:left+(3 if shape == "rim" else 9)] = .95
    a[15:55, 158:161] = .90
    a[179:223, 158:161] = .90
    a[55:110, 104:107] = .69
    a[125:179, 95:98] = .34  # absent at the higher threshold
    if shape == "broken":
        a[100:110, :65] = 0
    if shape == "one_exit":
        a[165:195, :2] = 0
    return a


@pytest.mark.parametrize("shape,count", [("continuous", 1), ("split", 2), ("rim", 2)])
def test_independent_visible_arms_and_disjoint_segments(shape, count):
    q = seq._frame(tree(shape), count)
    assert set(q) == {"stable", "lines", "forks", "score"}
    assert q["stable"] is True and len(q["lines"]) == count
    interior = [a for a in q["forks"] if not a["terminal"]]
    assert [(a["votes"], a["segment"]) for a in interior] == [(3, 0), (2, count - 1)]
    for a in q["forks"]:
        assert np.array_equal(a["root"], a["line"][0])
        assert np.any(np.all(a["root"] == q["lines"][a["segment"]], axis=1))
        assert np.min(a["line"][:, 0]) >= 6
    if count == 2:
        upper, lower = q["lines"]
        assert np.min(upper[:, 0]) >= 6 and np.min(lower[:, 0]) >= 6
        assert upper[0, 0] > upper[-1, 0] and lower[0, 0] < lower[-1, 0]
        assert np.max(upper[:, 1]) < np.min(lower[:, 1])


@pytest.mark.parametrize("shape,count", [("broken", 1), ("split", 1), ("continuous", 2), ("one_exit", 2)])
def test_no_inference_across_gaps_or_changed_topology(shape, count):
    q = seq._frame(tree(shape), count)
    assert q["lines"] == q["forks"] == []
    assert not q["stable"]


def test_one_missing_threshold_preserves_only_exploratory_trace():
    a = tree("continuous")
    a[98:119, 51:60] = .32
    q = seq._frame(a, 1)
    assert len(q["lines"]) == 1
    assert q["stable"] is False
    assert q["forks"] and max(f["votes"] for f in q["forks"]) == 2


def test_changed_endpoint_fails_stability_gate():
    a = tree("continuous")
    a[15:55, 158:161] = .32
    q = seq._frame(a, 1)
    assert len(q["lines"]) == 1 and not q["stable"]


def test_worker_packet_order_and_slots(monkeypatch):
    frames = [np.full((n, 240, 240), i, np.uint8) for i, n in enumerate(seq.COUNTS)]
    scores = np.zeros(seq.SHAPE, np.float32)
    scores[0] = tree("continuous")
    scores[-1] = tree("split")

    def run(cmd, **options):
        assert cmd[1:5] == ["-B", "-m", "tools.rca_e_seq_paths", "--pipe"]
        assert options["capture_output"] and options["check"]
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert options["input"] == frames[0].tobytes() + frames[1].tobytes()
        return SimpleNamespace(stdout=scores.tobytes())

    monkeypatch.setattr(seq.subprocess, "run", run)
    a, b = seq.infer(".", frames)
    assert (len(a), len(b)) == seq.COUNTS
    assert a[0]["stable"] and b[-1]["stable"]
    assert np.array_equal(a[0]["score"], scores[0])
    assert np.array_equal(b[-1]["score"], scores[-1])
    assert all(not x["stable"] and x["lines"] == x["forks"] == [] for x in a[1:]+b[:-1])


def test_invalid_input_output_fail_closed(monkeypatch):
    frames = [np.zeros((n, 240, 240), np.uint8) for n in seq.COUNTS]
    with pytest.raises(ValueError, match="acquisition order"):
        seq.infer(".", frames[::-1])
    with pytest.raises(ValueError, match="acquisition order"):
        seq.extract(frames)
    monkeypatch.setattr(seq.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b""))
    with pytest.raises(ValueError):
        seq.infer(".", frames)
    scores = [a.astype(np.float32) for a in frames]
    scores[1][-1, -1, -1] = np.nan
    with pytest.raises(ValueError, match="probability"):
        seq.extract(scores)
