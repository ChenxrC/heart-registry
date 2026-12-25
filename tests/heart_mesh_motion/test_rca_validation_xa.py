"""Synthetic XA topology, selection and isolated CPU pipe checks only."""

import io
import json
import stat
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools import rca_validation_xa as v


def tree(kind="continuous"):
    a = np.zeros((240, 240), np.float32)
    left = 0 if kind == "split" else 51
    a[51:60, left:202] = a[175:184, left:202] = 0.95
    if left:
        a[55:180, left : left + 9] = 0.95
    a[15:55, 158:161] = a[179:223, 158:161] = 0.9
    a[55:110, 104:107] = 0.69
    a[125:179, 95:98] = 0.34
    if kind == "unstable":
        a[98:119, 51:60] = 0.32
    return a


def blank(n=3, dtype=np.float32):
    return np.zeros((n, 240, 240), dtype)


def test_both_hypotheses_and_no_branch_propagation():
    a, b = tree(), tree("split")
    empty = np.zeros_like(a)
    inputs = [np.stack([a, empty, a, a]), np.stack([b, b, b]), blank()]
    private, summary = v.analyze(inputs)
    assert list(map(len, private)) == [4, 3, 3]
    assert [q["segments"] for q in summary] == [1, 2, 0]
    assert summary[0]["longest_run"] == 2
    assert summary[0]["track_ok"] == 2
    assert summary[0]["track_tested"] == 3
    assert summary[0]["fork_frames"] == summary[0]["fork_count"] == 3
    assert summary[0]["track_fraction"] == 0.6667
    assert private[0][1]["forks"] == private[0][1]["lines"] == []
    assert sum(q["anchor"] for q in private[0]) == 1
    assert summary[1]["split"] == 3 and summary[1]["track_ok"] == 2
    for row in private[1]:
        top, bottom = row["lines"]
        assert top[:, 1].max() < bottom[:, 1].min()
        assert top[0, 0] > top[-1, 0] and bottom[0, 0] < bottom[-1, 0]
    assert not any(q["ok"] for q in private[2])
    assert summary[2]["status"] == "no_template"
    assert summary[2]["anchor"] is summary[2]["track_fraction"] is None
    assert summary[2]["track_tested"] == 0
    assert all(not isinstance(x, (dict, list)) for q in summary for x in q.values())
    json.dumps(summary, allow_nan=False)


def test_reference_policy_and_missing_template():
    a, b = tree(), tree("unstable")
    inputs = [np.stack([a, a, b, a]), np.stack([b, b]), np.stack([a])]
    _, normal = v.analyze(inputs)
    _, strict = v.analyze(inputs, robust=True)
    assert normal[0]["anchor"] == normal[0]["default_anchor"] == 3
    assert not normal[0]["anchor_stable"]
    assert normal[0]["robust_anchor"] == strict[0]["anchor"] == 2
    assert strict[0]["anchor_stable"]
    assert normal[1]["anchor"] == 2
    assert strict[1]["anchor"] is None and strict[1]["track_ok"] == 0
    assert normal[2]["status"] == "template_only"
    assert normal[2]["track_fraction"] is None


def test_fallback_and_topology_conflict(monkeypatch):
    a, b = tree(), tree("split")
    inputs = [np.stack([a, a, np.zeros_like(a), b]), blank()]

    def fake_one(template, _, score):
        return dict(lines=template, ok=True, support=1.0, cycle_px=0.0)

    monkeypatch.setattr(v.tracker, "_one", fake_one)
    private, summary = v.analyze(inputs)
    assert summary[0]["default_anchor"] == 3 and summary[0]["anchor"] == 2
    assert summary[0]["topology_conflicts"] == 1
    assert private[0][3]["lines"] == [] and not private[0][3]["ok"]
    assert len(private[0][3]["direct_lines"]) == 2


@pytest.mark.parametrize("count", [2, 3, 4])
def test_ordered_variable_lengths_and_pipes(monkeypatch, count):
    frames = [np.full((n + 1, 240, 240), n, np.uint8) for n in range(count)]
    out = [np.full_like(a, i / 4, dtype=np.float32) for i, a in enumerate(frames)]

    def worker(cmd, **options):
        assert cmd[1:5] == ["-B", "-m", "tools.rca_validation_xa", "--pipe"]
        assert options["capture_output"] and options["check"]
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert options["input"] == b"".join(f.tobytes() for f in frames)
        return SimpleNamespace(stdout=np.concatenate(out).tobytes())

    monkeypatch.setattr(v.subprocess, "run", worker)
    actual = v.infer(".", frames)
    assert len(actual) == count
    for x, y in zip(actual, out):
        np.testing.assert_array_equal(x, y)
        assert not x.flags.writeable


def test_inputs_and_truncated_response_rejected(monkeypatch):
    for bad in (
        [blank()],
        [blank()] * 5,
        [blank(0), blank()],
        [blank()[:, 1:], blank()],
    ):
        with pytest.raises(ValueError):
            v.analyze(bad)
    monkeypatch.setattr(
        v.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"")
    )
    with pytest.raises(ValueError):
        v.infer(".", [blank(dtype=np.uint8)] * 2)
    with pytest.raises(ValueError):
        v.infer(".", [blank()] * 2)
    for value in (np.inf, np.nan, -0.1, 1.01):
        scores = [blank(), blank()]
        scores[1][0, 0, 0] = value
        with pytest.raises(ValueError, match="probability"):
            v.analyze(scores)


def test_worker_rejects_nonpipe(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: 123))
    monkeypatch.setattr(v.os, "fstat", lambda _: SimpleNamespace(st_mode=stat.S_IFREG))
    with pytest.raises(ValueError, match="pipes"):
        v._worker(None)


def test_cpu_batching_and_frozen_inputs(monkeypatch):
    shape = (v.PACKET + 1, 240, 240)
    data = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    response = io.BytesIO()
    monkeypatch.setattr(v.os, "fstat", lambda _: SimpleNamespace(st_mode=stat.S_IFIFO))
    monkeypatch.setattr(
        sys,
        "stdin",
        SimpleNamespace(fileno=lambda: 123, buffer=io.BytesIO(data.tobytes())),
    )
    monkeypatch.setattr(
        sys, "stdout", SimpleNamespace(fileno=lambda: 124, buffer=response)
    )
    model_files = ["models.py", "xcad_4afe3.ckpt", "fscad_36249.ckpt"]
    checks = {name: v.hashlib.sha256(name.encode()).hexdigest() for name in model_files}

    def read(path):
        if path.name == "checkpoint.json":
            return json.dumps({"inputs": checks}).encode()
        assert path.name in checks
        return path.name.encode()

    monkeypatch.setattr(v.Path, "read_bytes", read)
    batches = []

    def segment(views, path):
        batch = views["validation"]
        batches.append(len(batch))
        for row in batch:
            row["score"] = row["image"].astype(np.float32) / 255

    monkeypatch.setitem(
        sys.modules,
        "experiments.heart_mesh_dynamic.probes.shade_rca_curves",
        SimpleNamespace(segment=segment),
    )
    v._worker(v.Path("synthetic"))
    scores = np.frombuffer(response.getvalue(), "<f4").reshape(shape)
    np.testing.assert_array_equal(scores, data.astype(np.float32) / 255)
    assert batches == [v.PACKET, 1]
    checks[model_files[-1]] = "bad"
    with pytest.raises(ValueError, match="Changed"):
        v._worker(v.Path("synthetic"))
