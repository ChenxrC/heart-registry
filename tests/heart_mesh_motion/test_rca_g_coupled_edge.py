"""XA-only endpoint checks on synthetic arrays."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage as nd

from tools import rca_g_coupled_edge as edge


def trace(start=0, y=115.0):
    line = np.column_stack([np.arange(20, 213), np.full(193, y)])
    valid = np.arange(193) >= start
    return dict(
        full=edge.fit.proj.native(line),
        line=line,
        lo=start / 192,
        hi=1.0,
        valid=valid,
        obs=edge.fit.sample(edge.fit.proj.native(line[start:])),
    )


def case():
    frame = trace(start=50)
    current = np.zeros((240, 240), dtype=np.float32)
    current[112:119, 43:65] = 1.0
    current[112:119, 70:213] = 1.0
    neighbor = trace()
    score = np.zeros_like(current)
    score[112:119, 20:213] = 1.0
    return SimpleNamespace(
        segs={(2, 16): frame, (2, 15): neighbor},
        scores={(2, 16): current, (2, 15): score},
    )


def test_training_fold_omits_target_and_neighbor():
    e = case()
    e.scores.clear()
    updated, qs = edge.refine(e, available=[(2, 16)])
    assert updated[2, 16] is e.segs[2, 16]
    assert qs[0]["reason"] == "no_neighbor"
    assert qs[0]["neighbors"] == []
    _, qs = edge.refine(e, available=[(2, 15)])
    assert qs == []


def test_supported_run_excludes_gap_from_fit(monkeypatch):
    monkeypatch.setattr(edge, "_path", lambda p, field: p)
    e = case()
    old = e.segs[2, 16]
    updated, qs = edge.refine(e)
    q = qs[0]
    json.dumps(q, allow_nan=False)
    new = updated[2, 16]
    assert q["neighbors"] == [15]
    assert q["accepted"] and q["added_samples"] == 22
    assert q["gap_samples"] == 5
    assert [len(s) for s in new["fit_segments"]] == [22, 143]
    assert not new["valid"][45:50].any()
    np.testing.assert_array_equal(old["valid"], np.arange(193) >= 50)
    np.testing.assert_allclose(new["full"][old["valid"]], old["full"][old["valid"]])
    assert q["coverage_after"] == pytest.approx(165 / 193)
    assert new["obs"].shape == (193, 2) and new["line"].shape == (193, 2)
    assert "fit_segments" not in old


@pytest.mark.parametrize(
    "failure", ["dropout", "long", "crossing", "neighbor", "short"]
)
def test_reject_unsupported_growth(monkeypatch, failure):
    e = case()
    if failure == "long":
        e.scores[2, 16][:, 63:65] = 0.0
    if failure == "short":
        e.scores[2, 16][:, :58] = 0.0
    if failure == "dropout":
        e.scores[2, 16][:, :70] = 0.0
    if failure == "neighbor":
        e.segs[2, 15]["valid"][:50] = False
    if failure == "crossing":
        monkeypatch.setattr(edge, "_path", lambda p, field: p + [0.0, 6.0])
    else:
        monkeypatch.setattr(edge, "_path", lambda p, field: p)
    updated, qs = edge.refine(e)
    assert not qs[0]["accepted"]
    assert qs[0]["added_samples"] == 0
    assert updated[2, 16] is e.segs[2, 16]


def test_supported_near_crop_is_retained():
    q = trace(y=6.0)
    field = np.zeros((240, 240), np.float32)
    field[3:10, 20:213] = 1.0
    e = SimpleNamespace(
        segs={(3, 15): q, (3, 16): q}, scores={(3, 15): field, (3, 16): field}
    )
    updated, qs = edge.refine(e)
    check = qs[0]
    assert check["reason"] == "supported_at_border"
    assert check["neighbors"] == [16] and not check["accepted"]
    assert check["margin_min_px"] == pytest.approx(6 * 388 / 240)
    assert check["weight"] < 1.0
    assert updated[3, 15] is q


def test_adjacent_transport_matches_translated_trunk():
    grid = np.linspace(0, 1, 193)
    q = np.column_stack([20 + 192 * grid, 110 + 22 * np.cos(grid * 6.3)])
    target = q + [5.0, -9.0]
    field = np.zeros((240, 240), np.float32)
    field[tuple(np.rint(target).astype(int).T[::-1])] = 1.0
    score = nd.gaussian_filter(field, 2)
    pred = edge._path(q, score / score.max())
    assert np.percentile(np.linalg.norm(pred - target, axis=1), 95) < 2.0
