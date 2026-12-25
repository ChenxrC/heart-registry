"""Synthetic CTA only. All coordinates here are local physical ZYX."""

import json
import numpy as np
import pytest

from tools import rca_g_ct_tree as tree


PITCH = np.array([0.75, 0.45, 0.40])


def _paint(vol, a, b, radius, hu):
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo = np.maximum(0, np.floor((np.minimum(a, b) - radius) / PITCH).astype(int))
    hi = np.minimum(
        vol.shape, np.ceil((np.maximum(a, b) + radius) / PITCH).astype(int) + 1
    )
    x = np.ogrid[tuple(map(slice, lo, hi))]
    rel = [v * s - t for v, s, t in zip(x, PITCH, a)]
    edge = b - a
    along = np.clip(
        sum(e * d for e, d in zip(edge, rel)) / max(edge @ edge, 1.0e-8), 0, 1
    )
    d2 = sum((d - e * along) ** 2 for d, e in zip(rel, edge))
    crop = vol[tuple(map(slice, lo, hi))]
    keep = d2 <= radius**2
    crop[keep] = np.maximum(hu, crop[keep])


def _phantom():
    vol = np.full((85, 150, 202), 30, np.int16)
    line = np.column_stack(
        [np.full(91, 30.0), np.full(91, 27.0), np.linspace(7, 70, 91)]
    )
    _paint(vol, line[0], line[-1], 1.6, 470)
    return vol, line


def test_short_dim_terminal_and_chamber_attached_branches():
    vol, line = _phantom()
    _paint(vol, [30, 27, 16], [30, 33, 16], 0.88, 300)
    _paint(vol, [30, 27, 31], [30, 39, 31], 1.0, 141)
    _paint(vol, [30, 27, 46], [30, 44, 46], 1.05, 430)
    _paint(vol, [30, 51, 46], [30, 51, 46], 10.5, 410)
    _paint(vol, [30, 27, 66], [39, 27, 66], 0.96, 280)
    vol += np.random.default_rng(5).normal(0, 8, size=vol.shape).astype(np.int16)
    vol.flags.writeable = False
    line.flags.writeable = False
    rows, qc = tree.extract(vol, PITCH, line)
    assert len(rows) == 4 and qc["repeated"] == 4
    assert all(type(k) is str and type(v) is int for k, v in qc.items())
    json.dumps(qc, allow_nan=False)
    ordered = sorted(rows, key=lambda r: r["root"])
    for r, x in zip(ordered, [16, 31, 46, 66], strict=True):
        assert abs(line[r["root"], 2] - x) < 1.5
        np.testing.assert_array_equal(r["line"][0], line[r["root"]])
        assert 5 <= r["length_mm"] <= 19.001
        assert 2 <= r["votes"] <= qc["thresholds"]
        assert np.max(np.linalg.norm(np.diff(r["line"], axis=0), axis=1)) <= 0.401
    assert ordered[1]["votes"] < qc["thresholds"]
    assert ordered[2]["line"][:, 1].max() < 41
    assert ordered[3]["root"] > 0.84 * len(line)


def test_branching_after_shared_segment_counts_once_and_opposite_arms_survive():
    vol, line = _phantom()
    _paint(vol, [30, 27, 21], [30, 9, 21], 0.95, 320)
    _paint(vol, [30, 27, 21], [30, 37, 21], 0.95, 320)
    _paint(vol, [30, 37, 21], [37, 43, 21], 0.95, 320)
    _paint(vol, [30, 37, 21], [23, 43, 21], 0.95, 320)
    for trunk in (line, line[::-1]):
        rows, qc = tree.extract(vol, PITCH, trunk)
        assert qc["candidates"] == 2
        assert sorted(np.sign(r["line"][-1, 1] - 27) for r in rows) == [-1, 1]
        assert all(r["votes"] == 4 for r in rows)


def test_no_parent_continuation_or_unattached_or_large_pool_candidates():
    vol, line = _phantom()
    _paint(vol, [30, 27, 70], [30, 27, 79], 1.2, 370)
    _paint(vol, [30, 31, 40], [30, 55, 40], 0.9, 350)
    _paint(vol, [30, 38, 20], [30, 38, 20], 10.5, 470)
    rows, qc = tree.extract(vol, PITCH, line)
    assert not rows and not qc["proposals"]


def test_oblique_branch_longer_than_region_on_wide_trunk():
    vol, line = _phantom()
    _paint(vol, line[0], line[-1], 2.5, 500)
    _paint(vol, [30, 27, 30], [30, 46, 58], 1.0, 300)
    rows, qc = tree.extract(vol, PITCH, line)
    assert len(rows) == 1 and qc["unanimous"] == 1
    row = rows[0]
    assert 18.7 < row["length_mm"] <= 19.001
    assert abs(line[row["root"], 2] - 30) < 2.0
    assert np.isfinite(row["line"]).all()


def test_blank_and_invalid_inputs():
    vol, line = _phantom()
    rows, qc = tree.extract(np.zeros_like(vol), PITCH, line)
    assert rows == [] and qc["repeated"] == 0
    for bad in (np.zeros_like(line), line - 100, line * np.nan, line[:1]):
        with pytest.raises(ValueError):
            tree.extract(vol, PITCH, bad)
    with pytest.raises(ValueError):
        tree.extract(vol, [1, 0, 1], line)
    with pytest.raises(ValueError):
        tree.extract(vol.astype(float), PITCH, line)
