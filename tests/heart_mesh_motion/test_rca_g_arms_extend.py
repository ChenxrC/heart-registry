"""Synthetic distal CTA checks. All test geometry in ZYX mm."""

import json
import numpy as np
import pytest
from scipy.spatial import cKDTree

from tools import rca_g_arms_extend as arm


PITCH = np.array([0.75, 0.45, 0.40])


def _paint(vol, path, rad=1.25, hu=410):
    """Union of finite cylinders with round ends; no dependency on the tracker."""
    for a, b in zip(path, path[1:]):
        lo = np.maximum(0, np.floor((np.minimum(a, b) - rad) / PITCH).astype(int))
        hi = np.minimum(
            vol.shape, 1 + np.ceil((np.maximum(a, b) + rad) / PITCH).astype(int)
        )
        cell = tuple(map(slice, lo, hi))
        g = np.ogrid[cell]
        d = [v * h - p for v, h, p in zip(g, PITCH, a)]
        dr = b - a
        u = np.clip(sum(x * y for x, y in zip(d, dr)) / max(dr @ dr, 1.0e-12), 0.0, 1.0)
        mask = sum((x - u * y) ** 2 for x, y in zip(d, dr)) <= rad**2
        crop = vol[cell]
        crop[mask] = np.maximum(hu, crop[mask])


def _setup():
    vol = np.full((85, 150, 202), 20, np.int16)
    line = np.linspace([30.0, 27.0, 7.0], [30.0, 27.0, 30.8], 35)
    _paint(vol, line[[0, -1]], 1.6, 470)
    return vol, line


def _check(path, qc, line):
    np.testing.assert_array_equal(path[0], line[-1])
    assert path.shape[1] == 3 and len(path) > 2
    ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert ds.max() <= 0.40001 and ds.min() > 0.0
    assert qc["length_mm"] == pytest.approx(ds.sum())
    assert qc["votes"] >= 2
    assert qc["stop"]
    assert all(type(x) in (int, float, str) for x in qc.values())
    json.dumps(qc, allow_nan=False)


def test_bent_tube_multiple_physical_tiles_and_no_input_mutation():
    vol, line = _setup()
    a = np.linspace(0, 0.72 * np.pi, 91)
    truth = line[-1] + np.c_[2.5 * np.sin(a / 2), 17 * (1 - np.cos(a)), 17 * np.sin(a)]
    _paint(vol, truth, 1.1, 320)
    vol.flags.writeable = line.flags.writeable = False
    p, q = arm.extend(vol, PITCH, line)
    _check(p, q, line)
    assert q["tiles"] >= 3 and 35.0 < q["length_mm"] < 41.0
    assert cKDTree(truth).query(p)[0].max() < 1.3
    assert np.linalg.norm(truth[-1] - p[-1]) < 1.4


def test_y_and_limit():
    vol, line = _setup()
    ends = np.array([[30.0, 44.0, 58.0], [30.0, 10.0, 58.0]])
    for x in ends:
        _paint(vol, [line[-1], x], 1.3, 390)
    rows = arm.extend_many(vol, PITCH, line)
    assert len(rows) == 2
    for p, q in rows:
        _check(p, q, line)
    assert cKDTree([p[-1] for p, q in rows]).query(ends)[0].max() < 1.5
    assert not arm.near_overlap(rows[0][0], rows[1][0])["overlap"]
    p, q = arm.extend(vol, PITCH, line, limit_mm=8.0)
    _check(p, q, line)
    assert 7.5 < q["length_mm"] <= 8.0001
    assert q["stop"] == "length_budget"


def test_dark_gap_and_detached_parallel():
    vol, line = _setup()
    _paint(vol, [line[-1], np.array([30.0, 27.0, 42.0])], 1.6)
    _paint(vol, np.array([[30.0, 27.0, 49.0], [30.0, 27.0, 76.0]]))
    _paint(vol, np.array([[30.0, 32.0, 32.0], [30.0, 32.0, 66.0]]))
    p, q = arm.extend(vol, PITCH, line)
    _check(p, q, line)
    assert 38 < p[-1, 2] < 44.0 and np.max(np.abs(p[:, 1] - 27.0)) < 1.5


def test_pool_ends_track_early():
    vol, line = _setup()
    pool = np.array([30.0, 27.0, 57.0])
    _paint(vol, [line[-1], pool], 1.0)
    _paint(vol, [pool, pool], 10.5)
    p, q = arm.extend(vol, PITCH, line)
    _check(p, q, line)
    assert np.linalg.norm(p - pool, axis=1).min() > 10.5


def test_thin_sheet_and_short_tip_return_no_track():
    vol, line = _setup()
    vol[39:42, 20:130, 73:180] = 350
    p, q = arm.extend(vol, PITCH, line)
    assert len(p) == 1 and q["length_mm"] == 0.0
    assert q["stop"] in {"contrast_or_shape", "no_connected_tube", "turn_back"}
    vol.fill(20)
    p, q = arm.extend(vol, PITCH, line)
    assert len(p) == 1 and q["stop"] == "weak_seed"


def test_exclusion_blocks_rejoining_prior_track_even_in_bright_tube():
    vol, line = _setup()
    _paint(vol, [line[-1], np.array([30.0, 27.0, 70.0])], 1.6, 470)
    other = np.linspace([30, 27, 50], [30, 27, 74], 73)
    p, q = arm.extend(vol, PITCH, line, other)
    _check(p, q, line)
    assert 40.0 < p[-1, 2] < 49.0
    assert not arm.near_overlap(p, other)["overlap"]
    p, q = arm.extend(vol, PITCH, line, line[-1:])
    assert len(p) == 1 and q["stop"] == "collision_at_seed"


def test_overlap_flags_return_to_another_arm_not_single_crossing():
    comparison = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
    path = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 5.0, 3.0],
            [0.0, 5.0, 9.0],
            [0.0, 0.0, 12.0],
            [0.0, 0.0, 22.0],
        ]
    )
    result = arm.near_overlap(path, comparison)
    assert result["overlap"] and result["longest_mm"] > 9.0
    assert 15.0 < result["first_mm"] < 18.0
    assert result["min_distance_mm"] <= 1.0e-8
    json.dumps(result, allow_nan=False)
    cross = arm.near_overlap([[0.0, -9.0, 9.0], [0.0, 9.0, 9.0]], comparison)
    assert not cross["overlap"] and cross["longest_mm"] <= 3.0001
    assert not arm.near_overlap([[1.0, 1.0, 1.0]], comparison)["overlap"]


def test_input_validation():
    vol, line = _setup()
    for bad in (line[:1], line * np.nan, line - 40, line * 0):
        with pytest.raises(ValueError):
            arm.extend(vol, PITCH, bad)
    with pytest.raises(ValueError):
        arm.extend(vol.astype(float), PITCH, line)
    with pytest.raises(ValueError):
        arm.extend(vol, PITCH, line, [[0.0, 0.0, np.inf]])
    with pytest.raises(ValueError):
        arm.extend(vol, PITCH, line, limit_mm=0.0)
    with pytest.raises(ValueError):
        arm.near_overlap(line, line, skip_mm=-1)
