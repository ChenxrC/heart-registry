"""Synthetic-only tests of CTA candidate transport and summary export."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def ct(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_validation_ct

    return rca_validation_ct


def tubes():
    z, y, x = np.ogrid[:48, :64, :100]
    trunk = ((z - 21) ** 2 + (y - 34) ** 2 < 12) & (x > 6) & (x < 91)
    arm = ((z - 21) ** 2 + (x - 49) ** 2 < 5) & (y > 8) & (y <= 34)
    img = np.where(trunk | arm, 385, -25).astype(np.int16)
    vol = {45: np.roll(img, -1, axis=0), 57: img, 69: np.roll(img, 1, axis=0)}
    pitch = np.array([0.7, 0.5, 0.5])
    hints = np.array([(21, 34, 10), (21, 34, 48), (21, 34, 86)], float)
    return vol, pitch, hints


def assert_scalars(v):
    if isinstance(v, dict):
        assert (
            not {"root_index", "line_zyx_mm", "paths", "origin_zyx_mm", "hints"}
            & v.keys()
        )
        for child in v.values():
            assert_scalars(child)
    else:
        assert isinstance(v, (float, int, str, bool))


def test_bifurcated_tube_and_anisotropic_translation(ct):
    # Real geodesic search, Demons, cross-section recentering and branch voting.
    vol, pitch, hints = tubes()
    paths, private, q = ct.build(vol, pitch, hints)
    assert list(paths) == list(range(45, 70))
    assert q["interpolated_count"] == 22 and q["measured_count"] == 3
    np.testing.assert_allclose(paths[57].mean(0), 0, atol=1e-10)
    np.testing.assert_allclose(paths[62], paths[57] + (paths[69] - paths[57]) * 5 / 12)
    assert np.median(paths[69][:, 2] - paths[45][:, 2]) == pytest.approx(1.4, abs=0.2)
    for p in vol:
        line = private["line_zyx_mm"][p]
        np.testing.assert_allclose(paths[p], (line - private["origin_zyx_mm"])[:, ::-1])
        assert q["phases"][p]["signal_fraction"] == 1
    assert q["branches"]["unanimous"] == 1
    assert q["branches"]["transported"] == 1
    (branch,) = private["branches"]
    for p, xyz in paths.items():
        np.testing.assert_array_equal(xyz[branch["root_index"]], branch["paths"][p][0])
    assert q["midpoint"]["trunk"]["mean_mm"] < 0.2
    assert q["midpoint"]["trunk"]["beats_both_endpoints"]
    assert not q["independent_midpoint"] and q["linear_supported"]
    assert_scalars(json.loads(json.dumps(q, allow_nan=False)))


@pytest.mark.parametrize(
    "mode", ["absent", "unstable", "exception", "broken_transport"]
)
def test_optional_branch_failures(ct, monkeypatch, mode):
    vol, pitch, hints = tubes()

    def propose(v, p, line, cut):
        if mode == "exception":
            raise ValueError("unavailable")
        if mode == "absent" or (mode == "unstable" and cut != 160):
            return []
        i = len(line) // 2
        return [(i, line[i] + np.array([[0, 0, 0], [0, -4, 0], [0, -7, 0]]))]

    def warp(a, b, line, p):
        if len(line) == 3:
            raise RuntimeError("arm cannot be transported")
        return line.copy(), np.zeros(len(line))

    monkeypatch.setattr(ct.arms, "propose", propose)
    monkeypatch.setattr(ct.phase, "warp_probe", warp)
    paths, private, q = ct.build(vol, pitch, hints)
    assert q["geometry_ok"] and len(paths) == 25 and not private["branches"]
    if mode == "broken_transport":
        assert q["branches"]["failed_transport"] == 1
    if mode == "exception":
        assert q["branches"]["failed_thresholds"] == 3


def test_midpoint_and_geometry_rejections(ct):
    line = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    paths, mid, geom = ct._grid({45: line, 57: line + 3, 69: line + 1}, np.zeros(3))
    assert geom["edge_check_passed"]
    assert not mid["no_worse_than_either"]
    assert set(mid) >= {"hold_45_mean_mm", "hold_69_mean_mm"}
    assert not set(mid) & {"hold_67_mean_mm", "hold_81_mean_mm"}
    paths, mid, geom = ct._grid({45: line, 57: -line, 69: -line}, np.zeros(3))
    assert not geom["edge_check_passed"]


@pytest.mark.parametrize(
    "bad", ["nan", "outside", "pitch", "grid", "phase", "degenerate", "float"]
)
def test_invalid_inputs(ct, bad):
    vol, pitch, hints = tubes()
    if bad == "nan":
        hints[0, 0] = np.nan
    elif bad == "outside":
        hints[1, 1] = -1
    elif bad == "pitch":
        pitch[1] = 0.0
    elif bad == "grid":
        vol[69] = vol[69][1:]
    elif bad == "phase":
        del vol[69]
    elif bad == "degenerate":
        hints[0] = hints[1]
    else:
        vol[45] = vol[45].astype("f")
    with pytest.raises(ValueError):
        ct.build(vol, pitch, hints)


def test_mip_half_open_roi(ct):
    v = np.zeros((4, 256, 256), np.int16)
    v[1, 20, 20] = 900
    v[2, 30, 30] = 900
    im = ct.mip(v, 1, 2, (10, 250, 10, 250))
    assert im.mode == "L" and im.size == (240, 240) and not im.info
    assert im.getpixel((10, 10)) == 255
    assert im.getpixel((20, 20)) < 20
    with pytest.raises(ValueError):
        ct.mip(v, 0, 5)
