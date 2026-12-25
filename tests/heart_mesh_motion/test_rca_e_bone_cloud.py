"""Synthetic axial phantoms only. No patient data, camera model or landmarks."""
import json
from pathlib import Path

import numpy as np
import pytest

from tools import rca_e_bone_cloud as cloud


def test_axial_center_mass_and_full_resolution_in_stdin_module():
    # Only a posterior off-axis block survives. Even bounds align with 2x2 cells.
    space = {}
    exec(Path(cloud.__file__).read_text(encoding="utf8"), space)
    shape = (256, 512, 512)
    pitch = np.array([.625, .338, .338])
    data = np.zeros(shape, np.int16)
    data[28:216, 410:466, 160:236] = 800
    data[80:148, 200:296, 220:298] = 1100
    data[:, 242:256, 458:472] = 585
    data.flags.writeable = False
    xyz, w, stats = space["bone_cloud"](data, pitch)
    center = ((np.array([121.5, 437.5, 197.5]) - (np.array(shape)-1)/2)*pitch)[::-1]
    np.testing.assert_allclose(np.average(xyz.astype(float), weights=w, axis=0), center, atol=1e-4)
    expected = 188*56*76
    assert w.sum(dtype=float) == pytest.approx(expected*pitch.prod())
    assert stats["volume_ml"] == pytest.approx(expected*pitch.prod()/1000, abs=.0001)
    assert stats["voxels"] == expected
    assert stats["points"] == len(xyz) == len(w) <= 150000
    assert xyz.dtype == w.dtype == np.float32
    assert stats["status"] == "limited" and "single_dominant_region" in stats["warnings"]
    assert stats["regions"]["posterior"]["points"] == len(w)
    assert stats["rejected"]["tubular"] == 1
    json.dumps(stats, allow_nan=False)


def test_contrast_pool_calcium_and_outside_fov_do_not_supply_support():
    data = np.zeros((96, 180, 180), np.int16)
    # Enhanced chamber crossing the anterior gate, with a dense focus on its edge.
    data[10:85, 32:83, 54:113] = 540
    data[36:40, 32:35, 64:69] = 900
    data[30:34, 148:152, 111:115] = 1250
    data[:, :18, :18] = 990
    xyz, w, report = cloud.bone_cloud(data, (1., 1., 1.))
    assert xyz.shape == (0, 3) and w.shape == (0,)
    assert report["status"] == "empty" and report["retained"] == 0
    counts = report["grid_counts"]
    assert counts["dense"] > counts["in_wall"] > counts["outside_pool"]
    assert report["rejected"]["small"] >= 1
    json.dumps(report, allow_nan=False)


def test_wall_and_posterior_shells_survive_with_clear_center_and_bilateral_labels():
    data = np.zeros((96, 180, 180), np.int16)
    data[10:70, 15:23, 72:108] = 730
    data[10:70, 17:21, 75:105] = 65
    data[26:78, 135:157, 58:92] = 720
    data[26:78, 138:154, 61:89] = 100
    data[40:46, 79:107, 14:19] = 795
    data[56:62, 79:107, 161:166] = 795
    xyz, w, stats = cloud.bone_cloud(data, [1, 1, 1])
    assert stats["status"] == "ok" and stats["retained"] == 4
    assert stats["regions"]["left_wall"]["points"] == np.count_nonzero(xyz[:, 0] > 65)
    assert stats["regions"]["right_wall"]["points"] == np.count_nonzero(xyz[:, 0] < -65)
    assert sum(r["points"] for r in stats["regions"].values()) == len(w)
    assert all(r["volume_ml"] > 0 for r in stats["regions"].values())
    assert np.all(w > 0)


def test_adaptive_grid_preserves_signal_and_centroid():
    xyz = np.indices((65, 60, 45)).reshape(3, -1).T.astype(np.float32) - 30
    w = np.linspace(.1, .95, len(xyz), dtype=np.float32)
    loc, mass, edge = cloud._eb_bins(xyz, w, 1.)
    assert len(mass) <= 150000 and edge > 1.
    assert mass.sum(dtype=float) == pytest.approx(w.sum(dtype=float))
    np.testing.assert_allclose(np.average(loc.astype(float), axis=0, weights=mass),
                               np.average(xyz.astype(float), axis=0, weights=w), atol=1.e-5)


def test_invalid_input_rejected_and_empty_field_is_finite():
    data = np.zeros((16, 32, 32), np.int16)
    with pytest.raises(ValueError):
        cloud.bone_cloud(data.astype(np.uint16), [1, 1, 1])
    with pytest.raises(ValueError):
        cloud.bone_cloud(data, [1, np.nan, 1])
    xyz, w, report = cloud.bone_cloud(data, [1, 1, 1])
    assert xyz.shape == (0, 3) and w.shape == (0,)
    assert report["status"] == "empty"
    json.dumps(report, allow_nan=False)
