"""Synthetic fixed-topology coronary tree. No patient data or disk I/O."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tools import rca_g_forest_mesh as mesh


R = Rotation.from_rotvec([1.2, -0.9, 2.0]).as_matrix()
T = np.array([13.0, -7.0, 0.45])


def synthetic():
    def line(a, b, n):
        return np.linspace(a, b, n)

    reference = {
        "M": line([0, 0, 0], [12, 0, 0], 31),
        "D1": line([12, 0, 0], [16, 0, 2], 13),
        "B1": line([4, 0, 0], [6, 8, 1], 21),
        "B2": line([8, 0, 0], [12, -5, -1], 18),
    }
    roots = {"D1": 30, "B1": 10, "B2": 20}
    radii = {"M": 1.15, "D1": 0.85, "B1": 0.65, "B2": 0.65}

    def bend(x):
        return x + np.sin(x[:, 0:1] * 0.29) * np.array([0.25, -0.1, 0.7])

    motion = {k: np.stack([x, x @ R + T, bend(x)]) for k, x in reference.items()}
    return reference, motion, roots, radii


@pytest.fixture(scope="module")
def surface():
    return mesh.build(*synthetic())


def test_single_manifold_and_shared_forks(surface):
    qc = surface["qc"]
    json.dumps(qc, allow_nan=False)
    x, f = surface["reference"], surface["faces"]
    assert qc["reference"]["euler"] == 2
    assert qc["root_gap_max_mm"] == 0
    assert qc["reference"]["connected"] and qc["reference"]["watertight"]
    assert qc["reference"]["vertices"] == len(x) <= 30000
    assert 2 * len(x) - 4 == len(f)
    assert set(surface["labels"]) == set(range(len(surface["ids"])))
    assert surface["ids"] == ["M", "D1", "B1", "B2"]
    labels = surface["labels"][f]
    for k in (1, 2, 3):
        assert ((labels == k).any(1) & (labels == 0).any(1)).any()
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    assert set(map(tuple, edges)) == set(map(tuple, edges[:, ::-1]))
    assert len(set(map(tuple, edges))) == len(edges)


def test_known_rigid_motion_and_smooth_bend(surface):
    x, y = surface["reference"], surface["vertices"]
    qc = surface["qc"]
    np.testing.assert_allclose(y[0], x, rtol=0, atol=2e-6)
    np.testing.assert_allclose(y[1], x @ R + T, rtol=0, atol=3e-6)
    assert qc["frames"][1]["after"]["strain_max_pct"] < 0.01
    assert np.max(np.linalg.norm(y[2] - x, axis=1)) > 0.5
    assert 0 < qc["energy_after_mm2"] < qc["energy_before_mm2"]
    assert qc["after"]["max_reversed_faces"] == 0
    assert qc["after"]["max_degenerate_faces"] == 0
    assert qc["after"]["area_min_ratio"] > 0.5
    assert qc["after"]["area_max_ratio"] < 1.5
    assert qc["after"]["max_intersection_pairs"] == 0
    assert qc["reference"]["intersection_pairs"] == 0
    assert qc["anchor_max_mm"] < 0.25 * min(synthetic()[3].values())
    truth = x + np.sin(x[:, 0:1] * 0.29) * np.array([0.25, -0.1, 0.7])
    err = np.linalg.norm(y[2] - truth, axis=1)
    assert np.mean(err) < 0.12
    assert np.percentile(err, 95) < 0.3
    assert np.max(err) < 0.5
    assert qc["after"]["max_strain_pct"] < qc["before"]["max_strain_pct"]
    audit = mesh.quality(x, surface["faces"].astype(np.uint32), y)
    assert audit["summary"] == qc["after"]


def test_audit_rejects_invalid_topology_and_identifies_reflection(surface):
    x, f = surface["reference"], surface["faces"]
    with pytest.raises(ValueError, match="Open"):
        mesh.quality(x, f[:-1], x[None])
    with pytest.raises(ValueError, match="inward"):
        mesh.quality(x, f[:, ::-1], x[None])
    audit = mesh.quality(x, f, x[None] * [1, -1, 1])
    assert audit["summary"]["max_reversed_faces"] > 0
    assert audit["summary"]["volume_ratio_min"] == pytest.approx(-1)


@pytest.mark.parametrize(
    "second,expected",
    [
        ([[0.25, 0.25, -1], [0.25, 0.25, 1], [1.0, 1.0, 1]], 1),
        ([[0.5, 0.5, 0], [2.0, 0.25, 0], [0.8, 0.8, 0]], 1),
        ([[0.8, 0.8, 0], [2.0, 0.25, 0], [0.25, 2.0, 0]], 0),
        ([[0.1, 0.1, 0.01], [0.2, 0.1, 0.01], [0.3, 0.3, 0.01]], 0),
    ],
)
def test_triangle_pair_screen(second, expected):
    x = np.vstack([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], second])
    f = np.array([[0, 1, 2], [3, 4, 5]])
    assert mesh._intersections(x, f) == expected


@pytest.mark.parametrize(
    "bad", ["root", "gap", "nan", "zero", "shape", "missing", "radius"]
)
def test_input_validation(bad):
    x, y, roots, radii = synthetic()
    if bad == "root":
        roots["B2"] = -1
    if bad == "gap":
        y["B1"][1, 0, 0] += 1
    if bad == "nan":
        x["M"][4, 0] = np.nan
    if bad == "zero":
        x["D1"][3] = x["D1"][2]
    if bad == "shape":
        y["B2"] = y["B2"][:-1]
    if bad == "missing":
        del y["D1"]
    if bad == "radius":
        radii["B2"] = 0
    with pytest.raises(ValueError):
        mesh.build(x, y, roots, radii)
