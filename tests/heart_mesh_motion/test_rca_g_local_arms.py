"""Synthetic centreline mechanics only."""

import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist

from tools.rca_g_local_arms import geometry, transport


TRUNK = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [4.0, 0, 0]])
ARM = np.array([[0.0, 0, 0], [0.0, 1, 1], [1.0, 3, 1], [0.0, 4, -2]])


@pytest.mark.parametrize("i", [0, np.int64(2), 3])
def test_endpoint_and_collinear_transport_is_rigid_without_axial_twist(i):
    turn = Rotation.from_rotvec([0, 0, np.pi / 2])
    q = turn.apply(TRUNK) * 1.4 + [4.0, -1.0, 2.0]
    a = ARM + TRUNK[i]
    a.flags.writeable = False
    moved = transport(TRUNK, q, a, i)
    np.testing.assert_array_equal(moved[0], q[i])
    np.testing.assert_allclose(moved, turn.apply(ARM) + q[i], atol=1.0e-12)
    np.testing.assert_allclose(pdist(moved), pdist(a))


def test_local_bisector_ignores_resampling_and_far_trunk_changes():
    p = np.array([[-3.0, 0, 0], [-1, 0, 0], [0, 0, 0], [0, 4, 0], [0, 6, 0]])
    q = np.array([[-12.0, 3, 1], [0, -6, 0], [0, 0, 0], [-2, 0, 0], [0, 8, 8]])
    expected = np.column_stack([-ARM[:, 1], ARM[:, 0], ARM[:, 2]])
    np.testing.assert_allclose(transport(p, q, ARM, 2), expected, atol=1.0e-12)


def test_pure_translation_and_antiparallel_tangent():
    delta = np.array([0.5, -2, 9.0])
    np.testing.assert_allclose(transport(TRUNK, TRUNK + delta, ARM, 0), ARM + delta)
    q = -TRUNK + delta
    attached = np.vstack([ARM, [2.0, 0.0, 0.0]])
    a = transport(TRUNK, q, attached, 0)
    np.testing.assert_allclose(a[-1], q[2])
    np.testing.assert_allclose(a, transport(TRUNK, q, attached, 0))
    np.testing.assert_allclose(pdist(a), pdist(attached))
    assert np.linalg.det(a[1:4] - a[0]) == pytest.approx(
        np.linalg.det(ARM[1:] - ARM[0])
    )
    assert geometry(TRUNK, q)["max_tangent_deg"] == pytest.approx(180.0)
    assert geometry(TRUNK, q)["nonrigid_rms_mm"] < 1.0e-12


def test_signed_total_length_absolute_strain_and_rank_one_rms():
    q = TRUNK.copy()
    q[:, 0] = [0.0, 1.0, 2.2, 3.2]
    report = geometry(TRUNK, q)
    assert report == pytest.approx(
        dict(
            max_mm=0.8,
            length_change_pct=-20.0,
            strain_p95_pct=47.0,
            strain_max_pct=50.0,
            max_tangent_deg=0.0,
            nonrigid_rms_mm=np.std([0.0, 0.0, 0.2, -0.8]),
        )
    )
    assert all(type(v) is float for v in report.values())
    json.dumps(report, allow_nan=False)


def test_kabsch_removes_arbitrary_rigid_motion_but_not_reflection():
    p = np.array(
        [[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]]
    )
    q = Rotation.from_rotvec([-0.3, 0.2, 1.0]).apply(p) + [14.0, 2.0, -6.0]
    stats = geometry(p, q)
    assert stats["nonrigid_rms_mm"] < 1.0e-12
    assert stats["strain_max_pct"] < 1.0e-10
    assert stats["max_mm"] > 10.0
    assert geometry(p, p * [-1, 1, 1])["nonrigid_rms_mm"] == pytest.approx(2.0)


@pytest.mark.parametrize("root", [-1, 4, True, np.bool_(True), 0.5])
def test_root_must_be_an_in_range_integer(root):
    with pytest.raises(ValueError):
        transport(TRUNK, TRUNK, ARM, root)


@pytest.mark.parametrize(
    "bad", [TRUNK[:1], TRUNK[:-1], TRUNK[:, 0], TRUNK * np.nan, np.zeros_like(TRUNK)]
)
def test_invalid_or_degenerate_correspondence_rejected(bad):
    with pytest.raises(ValueError):
        geometry(TRUNK, bad)
    with pytest.raises(ValueError):
        transport(bad, TRUNK, ARM, 0)


def test_undefined_cusp_and_detached_or_repeated_branch_rejected():
    cusp = TRUNK.copy()
    cusp[2] = cusp[0]
    # Edge directions are measurable even when the vertex bisector is not.
    assert geometry(TRUNK, cusp)["max_tangent_deg"] == pytest.approx(180.0)
    with pytest.raises(ValueError, match="cusp"):
        transport(TRUNK, cusp, ARM + TRUNK[1], 1)
    with pytest.raises(ValueError, match="Detached"):
        transport(TRUNK, TRUNK, ARM, 1)
    with pytest.raises(ValueError, match="Repeated"):
        transport(TRUNK, TRUNK, np.zeros_like(ARM), 0)
