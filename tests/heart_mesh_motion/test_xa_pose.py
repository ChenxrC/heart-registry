"""Controlled detector offsets and fail-closed cases for XA calibration."""
import json

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion.xa_pose import POSE_EDGES, fit_pose, pose_check, _pose_split
from ctdr_pipeline.heart_mesh_motion.xa_pose_sim import simulated_points, simulate_pose
from experiments.heart_mesh_dynamic.probes.next_calibrate import nominal
from ctdr_pipeline.heart_mesh_motion.paired_vessel import focal
from ctdr_pipeline.heart_mesh_motion.xa_epipolar_probe import support_probe


@pytest.fixture
def cams():
    cameras = [nominal(dict(primary=a, secondary=b, sid=1070., sod=810., spacing=[.25, .26]),
                       np.zeros(3)) for a,b in [(39.,.2), (-31.,.7), (18.,22.)]]
    return [dict(source=c.source_lps_mm.tolist(), n=c.n_lps.tolist(), u=(-c.u_lps).tolist(),
                 v=c.v_lps.tolist(), f=focal(c).tolist(), sid=1070.) for c in cameras]


def fake(cams, scale=34, n=160, delta=None):
    if delta is None:
        delta = np.array([[0., 0.], [17., -20.], [-25., 38.]])
    xyz = np.random.default_rng(473).uniform(-scale, scale, (n, 3))
    p = simulated_points(cams, delta, xyz)
    return {ij:p[:,ij,:].copy() for ij in POSE_EDGES}, p, delta


def test_recovers_known_offsets_and_held_landmarks(cams):
    edges, _, delta = fake(cams)
    result, offset = fit_pose(cams, edges)
    assert result["status"] == "background_pass" and result["rank"] == 4
    np.testing.assert_allclose(offset, delta, atol=1.e-6)
    pts = simulated_points(cams, delta, np.array([[3,4,5], [9,8,-3]])).transpose(1,0,2)
    assert min(r["error_px"] for r in pose_check(cams, pts, np.zeros((3,2)))) > 10
    assert max(r["error_px"] for r in pose_check(cams, pts, offset)) < 1.e-5
    json.dumps(result, allow_nan=False)


def test_one_missing_pair_and_low_spread(cams):
    edges, _, _ = fake(cams)
    edges[0,2] = np.empty((0,2,2))
    result, offset = fit_pose(cams, edges)
    assert result["status"] == "insufficient_matches" and offset is None
    result, offset = fit_pose(cams, fake(cams, scale=7)[0])
    assert offset is None and result["status"] == "poor_coverage"
    edges[0,1][0,0,1] = np.nan
    with pytest.raises(ValueError):
        fit_pose(cams, edges)


def test_rejects_held_only_corruption(cams):
    edges, _, _ = fake(cams)
    tr, te = _pose_split(edges)
    te[0,1][:,1,1] += 28
    result, offset = fit_pose(cams, {k:np.concatenate([tr[k], te[k]]) for k in POSE_EDGES})
    assert offset is None and result["status"] == "held_inconsistent"


def test_nominal_data_does_not_trigger_a_correction(cams):
    edges, _, _ = fake(cams, delta=np.zeros((3,2)))
    result, offset = fit_pose(cams, edges)
    assert offset is None and result["status"] == "no_clear_gain"


def test_simulation_has_fresh_noisy_test_and_bad_pairs(cams):
    x = simulate_pose(cams, 20261101, 120)
    assert x["status"] == "background_pass"
    assert x["target_before_px"] > x["target_after_px"] and x["target_after_px"] < 5
    assert x["after_3d_mm"] < x["before_3d_mm"]


def test_mode_probe_refits_each_permutation_and_detects_structure(cams):
    p = fake(cams)[0][0,1]
    control = support_probe(cams[:2], p, repeats=199)
    assert control["hits"] >= .8*control["held"] and control["tail"] == .005
    newer = p.copy()
    newer[:,1,1] += 35
    assert support_probe(cams[:2], p, repeats=199, evaluation=newer)["hits"] == 0
    p[:,1] = np.random.default_rng(42).permutation(p[:,1])
    assert support_probe(cams[:2], p, repeats=199)["tail"] > .01
    assert support_probe(cams[:2], p[:7])["tail"] is None
