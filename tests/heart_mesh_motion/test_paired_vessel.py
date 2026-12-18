from dataclasses import replace

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from experiments.heart_mesh_dynamic.probes.rca_wire import verify_tube


def cameras():
    a = CameraData(
        [0, 0, -100],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 100],
        [128, 128],
        [0.5, 0.5],
        (256, 256),
        {},
    )
    b = CameraData(
        [-100, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
        [100, 0, 0],
        [128, 128],
        [0.5, 0.5],
        (256, 256),
        {},
    )
    return a, b


def test_ray_intersection_with_asymmetric_depth_and_offset():
    a, b = cameras()
    p = np.array([[-3.0, 1.0, 0.0], [1.0, 2.0, -5.0], [8.0, 2.0, 10.0]])
    u, v = project_lps(p, a)[0], project_lps(p, b)[0]
    tri, gap = pv.midpoint(a, b, u, v)
    np.testing.assert_allclose(tri, p, atol=1e-10)
    np.testing.assert_allclose(gap, 0, atol=1e-10)
    with pytest.raises(ValueError, match="angular"):
        pv.midpoint(a, a, u, u)
    with pytest.raises(ValueError, match="behind"):
        pv.midpoint(a, replace(b, source_lps_mm=[100, 0, 0], detector_center_lps_mm=[300, 0, 0]), u, v)


def test_trace_stays_connected_and_avoids_false_branch():
    mask = np.zeros((60, 60), bool)
    mask[30, 3:54] = True
    mask[30:50, 20] = True
    anchors = [[4, 30], [20, 30], [52, 30]]
    t = pv.trace_trunk(mask, mask, anchors)
    assert np.all(t["xy"][:, 1] == 30) and len(t["xy"]) == 49
    a, b = pv.paired_samples([t, t])
    np.testing.assert_allclose(a, b)
    assert np.all(np.diff(a[:, 0]) > 0)
    with pytest.raises(ValueError, match="reversal"):
        pv.trace_trunk(mask, mask, [[4, 30], [20, 46], [52, 30]])
    mask[30, 32] = False
    with pytest.raises(ValueError):
        pv.trace_trunk(mask, mask, anchors)


def test_virtual_wire_clearance_and_overlap():
    s = np.linspace(0, 1, 150)
    line = np.column_stack((s * 50, s * 10, s**2))
    r = np.ones(len(s))
    assert verify_tube(line, r)["remote_overlap_pairs"] == 0
    with pytest.raises(ValueError):
        verify_tube(line, r * 0.4)
    loop = np.column_stack((np.sin(s * 2 * np.pi) * 10, np.cos(s * 2 * np.pi) * 10, s * 0.02))
    with pytest.raises(ValueError):
        verify_tube(loop, r)


def test_joint_fit_uses_both_views_and_recovers_known_curve():
    cams = cameras()
    t = np.linspace(0, 1, 65)
    truth = np.column_stack((12 * t - 6, 4 * np.sin(3 * t), 5 * np.cos(3 * t)))
    pairs = [project_lps(truth, c)[0] for c in cams]
    traces = [dict(smoothed=xy, xy=xy, s=pv.arclength(xy), radii=np.full(len(xy), 4.0)) for xy in pairs]
    start = truth + [0.8, -0.7, 0.6]
    fitted, stats = pv.refine(start, cams, traces, pairs)
    assert stats["converged"] and stats["final"] < stats["initial"]
    # The optimizer slides samples along the line. Compare equal arc fractions,
    # matching the representation exported to the wire simulation.
    assert np.mean(np.linalg.norm(pv.sample_path(fitted) - pv.sample_path(truth), axis=1)) < 0.1
    metrics, r = pv.metrics_and_radii(fitted, cams, traces)
    assert max(m["p95_px"] for m in metrics) < 0.5
    assert (r > 0.7).all()
