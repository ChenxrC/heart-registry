"""Research-only temporal matching and aggregation checks on synthetic signals."""
import json
import numpy as np
import pytest
from ctdr_pipeline.heart_mesh_motion.xa_phase_compare import (
    align_three, _paired_comparison, _project_pair, _metrics, _summarize,
)
from ctdr_pipeline.heart_mesh_motion.three_view_landmark import predict, project
from ctdr_pipeline.heart_mesh_motion.paired_vessel import focal
from experiments.heart_mesh_dynamic.probes.next_calibrate import nominal


def signal(offset):
    y = np.array([0,-3,-15,-4,10,18,13,6,0,-4,-14,-1,6,14,10,4,1,-1,-12,-3,13,18,15,3,0.])
    power = np.r_[np.zeros(offset), np.ones(len(y))]
    y = np.r_[np.zeros(offset), y]
    return dict(power=power, dy=np.diff(y), similarity=np.exp(-((y[None]-y[:, None])/12)**2))


def test_cycle_alignment_recovers_known_offsets_and_rejects_flat_signal():
    ms = [signal(i) for i in [0, 4, 1]]
    rows, stats = align_three(ms)
    assert rows == [(i, i+4, i+1) for i in range(1, 24)]
    assert stats["recurrence_frames"] == [8, 8, 8]
    local, stats = align_three(ms, anchors=(12, 16, 13))
    assert local == [(i, i+4, i+1) for i in range(7, 18)]
    assert stats["eligible"] == [11, 11, 11]
    ms[2]["similarity"][:] = 1
    assert align_three(ms)[0] == []
    ms[2]["power"][:] = 0
    assert align_three(ms)[0] == []


def test_paired_only_uses_common_available_reference_times():
    runs = [dict(n=5)]*3
    def score(t):
        return dict(p1_px=t[1], p2_px=None, frozen_shift_p1_px=None, refit_p2_p1_px=None)
    stats = _paired_comparison([(1, 1, 1), (2, 3, 1), (4, 4, 2)], [0, 1, 0], runs, score)
    assert stats["p2_px"]["n"] == 0
    assert stats["p1_px"] == dict(n=2, fixed_median_px=2.5, dtw_median_px=2.,
                                  median_gain_px=.5, improved=1, tied=1)


def test_native_projection_matches_existing_model_and_filters_missing_tracks():
    cams = [nominal(dict(primary=a, secondary=b, sid=1070., sod=810., spacing=[.25, .26]),
                    np.zeros(3)) for a,b in [(39.,.2), (-31.,.7), (18.,22.)]]
    native = [dict(source=c.source_lps_mm.tolist(), n=c.n_lps.tolist(), u=(-c.u_lps).tolist(),
                   v=c.v_lps.tolist(), f=focal(c).tolist(), sid=1070.) for c in cams]
    clicks = np.asarray([[112., 196.], [161., 236.], [108., 249.]])
    err, gap = _project_pair(native, clicks)
    fit = predict(cams[:2], clicks[:2])
    np.testing.assert_allclose(err, project(cams[2], fit["xyz_model_mm"])[0]-clicks[2], atol=1e-7)
    assert gap == pytest.approx(fit["gap_model_mm"])
    runs = [dict(anchor=1, tracks=[[dict(ok=True, xy=p), dict(ok=False, xy=None)]],
                 motion=dict(drift=[dict(ok=False)])) for p in clicks]
    m = _metrics(native, runs, (0,0,0), -err)
    assert m["frozen_shift_p1_px"] == 0 and m["refit_p2_p1_px"] is None
    assert _metrics(native, runs, (0,0,0), -err, True) is None
    assert _summarize([m])["p2_px"]["count"] == 0
    json.dumps(m, allow_nan=False)
