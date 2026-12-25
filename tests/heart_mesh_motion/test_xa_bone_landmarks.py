"""Known in-plane shifts and negative controls for the local DRR checks."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from ctdr_pipeline.heart_mesh_motion import xa_bone_landmarks as lm, xa_ct_project


def phantom():
    rng = np.random.default_rng(88)
    centers = rng.uniform(-58,58,(180,1,3))
    samples = (centers + rng.normal(0,[1.9,2.,1.],(180,200,3))).reshape(-1,3)
    return xa_ct_project._ct_render((*samples.T,np.ones(len(samples))),
                                    np.array([4410.,4438.])/4,np.array([12.,-8.,15.]))


def displaced(raw, vector=(2.,-1.)):
    return shift(raw,vector,order=1,mode="constant")


def cine(raw):
    img = gaussian_filter(raw,1.1)
    native = (1-img/max(img.max(),1.e-6)).repeat(4,axis=0).repeat(4,axis=1)
    return np.broadcast_to(native,(10,512,512)).copy()


def test_known_shift_with_perturbed_second_pose_and_summary_only():
    raw = phantom()
    frames = cine(displaced(raw))
    before = frames.copy()
    stats = lm.bone_landmarks(frames,raw,displaced(raw,(.5,-.7)))
    np.testing.assert_array_equal(frames,before)
    assert stats["passed"] and stats["supported"] and stats["status"]=="shift_supported"
    assert stats["corners"]>=stats["candidates"]>=stats["temporal"]>=stats["verified"]>=7
    assert stats["inliers"]>=4 and stats["held"]>=3
    assert min(stats["fit_quadrants"],stats["held_quadrants"])>=3
    assert stats["shift_px"]==pytest.approx(4*np.sqrt(5),abs=.55)
    assert stats["held_before_px"]>8 and stats["held_after_px"]<1
    assert stats["held_p90_px"]<2
    assert all(type(x) in (str,bool,int,float) for x in stats.values())
    json.dumps(stats,allow_nan=False)


def test_aligned_case_does_not_request_movement():
    raw = phantom()
    result = lm.bone_landmarks(cine(raw),raw,raw)
    assert result["supported"] and not result["passed"]
    assert result["status"]=="no_clear_gain" and result["held_before_px"]<1.


def test_changed_late_frames_or_pose_reject_without_changing_training():
    raw = phantom()
    frames = cine(displaced(raw))
    late_change = frames.copy()
    late_change[5:] = 1-late_change[5:]
    baseline = lm.bone_landmarks(frames,raw,raw)
    for x,alt in [(late_change,raw),(frames,raw[::-1])]:
        stats = lm.bone_landmarks(x,raw,alt)
        assert not stats["passed"] and not stats["supported"]
        for key in ("shift_px","fit","inliers","candidates"):
            assert stats[key]==baseline[key]


def test_unrelated_repeated_texture_single_edge_and_blank():
    raw = phantom()
    repeated = np.tile(raw[24:40,24:40],(8,8))
    edge = np.zeros_like(raw)
    edge[:,64:] = 1.
    blank = np.zeros_like(raw)
    for x,d in [(raw[::-1],raw),(repeated,repeated),(edge,edge),(blank,blank)]:
        result = lm.bone_landmarks(cine(x),d,d)
        assert not result["supported"] and not result["passed"]
        json.dumps(result,allow_nan=False)


def test_small_region_and_reversed_holdout():
    points = np.array([[18,20],[18,78],[91,80],[90,30],[32,45],[57,85]])
    train = [(p,np.array([2.,-1.])) for p in points]
    reversed_hold = [(p,np.array([-2.,1.])) for p in points]
    assert lm._bl_assess({},train,reversed_hold)["status"]=="inconsistent_holdout"
    poor = [(p/4,d) for p,d in train]
    assert lm._bl_assess({},poor,train)["status"]=="unstable_fit"
    assert lm._bl_assess({},train,poor)["status"]=="insufficient_holdout"


def test_single_file_server_mode_and_invalid_inputs():
    ns = {"__package__":None}
    for mod in (xa_ct_project,lm):
        exec(Path(mod.__file__).read_text(encoding="utf8"),ns)
    raw = phantom()
    frames = cine(displaced(raw))
    assert ns["bone_landmarks"](frames,raw,raw)["passed"]
    for x,d,a in [(frames[:4],raw,raw),(frames,raw[:90],raw),
                  (frames,raw,raw-1),(frames,raw,np.full_like(raw,np.nan))]:
        with pytest.raises(ValueError):
            lm.bone_landmarks(x,d,a)
