"""Synthetic perspective tests for the in-memory CT camera diagnostic."""
import json
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from ctdr_pipeline.heart_mesh_motion.xa_ct_project import _ct_basis, _ct_render, ct_view
from ctdr_pipeline.heart_mesh_motion.xa_ct_joint import ct_repeat_check, joint_ct


def _scene():
    theta = .68
    a,b = np.sin(theta),np.cos(theta)
    cam = dict(u=[b,a,0.],v=[0.,0.,-1.],n=[a,-b,0.],
               source=[-810*a,810*b,0.], f=[4410.,4438.])
    rng = np.random.default_rng(88)
    centers = rng.uniform(-58,58,(180,1,3))
    pts = (centers+rng.normal(0,[1.9,2.,1.],(180,200,3))).reshape(-1,3).astype("f4")
    w = np.ones(len(pts),"f4")
    delta = np.array([12.,-8.,15.])
    raw = _ct_render((*pts.T,w), np.array(cam["f"])/4, delta)
    img = gaussian_filter(raw,1.1)
    cine = np.broadcast_to(np.repeat(np.repeat(1-img/img.max(),4,axis=0),4,axis=1),(10,512,512)).copy()
    pivot = np.array([28.,-90.,-254.])
    return pts@_ct_basis(cam)+pivot, w, pivot, cam, cine


def test_recovers_translation_without_modifying_original():
    xyz, w, center, cam, cine = _scene()
    source = np.array(cam["source"])
    stats, candidate = ct_view(xyz, w, center, cam, cine)
    translation = (np.array(candidate["source"])-source) @ _ct_basis(cam).T
    np.testing.assert_allclose(translation[:2], [12,-8], atol=.5)
    assert abs(translation[2]-15) <= 3
    assert stats["passed"] and stats["held_after"] > .95
    json.dumps(stats, allow_nan=False)
    np.testing.assert_array_equal(cam["source"], source)


def test_unseen_half_rejects_and_cannot_change_selected_translation():
    xyz, w, center, cam, cine = _scene()
    _, model = ct_view(xyz,w,center,cam,cine)
    cine[5:] = 1-cine[5:]
    stats, trial = ct_view(xyz,w,center,cam,cine)
    assert not stats["passed"] and stats["held_after"] < 0
    np.testing.assert_allclose(model["source"], trial["source"])


def test_geometry_and_point_splat():
    pts = np.array([[0.,0.,0.,1.],[8.,0.,0.,1.]])
    image = _ct_render(pts.T, np.array([810.,810.]), np.zeros(3))
    assert image.sum() == pytest.approx(2.)
    assert image[63,63] == image[64,72] == pytest.approx(.25)
    _, _, _, cam, _ = _scene()
    with pytest.raises(ValueError):
        _ct_basis(dict(cam, n=cam["u"]))


def test_same_angle_planes_and_reversed_shift():
    _, _, _, ref, _ = _scene()
    repeat = dict(ref, source=(np.array(ref["source"])+12*np.array(ref["u"])).tolist())
    offset = np.array([12*ref["f"][0]/810,0.])
    assert ct_repeat_check(ref,repeat,1.,offset)["iso_rms_px"] < 1.e-8
    assert ct_repeat_check(ref,repeat,1.,-offset)["best_plane_rms_px"] > 100.


def test_consistent_common_origin_without_artificial_baseline_change():
    xyz, w, center, cam, cine = _scene()
    cache = []
    v,_ = ct_view(xyz,w,center,dict(cam,series=1),cine,joint_data=cache)
    result, cameras = joint_ct(cache*3, [v]*3)
    assert result["background_pass"]
    assert all(t["residual_mm"] <= 1 for t in result["views"])
    assert len(cameras) == 3 and "source" not in json.dumps(result)
    anchored, warm = joint_ct(cache*3, [v]*3, anchor=2)
    assert anchored["views"][2]["residual_mm"] == 0.
    np.testing.assert_allclose(warm[2]["source"], np.array(cam["source"])+cache[0]["seeds"][0])
    with pytest.raises(ValueError):
        joint_ct(cache*3,[dict(v,passed=False)]*3,anchor=2)
