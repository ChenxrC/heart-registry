"""Static-landmark reprojection checks. All data are mathematical phantoms."""
import json

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import xa_bone_review_fit as fit
from ctdr_pipeline.heart_mesh_motion.xa_phase_compare import _project_pair


def _camera(primary, secondary):
    a, b = np.radians([primary, secondary])
    n = np.array([np.sin(a), -np.cos(a)*np.cos(b), np.cos(a)*np.sin(b)])
    u = np.array([np.cos(a), np.sin(a)*np.cos(b), -np.sin(a)*np.sin(b)])
    v = np.array([0., -np.sin(b), -np.cos(b)])
    return dict(n=n, u=u, v=v, f=[4400.,4400.], sid=1150., source=-810*n)


def _observe(cams, xyz):
    obs = []
    for cam in cams:
        rel = xyz-cam["source"]
        xy = rel@np.array([cam["u"],cam["v"]]).T
        obs.append(255.5+xy*cam["f"]/(rel@cam["n"])[:,None])
    return np.stack(obs,axis=1)


@pytest.fixture
def scene():
    cams = [_camera(40.,0.), _camera(-30.,.5), _camera(18.,22.)]
    xyz = np.array([[-26.,-12.,-24.], [24.,-17.,-25.], [22.,14.,25.],
                    [-26.,17.,21.], [11.,-27.,20.], [-14.,23.,-23.]])
    return cams,xyz


def _delta(cams, ref=2):
    b = fit.bone_shift_basis(cams,ref)
    return (b @ np.array([11.,-14.,18.])).reshape(3,2)


@pytest.mark.parametrize("ref", [0,1,2])
@pytest.mark.parametrize("count", [4,6])
def test_restricted_basis_excludes_depth_and_recovers_visible_shifts(scene,ref,count):
    cams,xyz = scene
    b = fit.bone_shift_basis(cams,ref)
    eps = .0001
    zero = np.zeros((1,3))
    weak = (_observe(cams,zero+eps*cams[ref]["n"])-_observe(cams,zero))/eps
    np.testing.assert_allclose(b.T@weak.ravel(),0.,atol=1.e-6)
    np.testing.assert_allclose(b.T@b,np.eye(3),atol=1.e-12)
    truth = _delta(cams,ref)
    marks = _observe(cams,xyz[:count])+truth
    stats, delta = fit.fit_bone_review(cams,marks,reference=ref)
    assert stats["status"]=="candidate" and stats["rank"]==3
    assert stats["worst_axis_px_per_px"]<1<stats["full_worst_axis_px_per_px"]
    assert stats["loo_improved"]==count
    assert stats["loo_after_px"]<.02 and stats["loo_before_px"]>2.
    np.testing.assert_allclose(delta,truth,atol=.01)
    np.testing.assert_array_equal(delta[ref],np.zeros(2))
    json.dumps(stats,allow_nan=False)
    for out in stats["loo_views"]:
        assert set(out)=={"before_px","after_px"}
    np.testing.assert_array_equal(marks,_observe(cams,xyz[:count])+truth)


def test_holdout_does_not_reuse_training_points_or_start_from_full_solution(scene,monkeypatch):
    cams,xyz = scene
    marks = _observe(cams,xyz)+_delta(cams)+np.random.default_rng(31).normal(0,.6,(6,3,2))
    subsets = []
    original = fit._fit

    def trace(cameras, train, basis, reference):
        subsets.append(train.copy())
        return original(cameras,train,basis,reference)

    monkeypatch.setattr(fit,"_fit",trace)
    stats, delta = fit.fit_bone_review(cams,marks)
    assert len(subsets)==7 and stats["status"]=="candidate"
    assert np.linalg.norm(delta-_delta(cams))<2.
    for i,train in enumerate(subsets[1:]):
        np.testing.assert_array_equal(train,np.delete(marks,i,axis=0))
    np.testing.assert_allclose(stats["loo_views"][2]["before_px"],
                               np.median([np.linalg.norm(_project_pair(cams,m)[0]) for m in marks]))


def test_rejects_inadequate_support_and_bad_junction(scene):
    cams,xyz = scene
    p = _observe(cams,xyz)+_delta(cams)
    duplicate = p.copy()
    duplicate[2,1] = duplicate[1,1]
    inconsistent = p.copy()
    inconsistent[1,0] += [20,30]
    collinear = p.copy()
    collinear[:,2,1] = 126.
    for data,status in [([], "insufficient_landmarks"), (p[:3],"insufficient_landmarks"),
                        (duplicate,"poor_coverage"),(collinear,"poor_coverage"),
                        (inconsistent,"held_inconsistent"),(_observe(cams,xyz),"no_clear_gain")]:
        stats, delta = fit.fit_bone_review(cams,data)
        assert stats["status"]==status and delta is None
        json.dumps(stats,allow_nan=False)


def test_rejects_degenerate_cameras_and_sensitive_mode(scene):
    cams,xyz = scene
    bad = [cams[0], cams[0], cams[2]]
    with pytest.raises(ValueError):
        fit.bone_shift_basis(bad)
    stats, delta = fit.fit_bone_review(bad,_observe(bad,xyz))
    assert stats["status"]=="invalid_geometry" and delta is None
    # Highly anisotropic reference sampling weakens an additional direction.
    skew = [*cams[:2],dict(cams[2],f=[4400.,400.])]
    stats, delta = fit.fit_bone_review(skew,_observe(skew,xyz*[1.,1.,1.6]))
    assert stats["status"]=="noise_sensitive" and delta is None
    assert stats["worst_axis_px_per_px"]>5.


def test_invalid_input_rejected(scene):
    cams,xyz = scene
    p = _observe(cams,xyz)
    for data in [p[:,:2], np.vstack([p,p]), p+512., p*np.nan]:
        with pytest.raises(ValueError):
            fit.fit_bone_review(cams,data)
    with pytest.raises(ValueError):
        fit.fit_bone_review(cams,p,reference=-1)
