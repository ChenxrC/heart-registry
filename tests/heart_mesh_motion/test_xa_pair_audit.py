"""Partial pair diagnostics on artificial correspondences."""
import json
import numpy as np
import pytest
from ctdr_pipeline.heart_mesh_motion.xa_pair_audit import (
    cross_audit, plane_audit, signed_normal, root_audit,
)


def parallel():
    base=dict(u=[1.,0.,0.],v=[0.,1.,0.],n=[0.,0.,1.],f=[400.,400.],sid=950.)
    return [dict(base,source=[x,0.,-500.]) for x in (-80.,80.,10.)]


def scene():
    xyz=np.array([[-40,-10,4],[-25,50,6],[10,-60,8],[50,25,6]],float)
    cams=parallel()
    views=[]
    for c in cams:
        t=xyz-c["source"]
        views.append(255.5+400*t[:,:2]/t[:,2,None])
    return cams,xyz,views


def test_three_bone_test_does_not_fit_to_diagnostic_roots():
    cams,xyz,images=scene()
    true=np.stack(images[:2],axis=1)
    moved=true.copy()
    moved[:,0,1]+=22
    for n in (3,4):
        report,shift=cross_audit(cams[:2],moved[:n],{"test":true})
        np.testing.assert_allclose(shift,[0.,22.],atol=1e-9)
        assert report["after_loo"]["max_px"]<1e-9
        assert report["before"]["median_px"]==pytest.approx(22.)
        assert not report["applied"]
        check=report["independent"]["test"]
        assert check["worst_lower_bound_px"]==pytest.approx(11.)
        np.testing.assert_allclose(check["after_px"],22.)
        json.dumps(report,allow_nan=False)
    with pytest.raises(ValueError):
        cross_audit(cams[:2],moved[:2],{})


def test_holdout_not_trained_on_itself():
    cams,_,v=scene()
    pairs=np.stack(v[:2],axis=1)
    pairs[0,0,1]+=35
    info,_=cross_audit(cams[:2],pairs,{})
    assert info["after_loo"]["errors_px"][0]==pytest.approx(35.)
    pairs[2]=pairs[1]
    with pytest.raises(ValueError):
        cross_audit(cams[:2],pairs,{})


def test_plane_duplicate_counts_as_one_site():
    x=np.array([[40,50],[210,155],[206,154],[85,240.]])
    p=np.stack([x,x+[10,25]],axis=1)
    out=plane_audit(p)
    assert out["sites"]==3 and out["near"][0]["indices"]==[2,3]
    assert out["collapsed_loo"]["max_px"]<1e-9
    assert out["loo"]["similarity"]["median_px"]<1e-9
    assert out["decision"]=="consistent_2d_only"


def test_anchored_versus_free_roots():
    cams,xyz,v=scene()
    roots=np.stack(v,axis=1)[[0,-1]]
    arms=np.stack((roots,roots+5.),axis=2)
    info=root_audit(cams,v,xyz,arms)
    assert info["free_transfer_px"]<1e-8
    assert info["attached_transfer_px"]<.01
    assert np.max(info["branches"][0]["image_trunk_px"])<1e-8
    assert signed_normal(cams[:2],roots[:,:2])[0].shape==(2,)
