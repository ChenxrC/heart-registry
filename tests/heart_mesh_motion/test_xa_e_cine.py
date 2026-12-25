"""Synthetic-only CTA raster and short motion controls."""
import sys
from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def cine(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/"tools"))
    import rca_e_cine,rca_e_short_motion,rca_e_report_cine
    return rca_e_cine,rca_e_short_motion,rca_e_report_cine


def test_verify_full_unscaled(cine):
    ct,_,_=cine
    stack=np.random.default_rng(21).integers(0,256,(9,512,512),dtype=np.uint8)
    crop=np.ceil(stack[:,48:416,34:402].astype(float)*850/255).astype(np.int16)-120
    ct.compare_crop(stack,crop)
    with pytest.raises(ValueError):
        ct.compare_crop(stack[::-1],crop)
    with pytest.raises(ValueError):
        ct.compare_crop(np.roll(stack,1,axis=1),crop)


def test_markers_axial_only(cine):
    ct,_,_=cine
    pts=np.array([[40,110,100],[41,110,110]])
    arm=np.array([False,True])
    def mark(index):
        return np.asarray(ct.marks(pts,arm,40,np.array([40.1,110,100]),index))
    assert (mark(0)[158,135]==[32,221,198,240]).all()
    assert (mark(1)[158,145]==[255,165,34,240]).all()
    assert mark(0)[...,3].sum()>mark(1)[...,3].sum()
    assert not mark(2).any()


def test_relative_timing(cine):
    _,_,report=cine
    dtw={"views":{"S5":{"recurrence_frames":7,"frame_ms":133.333}}}
    assert report.timing(dtw)[0]==pytest.approx(653.33)
    dtw["views"]["S5"]["recurrence_frames"]=None
    assert report.timing(dtw)[0]==690


def test_holdout_motion_and_no_unsupported_fit(cine):
    _,mm,_=cine
    n=15
    q=np.tile([1.,0.],(n,1))
    ok=np.ones(n,bool)
    tr=[(q*i,ok,.92) for i in [-2,-1,1,2]]
    out=mm.evaluate(tr,q,np.full(n,388/240),1.)
    assert out['estimate_mae_px']==0 and out['outer']['estimate_mae_px']==0
    assert out['static_mae_px']>1
    ok[:]=False
    assert mm.evaluate(tr,q,np.ones(n),1.)['status']=='insufficient_tracks'


def test_display_payload_limits(cine):
    from run_rca_cardiac_window import payload
    for ranks,z in [([40,9],10),([40],3),([40],188),([40],13.5)]:
        with pytest.raises(ValueError):
            payload(None,"unused",ranks,display_center=z)


def test_extension_is_disjoint_and_grid_safe(cine):
    from run_rca_cardiac_window import display_offsets,payload
    for center in (30,77,161):
        core=display_offsets(center)
        extra=display_offsets(center,True)
        assert len(core)==9 and len(extra)==52
        assert list(extra)==sorted(set(extra))
        assert set(core).isdisjoint(extra)
        assert sorted(core+extra)==list(range(-30,31))
        assert all(0<=center+x<192 for x in extra)
    for center in (29,162,None,30.5,True):
        with pytest.raises(ValueError):
            display_offsets(center,True)
    for ranks in ([40,9],[9]):
        with pytest.raises(ValueError):
            payload(None,"unused",ranks,display_center=75,extend=True)


def test_extension_marker_alignment_across_boundary(cine):
    ct,_,_=cine
    points=np.array([[z,110,120] for z in range(10,71)])
    arm=points[:,0]%2==1
    root=np.array([41.,110.,120.])
    for old in range(9):
        np.testing.assert_array_equal(
            np.asarray(ct.marks(points,arm,36,root,old)),
            np.asarray(ct.marks(points,arm,10,root,old+26)))


def test_reverse_search(cine):
    pytest.importorskip("cv2")
    _,mm,_=cine
    sig=np.random.default_rng(2).integers(0,256,(240,240),dtype=np.uint8)
    mov=np.roll(sig,(15,-10),axis=(0,1))
    d,ok=mm.wide_track(sig,mov,np.array([[54,64],[120,120],[180,180]]))
    assert ok.all()
    np.testing.assert_allclose(d,np.tile([-10,15],(3,1)))
