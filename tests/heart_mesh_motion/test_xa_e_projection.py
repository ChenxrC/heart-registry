"""Projection checks with synthetic data only."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lum(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/"tools"))
    import rca_e_lumen
    return rca_e_lumen


def test_detector_pixel_centres_and_clipped_deposition(lum):
    p=np.array([[0.,0.],[119.5,119.5],[239.,239.]])
    np.testing.assert_allclose(lum.preview(lum.pr.native(p)),p,atol=1e-8)
    xy=np.array([[10.2,25.6],[-.25,2.0],[-12.,53.],[241.8,180.]])
    a=lum.deposit(xy,np.ones(4))
    assert a.sum()==pytest.approx(1.75)
    assert a[2,0]==pytest.approx(.75)
    assert a[:,-1].sum()==0 and a[-1,:].sum()==0
    assert a[26,10]==pytest.approx(.48)


def test_do_not_move_offscreen_markers(lum):
    a=np.zeros((2,240,240))
    assert np.asarray(lum.paint(a,np.array([-.65,77.])))[:,:,3].max()==0
    assert np.asarray(lum.paint(a,np.array([239.5,77.])))[:,:,3].max()==0
    assert np.asarray(lum.paint(a,np.array([120.,77.])))[:,:,3].max()>0


def test_connected_tube_and_projection_axes(lum):
    z,y,x=np.indices((52,52,52))
    pitch=np.array([.6,.4,.4])
    vol=np.zeros_like(z,dtype='int16')
    main=((x-24)**2+(y-24)**2<=5)&(z>=6)&(z<=45)
    arm=((z-26)**2+(y-24)**2<=3)&(x>=24)&(x<=42)
    vol[main|arm]=350
    vol[26,24,4:8]=600
    trunk=np.array([[6,24,24],[45,24,24]])*pitch
    side=np.array([[26,24,24],[26,24,42]])*pitch
    cloud=lum.vessel_sample(vol,pitch,trunk,side)
    assert cloud[0][:,2].min()>7.5
    assert cloud[1].any() and not cloud[1].all()
    def fn(xyz):
        return [lum.pr.native(xyz[:,[0,2]]*4+120),lum.pr.native(xyz[:,[2,0]]*4+120)]
    data=lum.thickness(dict(samples=cloud,origin=side[0],pitch=pitch),fn)
    assert data.shape==(2,2,240,240)
    np.testing.assert_allclose(data[0,0],data[1,0].T,atol=1e-7)
    np.testing.assert_allclose(data[0,1],data[1,1].T,atol=1e-7)
    assert data[0,1,120,138]>0.1 and data[0,1,120,102]==0
    assert data[0,0,95,120]>0.1

def test_unknown_phase_not_requested(lum):
    from run_rca_cardiac_window import payload
    with pytest.raises(ValueError):
        payload(None,"unused",[1],(52,))
