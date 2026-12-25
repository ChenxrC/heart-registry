"""Synthetic controls for the E-window research trial. No patient files."""
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/"tools"))
    import rca_e_projection as projection
    import rca_tube_probe as tube
    import rca_tube_review as review
    import rca_e_phase as phase
    return projection,tube,review,phase


def test_e_pixel_center_convention(modules):
    proj,*_=modules
    from experiments.heart_mesh_dynamic.probes.shade_rca_curves import native
    pixels=np.array([[0.,0.],[119.5,119.5],[239.,239.],[80.2,202.6]])
    np.testing.assert_allclose(proj.native(pixels),native(pixels))
    np.testing.assert_allclose(proj.native(pixels)[1],[255.5,255.5])
    np.testing.assert_allclose(proj.canvas(proj.native(pixels)),3*pixels+1)


def test_native_perspective_model(modules):
    proj,*_=modules
    cam=dict(angles=[0.,0.],sid=1000.,sod=800.,pitch=[.25,.2])
    uv=proj.project(np.array([[0.,0.,0.],[2.,0.,1.],[2.,-200.,1.]]),cam)
    np.testing.assert_allclose(uv-255.5,[[0,0],[12.5,-5],[10,-4]],atol=1e-6)
    assert proj.visible(uv).all()


def test_held_camera_not_used_by_objective(modules):
    proj,*_=modules
    t=np.linspace(-1,1,95)
    xyz=np.c_[13*np.cos(t*2.7),-10*np.sin(t*1.5),16*t]
    cams=[dict(angles=[p,0.],sid=1000.,sod=800.,pitch=[.25,.25]) for p in (30,-30)]
    xy=[[proj.project(xyz+np.array([6.,3.,2.]),cam)] for cam in cams]
    first,_=proj.fit(xyz,xy,cams,[0])
    xy[1][0]+=40
    other,_=proj.fit(xyz,xy,cams,[0])
    np.testing.assert_allclose(first(xyz)[1],other(xyz)[1],atol=1.e-8)
    assert proj.scores(first(xyz)[0],xy[0])["mean_px"]<1.0
    assert proj.scores(first(xyz)[1],xy[1])["mean_px"]>10.


def test_straight_tube_and_gap(modules):
    _,tube,review,phase=modules
    z,y,x=np.indices((50,50,50))
    vol=np.where((y-24)**2+(x-24)**2<10,350,-50).astype(np.int16)
    spacing=np.full(3,.5)
    pts=np.array([[6,24,24],[24,24,24],[44,24,24]])*spacing
    line=tube.ridge_path(vol,spacing,pts)
    assert np.abs(line[:,1:]-12.).max()<.55
    img=tube.sections(vol,line,spacing)
    binary=img>150
    ok,_,_=review.audit(img,binary)
    assert ok.all()
    img[4]=-50
    assert not review.audit(img,binary)[0][4]
    moved,cycle=phase.warp_probe(vol,vol,line,spacing)
    np.testing.assert_allclose(moved,line,atol=.01)
    assert cycle.max()<.01
