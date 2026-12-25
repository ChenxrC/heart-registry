"""Synthetic E pose validation with no patient data or network access."""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools import rca_e_bone_fit as bf


def camera(angle,tilt,sid):
    a,b=np.deg2rad([angle,tilt])
    n=np.array([np.sin(a),-np.cos(a)*np.cos(b),np.cos(a)*np.sin(b)])
    cam=dict(source=-810*n,n=n,u=[np.cos(a),np.sin(a)*np.cos(b),-np.sin(a)*np.sin(b)],
             v=[0,-np.sin(b),-np.cos(b)],f=np.array([sid/.26,sid/.27]))
    return cam,dict(angles=[angle,tilt],sod=810.,sid=sid,pitch=[.27,.26])


def test_axis_signs_offset_and_shift_agree(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/"tools"))
    from rca_e_bone_review import projector
    pitch=np.array([.625,.338,.338])
    anchor=np.array([110,180,237])
    source=(anchor-[32,48,34])*pitch
    xyz=np.array([[0,0,0],[8,4,-9],[12,-5,20]])
    t=np.array([7.,-6.,-9.])
    rot=np.deg2rad([.3,-3.,2.])
    world=xyz+((anchor-[127.5,255.5,255.5])*pitch)[::-1]
    for detail in ((37.,1.,1078.),(21.,20.,1158.)):
        cam,raw=camera(*detail)
        s=dict(pitch=pitch,origin=source,cams=[raw,raw])
        pose=np.r_[t,rot]
        fn=projector(s,np.stack([pose,pose]))
        p=(Rotation.from_rotvec(rot).apply(world)-t)@bf._ct_basis(cam).T
        want=p[:,:2]*cam["f"]/(810+p[:,2:])+255.5
        np.testing.assert_allclose(fn(xyz)[0],want,atol=1e-7)


def test_known_translation_and_held_independence():
    rng=np.random.default_rng(817)
    cloud=np.vstack([rng.normal([x,y,z],[3.,2.,1.5],size=(120,3))
                   for x,y,z in rng.uniform([-44,-59,-40],[44,59,40],(64,3))]).astype("f")
    w=np.ones(len(cloud),"f")
    truth=np.array([9.,-12.,6.])
    views=[]
    for detail in ((37.,1.,1078.),(21.,20.,1158.)):
        cam,_=camera(*detail)
        basis=bf._ct_basis(cam)
        focal=cam['f']/4
        raw=bf._ct_render((*((cloud@basis.T).T),w),focal,basis@truth)
        img=1.-raw/raw.max()
        cine=np.broadcast_to(img.repeat(4,0).repeat(4,1),(10,512,512))
        views.append(bf.eb_view(cloud,w,cam,cine))
    t,r=bf.eb_solve(views,cloud,w,0)
    assert np.linalg.norm(t-truth)<2., np.linalg.norm(t-truth)
    for v in views:
        v["ref"][1][0][:]=rng.normal(size=(128,128))
        v["maps"][1][:]=rng.normal(size=v["maps"][1].shape)
    other=bf.eb_solve(views,cloud,w,0)
    np.testing.assert_allclose(t,other[0],atol=1.e-8)
    np.testing.assert_allclose(r,other[1],atol=1.e-8)


def test_local_correction_bounded():
    basis=np.eye(3)
    v=dict(basis=basis,ref=[(np.zeros((128,128)),bf._ct_mask(0))],
           samples=tuple(np.zeros(5) for _ in range(4)),focal=np.array([1030.,1030.]))
    base=np.array([4.,-2.,13.])
    pos,magnitude=bf.eb_local(v,None,None,base,0)
    assert magnitude<=12. and pos[2]==base[2]
    np.testing.assert_allclose(pos,base)
