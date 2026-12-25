"""Deterministic synthetic controls. No clinical files or live connections."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def lib(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/"tools"))
    import rca_e_branch_check
    return rca_e_branch_check


def sample():
    return dict(schema="rca-e-branch-review-v1",group="E",views=[
        dict(series=4,frame=17,root=[110,125],direction=[115,125],decision="same"),
        dict(series=5,frame=20,root=None,direction=None,decision="unclear")])


def test_click_filter(tmp_path,lib):
    f=tmp_path/"synthetic.json"
    for answer in ("different","unclear","same"):
        m=sample()
        m["views"][0]["decision"]=answer
        f.write_text(json.dumps(m))
        v=lib.read_review(f)
        if answer=="same":
            assert list(v)==[0]
            np.testing.assert_allclose(v[0][0],lib.proj.native([110,125]))
            np.testing.assert_allclose(v[0][1],[1,0])
        else:
            assert not v


@pytest.mark.parametrize("bad",[dict(series=5),dict(frame=19),dict(decision="pending"),
                                 dict(root=[True,9]),dict(root=[0,2,3]),dict(root=None),
                                 dict(direction=[238,240]),dict(direction=[110,125]),
                                 dict(root=[np.nan,2]),dict(extra="unexpected")])
def test_invalid_clicks_fail(tmp_path,lib,bad):
    f=tmp_path/"invalid.json"
    m=sample()
    m["views"][0].update(bad)
    f.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        lib.read_review(f)


def test_support_is_bit_exact_and_rejects_changed_stripe(tmp_path,lib):
    from run_rca_e_review import support
    ok=np.ones(155,bool)
    ok[:3]=False
    ok[-22:]=False
    ok[50:52]=False
    k=np.flatnonzero(np.convolve(ok.astype(int),np.ones(9),mode="same")>=6)
    prior={"track":{"74":{"sections":len(ok),"supported":ok.sum()}},
           "projection":{"track_samples":k[-1]-k[0]+1,"count_without_support":2}}
    stripe=np.where(ok[:,None],[37,238,187],[255,170,68]).astype("uint8")
    image=Image.fromarray(stripe[None]).resize((240,184),Image.Resampling.BILINEAR)
    f=tmp_path/"synthetic.png"
    image.save(f)
    flags,sl=support(f,prior)
    np.testing.assert_array_equal(flags,ok)
    assert sl==slice(k[0],k[-1]+1)
    image.putpixel((100,176),(7,8,9))
    image.save(f)
    with pytest.raises(ValueError):
        support(f,prior)


def fixture_case(lib):
    t=np.linspace(-1,1,68)
    a=np.c_[12*np.cos(2*t),10*np.sin(3*t),15*t]
    b=a+np.c_[2*t*t,t*0,t]
    cams=[dict(angles=[p,10.],sid=1000.,sod=800.,pitch=[.25,.25]) for p in (30,-30)]
    x=lib.proj.project(a,cams[0])
    y=lib.proj.project(b,cams[1])
    return dict(xyz={67:a,74:b},obs=[[x],[y[:30],y[36:]]],cams=cams,chords={67:a[9:11]})


def test_held_s5_cannot_move_fit_and_anchor_is_local(lib):
    s=fixture_case(lib)
    r=s["obs"][0][0][9]
    anchor=(r,None,3.)
    a=lib.fit_fold(s,0,67,74,anchor)
    before=lib.evaluate(s,0,a)
    # Move the withheld segment across, not along, the mostly diagonal trace.
    s["obs"][1][1]+=np.array([40.,-40.])
    b=lib.fit_fold(s,0,67,74,anchor)
    np.testing.assert_allclose(a[1],b[1],atol=1.e-8)
    assert a[0]==b[0]
    after=lib.evaluate(s,0,b)
    assert after["held"][0]>before["held"][0]+10.
    assert after["trained"]==before["trained"]
    with pytest.raises(ValueError):
        lib.proj.fit(s["xyz"][67],s["obs"],s["cams"],[0],anchors={1:(s["chords"][67],*anchor)})


def test_choose_by_training_only(lib,monkeypatch):
    evaluated=[]
    def fit(s,trained,a,b,anchor):
        assert not evaluated
        return dict(training_cost=abs(81-a)+abs(67-b),phase_s4=a,phase_s5=b),None,None
    def evaluate(s,trained,fit):
        evaluated.append(True)
        return dict(**fit[0],held=[100-fit[0]["training_cost"],100.])
    monkeypatch.setattr(lib,"fit_fold",fit)
    monkeypatch.setattr(lib,"evaluate",evaluate)
    block=lib.grid({},0,None)
    assert len(evaluated)==9
    assert block["selected"]["held"][0]==100
    assert block["selected"]["phase_s4"]==81 and block["selected"]["phase_s5"]==67


def test_manual_uses_only_accepted_points(lib):
    s=fixture_case(lib)
    b=s["xyz"][74]
    s["chords"][74]=b[10:12]
    s["models"]={"adjusted":lib.proj.fit(b,s["obs"],s["cams"],[0,1],True)[0]}
    s["confirmed"]={}
    assert lib.manual_fit(s)["status"]=="no_confirmed_anchors"
    s["confirmed"][0]=(s["obs"][0][0][10],None)
    assert "both_constraints" not in lib.manual_fit(s)
    s["confirmed"][1]=(s["obs"][1][0][10],None)
    result=lib.manual_fit(s)
    assert result["s4_constraint"]["unused_points"]==["S5"]
    assert result["both_constraints"]["unused_points"]==[]
