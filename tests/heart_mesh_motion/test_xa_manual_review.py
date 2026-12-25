"""Synthetic review fixtures. No real study information or manual points."""
import json
import numpy as np
import pytest
from ctdr_pipeline.heart_mesh_motion.xa_manual_review import SCHEMA,parse_review,review_same_view
from experiments.heart_mesh_dynamic.probes.shade_rca_apply_review import _strict_document


def document():
    def blank(n):
        return dict(decision="pending",points=[None]*n)
    d = dict(schema=SCHEMA,groups={})
    views = {}
    for lab in ("A","B"):
        order=[1,3,2]
        views[lab] = [dict(series=s,frame=17+s) for s in order]
        d["groups"][lab] = dict(views=sorted(views[lab],key=lambda p:p["series"]),
          branches=[dict(decision="pending",points=[[None,None] for _ in range(3)]) for _ in range(2)],
          bone=[blank(3) for _ in range(6)],pair=[[blank(2) for _ in range(4)] for _ in range(3)])
    return d,views


def test_ignore_drafts_and_reorder_to_frozen_solver():
    d,views = document()
    g=d["groups"]["A"]
    g["bone"][0] = dict(decision="same",points=[[.25,.5],[.35,.5],[.45,.3]])
    g["bone"][1]["points"][0] = [.4,.5]
    g["branches"][0] = dict(decision="unclear",points=[[[.4,.5],[.4,.6]]]*3)
    g["pair"][1][0] = dict(decision="same",points=[[.1,.2],[.3,.4]])
    r=parse_review(d,views)
    assert r["A"]["branches"].shape==(0,3,2,2)
    assert r["B"]["bone"].shape==(0,3,2)
    assert r["A"]["bone"].shape==(1,3,2)
    np.testing.assert_allclose(r["A"]["bone"][0,:,0],61.5+388*np.array([.25,.45,.35]))
    assert [len(x) for x in r["A"]["pair"]]==[0,0,1]


@pytest.mark.parametrize("change", ["duplicate","nan","incomplete","other","frame","ambiguous","short","extra"])
def test_refuse_malformed_or_ambiguous_inputs(change):
    d,views=document()
    g=d["groups"]["A"]
    g["bone"][0]=dict(decision="same",points=[[.25,.5],[.35,.5],[.45,.3]])
    if change=="duplicate":
        g["bone"][1]=g["bone"][0]
    if change=="nan":
        g["bone"][0]["points"][0][0]=np.nan
    if change=="incomplete":
        g["bone"][0]["points"][0]=None
    if change=="other":
        g["bone"][0]["decision"]="guess"
    if change=="frame":
        g["views"][0]=dict(series=1,frame=7)
    if change=="ambiguous":
        g["pair"][0][0]["points"][0]=[True,.7]
    if change=="short":
        g["branches"][0]=dict(decision="same",points=[[[.25,.5],[.25,.51]]]*3)
    if change=="extra":
        g["pair"][0][1]["extra"]=1
    with pytest.raises(ValueError):
        parse_review(d,views)


def test_same_view_diagnostic_keeps_validation_independent():
    p=np.array([[100.,120.],[390,110],[180,390],[310,290]])
    pairs=np.stack((p,p+[12,-5]),axis=1)
    assert review_same_view(pairs[:2])["status"]=="insufficient"
    result=review_same_view(pairs)
    assert result["before_px"]==13 and result["after_px"]==0
    assert result["status"]=="consistent_2d_only"
    pairs[0,1,0]+=21.
    assert review_same_view(pairs)["status"]=="no_stable_gain"
    pairs[:,1,1]=160
    assert review_same_view(pairs)["status"]=="poor_distribution"


def test_parser_rejects_duplicate_keys_and_large_docs():
    with pytest.raises(ValueError):
        _strict_document(b'{"a":1,"a":2}')
    with pytest.raises(ValueError):
        _strict_document(b' '*66000)
    d,v=document()
    assert parse_review(_strict_document(json.dumps(d).encode()),v)["A"]["bone"].shape==(0,3,2)
