"""Only generated masks and synthetic geometric probes."""
import numpy as np
import pytest
from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import vessel_paths
from ctdr_pipeline.heart_mesh_motion.xa_extension import select_pair
from experiments.heart_mesh_dynamic.probes.shade_rca_curves import native, preview


def test_main_arc_and_two_arms():
    score = np.zeros((100,160))
    score[45:54,4:154] = .94
    score[12:48,66:69] = .87
    score[52:91,102:105] = .91
    pts = np.array([[28.,49.],[129.,49.]])
    r = vessel_paths(score,pts)
    np.testing.assert_allclose(r["line"][[0,-1]],pts)
    assert np.max(abs(r["line"][:,1]-49)) < 1.5
    assert r["stats"]["side_candidates"] == 2
    assert r["stats"]["terminal_candidates"] == 2
    assert r["stats"]["supported_pct"] == 100
    assert r["side"].sum()>60
    assert not r["side"][49,82]


def test_disconnected_and_unobserved_rejected():
    score = np.zeros((100,160))
    score[45:54,4:65] = .9
    score[45:54,73:154] = .9
    for anchors in [[[28.,49.],[129.,49.]], [[0.,0.],[90.,49.]]]:
        with pytest.raises(ValueError):
            vessel_paths(score,anchors)


def test_ambiguity_rejection_and_coordinate_convention():
    leg = dict(frac=.45,radius=2.,length=24.,score=.82,terminal=None)
    assert select_pair([[leg],[dict(leg,frac=.80)]],"side") is None
    assert select_pair([[leg],[dict(leg,radius=10.)]],"side") is None
    assert select_pair([[leg],[dict(leg,frac=.47)]],"side")
    assert select_pair([[leg],[leg]],"P1") is None
    samples = np.array([[0,0],[119.5,119.5],[239,239]])
    np.testing.assert_allclose(preview(native(samples)),samples,atol=1.e-9)
    np.testing.assert_allclose(native(samples)[1],[255.5,255.5])
