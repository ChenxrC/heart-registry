"""Synthetic cases only. No XA images or CT volumes required."""

import copy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from tools import rca_h_projection as hp


def setup_case():
    cams = {
        i: dict(angles=pair, pitch=[0.27, 0.27], sid=1040.0, sod=810.0)
        for i, pair in enumerate(([33, 6], [-8, 22], [2, -31]), start=1)
    }
    t = np.linspace(0.0, 1.0, 164)
    arc = np.stack(
        [21 * np.cos(3.7 * t), 13 * np.sin(3.7 * t), 17 - 33 * t + 7 * np.sin(5 * t)],
        axis=1,
    )
    mode = np.column_stack(
        [
            3 * np.sin(2 * np.pi * t),
            1.5 * np.sin(4 * np.pi * t),
            3 * np.sin(3 * np.pi * t),
        ]
    )
    ct = {70: arc - mode, 78: arc, 86: arc + mode}
    pose = Rotation.from_rotvec([0.09, 0.04, -0.05])

    def simulate(i, f):
        world = pose.apply(arc + mode * f) + [7, -3, 3]
        return hp._preview(hp.proj.project(world, cams[i]))

    xa = {
        i: dict(
            paths=[simulate(i, t) for t in [-1.0, -0.5, 0.0, 0.5, 1.0]],
            quality=[1.0] * 5,
        )
        for i in cams
    }
    return ct, cams, xa


def training(views):
    return {i: views[i] for i in (1, 2)}


def test_dynamic_and_held_are_distinct():
    ct, cams, xa = setup_case()
    model = hp.fit(ct, training(cams), training(xa))
    pooled = model.summary["pooled"]
    assert pooled["dynamic"]["n"] == 10
    assert pooled["dynamic"]["mean_px"] < pooled["static"]["mean_px"] * 0.65
    assert model.summary["drr_frames"] == 0
    assert model.summary["pose"]["converged"]
    assert model.static(1).shape == model.project(2, 1).shape
    assert not np.allclose(model.project(2, 1.5), model.project(2, 1))
    frozen = copy.deepcopy(model.summary)
    frozen_line = model.project(2, 2)
    held = hp.score(model, cams[3], xa[3])
    assert not held["blind_dynamic"] and not held["used_for_fit"]
    assert held["conditional"]["mean_px"] < held["static"]["mean_px"]
    assert held["candidate_states"] == 18
    ss, best = hp.held_preview(model, cams[3], xa[3]["paths"][0])
    assert ss.shape == best.shape == (72, 2)
    # Move across the vessel. A tangential shift can retain apparent overlap.
    xa[3]["paths"] = [p + [17.0, 8.0] for p in xa[3]["paths"]]
    worse = hp.score(model, cams[3], xa[3])
    assert worse["static"]["mean_px"] > held["static"]["mean_px"] + 10.0
    assert model.summary == frozen
    np.testing.assert_array_equal(frozen_line, model.project(2, 2))
    json.dumps([model.summary, held], allow_nan=False)


def test_reject_contamination():
    ct, cams, xa = setup_case()
    with pytest.raises(ValueError, match="S1 and S2 only"):
        hp.fit(ct, cams, training(xa))
    with pytest.raises(ValueError, match="S1 and S2 only"):
        hp.fit(ct, training(cams), xa)
    xa[1]["quality"] = [0.0] * 5
    with pytest.raises(ValueError, match="two usable"):
        hp.fit(ct, training(cams), training(xa))


def test_partial_sequences_and_drr():
    ct, cams, xa = setup_case()
    y, x = np.mgrid[0:240, 0:240]
    coords = np.stack([x, y], axis=-1)
    xa[1]["probs"] = np.stack(
        [
            np.exp(-0.5 * (cKDTree(p).query(coords)[0] / 3.0) ** 2)
            for p in xa[1]["paths"]
        ]
    )
    xa[1]["paths"][2] = None
    xa[1]["quality"][4] = 0.05
    model = hp.fit(ct, training(cams), training(xa))
    summary = model.summary
    assert summary["drr_frames"] == 3
    assert summary["pooled"]["dynamic"]["failed"] == 2
    assert summary["views"]["1"]["adjacent_pairs"] == 1
    assert summary["views"]["1"]["adjacent_triplets"] == 0
    assert summary["views"]["1"]["model_second_difference_rms_p95_mm"] is None
    assert summary["views"]["2"]["model_second_difference_rms_p95_mm"] >= 0
    assert not model.observed(1, 2)
    assert model.observed(1, 3)
    with pytest.raises(IndexError):
        model.project(1, -1)
    with pytest.raises(ValueError, match="new direction"):
        hp.score(model, cams[1], xa[3])
    empty = hp.score(model, cams[3], dict(paths=[None, None], quality=[1.0, 1.0]))
    assert empty["static"]["n"] == 0 and empty["static"]["mean_px"] is None
    assert empty["conditional"]["failed"] == 2
    assert empty["candidate_states"] == 13
    assert empty["degraded"]
    json.dumps(empty, allow_nan=False)
