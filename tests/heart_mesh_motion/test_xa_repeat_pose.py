"""Synthetic repeat-angle controls and privacy checks."""
import json

import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter

from ctdr_pipeline.heart_mesh_motion.xa_repeat_pose import _repeat_rms, repeat_pose


def _synthetic_repeats():
    field = gaussian_filter(np.random.default_rng(15).normal(size=(512, 512)), 5)
    ref = (.5 + .1 * field/field.std()).astype("f4")
    cines = {}
    for key, shift, scale in [("2", [0, 0], 1.), ("12", [84.5, -8.4], .96),
                              ("14", [60.2, 13.7], 1.02), ("23", [53., -23.], .99)]:
        image = affine_transform(ref, np.eye(2)*scale, offset=255.5*(1-scale)+np.array(shift)[::-1],
                                 order=1, mode="nearest")
        cines[key] = np.broadcast_to(image, (6, 512, 512))
    return cines


def test_repeat_subpixel_and_six_path_closure():
    cines = _synthetic_repeats()
    measured = repeat_pose(cines, {s: 1. for s in cines})
    assert measured["accepted_pairs"] == 6
    assert len(measured["triangles"]) == 4
    assert all(t["consistent"] and t["rms_px"] <= t["worst_px"] < .3
               for t in measured["triangles"])
    first = measured["pairs"][0]
    assert (first["a"], first["b"]) == ("2", "12")
    assert first["magnitude_px"] == pytest.approx(np.hypot(84.5, -8.4), abs=.1)
    assert first["scale"] == pytest.approx(.96, abs=.001)
    assert first["after_ncc"] > first["coarse_ncc"] > first["before_ncc"]
    assert first["held"] >= 5
    assert first["closure_px"] < .2
    assert len(json.dumps(measured, allow_nan=False, separators=(",", ":"))) < 3500
    assert all(set(p) == {"a", "b", "forward", "reverse", "accepted", "magnitude_px",
                          "scale", "before_ncc", "coarse_ncc", "after_ncc", "held",
                          "closure_px", "scale_error"} for p in measured["pairs"])
    assert all(set(t) == {"series", "rms_px", "worst_px", "consistent"} for t in measured["triangles"])


def test_late_motion_blocks_even_if_training_agrees():
    ref = _synthetic_repeats()["2"]
    mov = ref.copy()
    y, x = np.indices((512, 512))
    withheld = (y//64 + x//64) % 2 == 1
    mov[3:, withheld] = np.roll(mov[3:], 60, axis=2)[:, withheld]
    result = repeat_pose({"2": ref, "3": mov}, {"2": 1., "3": 1.})
    assert not result["accepted_pairs"] and not result["triangles"]
    pair, = result["pairs"]
    assert pair["forward"] == "held_inconsistent"
    assert not pair["accepted"] and pair["closure_px"] is None


def test_rms_accounts_for_scale_even_at_fixed_center():
    origin = np.zeros(2)
    assert _repeat_rms([(1.1, origin)]) > 10.
    assert _repeat_rms([(1.1, origin), (1/1.1, origin)]) < 1e-10
    assert _repeat_rms([(1., np.array([3., 4.]))]) == 5.


def test_reject_nonseries_keys_and_bad_scales():
    with pytest.raises(ValueError):
        repeat_pose({"private": None, "1": None}, {"private": 1., "1": 1.})
    with pytest.raises(ValueError):
        repeat_pose({"2": None, "3": None}, {"2": 1., "3": np.nan})
