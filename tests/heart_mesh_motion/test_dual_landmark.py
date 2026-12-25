"""Known-shift, held-landmark and import checks for a two-branch review."""

from copy import deepcopy

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion.dual_landmark import translation_test
from ctdr_pipeline.heart_mesh_motion.three_view_landmark import project
from experiments.heart_mesh_dynamic.probes.next_calibrate import nominal
from experiments.heart_mesh_dynamic.probes.shade_rca_dual import (
    check_value, read_points, verify_export,
)


def observations():
    cams = {
        k: nominal(dict(primary=a, secondary=b, spacing=[.28, .25], sid=1120., sod=810.),
                   np.zeros(3))
        for k, a, b in [("x", 40, 0), ("y", 17, 22), ("z", -29, 0)]
    }
    p, q = [
        {k: project(c, pos)[0] for k, c in cams.items()}
        for pos in ([8., -3., 10.], [-6., 14., -15.])
    ]
    return cams, p, q


def test_known_shift_and_independent_p1():
    cams, p, q = observations()
    p["y"] += [24, -32]
    q["y"] += [24, -32]
    out = translation_test(cams, p, q, ["x", "z"], "y")
    np.testing.assert_allclose(out["shift_xy"], [24, -32], atol=1e-8)
    assert out["before_px"] == pytest.approx(40)
    assert out["after_px"] < 1e-8
    assert out["stress"]["count"] == 3**12
    assert out["stress"]["after_range_px"][0] < 1e-8
    assert out["stress"]["angle_range_deg"][0] < 0 < out["stress"]["angle_range_deg"][1]
    p["y"] += [3, 4]
    changed = translation_test(cams, p, q, ["x", "z"], "y", stress=False)
    assert changed["shift_xy"] == out["shift_xy"]
    assert changed["after_px"] == pytest.approx(5)
    assert changed["two_point_minimax_px"] == pytest.approx(2.5)
    np.testing.assert_allclose(changed["after_delta_xy"], [-3, -4], atol=1e-8)


def test_shift_can_harm_and_bad_inputs_rejected():
    cams, p, q = observations()
    q["y"] += [7, -24]
    out = translation_test(cams, p, q, ["x", "z"], "y", stress=False)
    assert out["reduction_pct"] is None
    assert out["gain_px"] == pytest.approx(-25)
    with pytest.raises(ValueError):
        translation_test(cams, p, p, ["x", "z"], "y")
    with pytest.raises(ValueError):
        translation_test(cams, p, q, ["x", "y"], "y")
    q["x"][0] = np.nan
    with pytest.raises(ValueError):
        translation_test(cams, p, q, ["x", "z"], "y")


def test_export_binding_and_review_decisions():
    crop = [62, 62, 450, 450]
    original = dict(label="A", confirmation={"decision": "same"}, held="y",
                    clicks={k: dict(series=i, index=4, normalized=[.5, .5],
                                    point_xy=[255.5, 255.5]) for i, k in enumerate("xyz", 1)})
    rec = dict(label="A", decision="same", views=[
        dict(series=i, frame_one_based=5, role="translation_test" if i == 2 else "input",
             p1_xy=[255.5, 255.5], p2_xy=[158.5, 352.5], p2_normalized=[.25, .75])
        for i in (1, 2, 3)
    ])
    review = dict(schema="rca-second-branch-v1", parent_data_sha256="bound", locked=True,
                  phase_verified=False, camera_calibrated=False, crop_xyxy=crop,
                  groups=[rec, dict(label="B")])
    verify_export(review, "bound")
    assert read_points(rec, original, crop)[1]["x"].tolist() == [158.5, 352.5]
    for field, value in (("locked", False), ("parent_data_sha256", "other"),
                         ("phase_verified", True), ("crop_xyxy", [0, 0, 512, 512])):
        with pytest.raises(ValueError):
            verify_export({**review, field: value}, "bound")
    with pytest.raises(ValueError):
        read_points(dict(rec, decision="unclear"), original, crop)
    for field, value in (("series", 2), ("frame_one_based", 4), ("role", "translation_test"),
                         ("p1_xy", [12, 14]), ("p2_xy", [1, 2]), ("p2_normalized", [.1, .5])):
        bad = deepcopy(rec)
        bad["views"][0][field] = value
        with pytest.raises(ValueError):
            read_points(bad, original, crop)
    for bad in (False, [1.0], [float("nan"), 2.0], [1, 3]):
        with pytest.raises(ValueError):
            check_value(bad, [1, 2])
