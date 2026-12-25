"""Synthetic tests for the frozen split and reviewed three-view points."""

from copy import deepcopy
import numpy as np
import pytest
from pydicom.dataset import Dataset
from ctdr_pipeline.heart_mesh_motion.three_view_landmark import (
    component_floor,
    evaluate,
    native_point,
    project,
    reflect,
)
from experiments.heart_mesh_dynamic.probes.next_calibrate import nominal
from experiments.heart_mesh_dynamic.probes.shade_rca_landmark import validate_group
from experiments.heart_mesh_dynamic.probes.shade_rca_camera_headers import (
    extract_geometry,
)


def cameras():
    return {
        str(i): nominal(
            dict(
                primary=a,
                secondary=b,
                spacing=[0.32, 0.25],
                sid=1100.0 + 12 * i,
                sod=810.0,
            ),
            np.zeros(3),
        )
        for i, (a, b) in enumerate([(40, 0), (17, 23), (-32, 0)])
    }


def test_native_pixel_center_and_flip():
    crop = [62, 62, 450, 450]
    np.testing.assert_equal(native_point(crop, [0.0, 1.0]), [61.5, 449.5])
    np.testing.assert_equal(native_point(crop, [0.5, 0.5]), [255.5, 255.5])
    np.testing.assert_equal(reflect([50, 72]), [461, 72])
    for bad in (None, [-0.1, 0.5], [0.5, 1.5], [True, 0.25], [np.nan, 0]):
        with pytest.raises(ValueError):
            native_point(crop, bad)


def test_recover_point_and_no_holdout_leakage():
    cams = cameras()
    truth = np.array([7.0, -2.5, 9.0])
    xy = {k: project(v, truth)[0] for k, v in cams.items()}
    out = evaluate(cams, xy, ["0", "2"], "1")
    np.testing.assert_allclose(out["fit"]["xyz_model_mm"], truth, atol=1.0e-9)
    assert out["held_error_px"] < 1.0e-8 and out["all_component_floor_px"][1] < 0.001
    xy["1"] += [12.0, -16.0]
    changed = evaluate(cams, xy, ["0", "2"], "1")
    assert changed["fit"] == out["fit"]
    assert changed["held_error_px"] == pytest.approx(20.0)
    assert changed["all_component_floor_px"][0] > 0
    with pytest.raises(ValueError):
        evaluate(cams, xy, ["0", "1"], "1")


def test_box_intersection_exact_known_floor():
    cam = cameras()["2"]
    # A repeated camera plus offsets (30,-12) has minimum max coordinate error 15.
    lo, hi = component_floor([cam, cam], [[201.0, 252.0], [231.0, 240.0]])
    assert lo <= 15.0 <= hi and hi - lo < 0.0001


def test_original_export_and_chat_scope():
    v = [
        dict(
            run_key=k,
            series=i,
            view_frames=[0, 1],
            crop=[62, 62, 450, 450],
            preview_shape=[512, 512],
            n=2,
        )
        for i, k in enumerate("xyz")
    ]
    g = dict(case_key="c", study_key="t", views=v)
    record = dict(
        case_key="c",
        study_key="t",
        views=[
            dict(
                series=j,
                run_key=k,
                active_index=1,
                crop_xyxy=[62, 62, 450, 450],
                frames=[
                    dict(index_zero_based=0, normalized_xy=None),
                    dict(index_zero_based=1, normalized_xy=[0.1, 0.2]),
                ],
            )
            for j, k in enumerate("xyz")
        ],
    )
    same = {"x_1|y_1|z_1": "same"}
    assert validate_group(g, record, same, {})[1] == "export"
    assert validate_group(g, record, {}, same)[1] == "chat"
    for votes, extra in [
        ({}, {}),
        (same, same),
        ({"x_1|y_1|z_1": "different"}, same),
        ({}, {"x_0|y_1|z_1": "same"}),
    ]:
        with pytest.raises(ValueError):
            validate_group(g, record, votes, extra)
    for field, value in [
        ("active_index", 0),
        ("crop_xyxy", [62, 62, 448, 448]),
        ("run_key", "y"),
    ]:
        edited = deepcopy(record)
        edited["views"][0][field] = value
        with pytest.raises(ValueError):
            validate_group(g, edited, same, {})


def test_header_allowlist():
    ds = Dataset()
    ds.PatientName = "Private^Synthetic"
    ds.FrameOfReferenceUID = "1.2.3.4.5"
    ds.ImagerPixelSpacing = [0.27, 0.24]
    result = extract_geometry(ds)
    assert result == dict(
        values=dict(ImagerPixelSpacing=[0.27, 0.24]),
        flip=None,
        present=["FrameOfReferenceUID"],
    )
