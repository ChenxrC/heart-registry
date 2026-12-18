import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import multiview_static as mv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.reviewed_static_pose import (
    camera_in_original_ct,
    inplane_matrix,
)
from experiments.heart_mesh_dynamic.probes.s2_axes import vessel_check
from experiments.heart_mesh_dynamic.probes.s2_reanchor import match, seed_translation
from experiments.heart_mesh_dynamic.probes.s7_s2_static import reviewed_points


def camera():
    return CameraData(
        [0, 0, -100],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 100],
        [40, 40],
        [1, 1],
        (81, 81),
        {},
        False,
    )


def test_r2_seed_at_known_depth_and_split():
    cam = camera()
    record = dict(region_id="R2", role="fit", arcs_xy_px=[[[43, 31], [53, 37]]])
    pivot = np.array([2.0, 3.0, 20.0])
    shift = seed_translation(cam, pivot, record)
    updated = camera_in_original_ct(cam, inplane_matrix(cam, shift, pivot))
    np.testing.assert_allclose(project_lps(pivot[None], updated)[0], [[48, 34]])
    with pytest.raises(ValueError):
        seed_translation(cam, pivot, dict(record, role="holdout"))


def test_identity_transfer_preserves_original_labels():
    regions = dict(
        source_review_sha256="a",
        regions=[
            dict(
                region_id=f"R{i}",
                run_id="series_02",
                frame_index=21,
                source_split="fit" if i == 2 else "holdout",
                source_identity_confirmed=True,
                provisional_user_label=f"T{i + 3}",
                xy_px=[[30, 31], [40, 42]],
            )
            for i in [1, 2, 3]
        ],
    )
    corr = dict(
        source_review_sha256="a",
        source_run="series_02",
        target_run="series_07",
        source_frame_index=21,
        target_frame_index=0,
        observations=[
            dict(source_region_id=f"R{i}", review_state="same_region_visible") for i in [1, 2, 3]
        ],
    )
    selection = dict(selected_region_levels=dict(R1="T8", R2="T9", R3="T10"))
    rows = match(regions, corr, selection)
    assert rows[1]["historical_label"] == "T5" and rows[1]["structure_id"] == "T9"
    with pytest.raises(ValueError):
        match(regions, dict(corr, source_review_sha256="b"), selection)
    regions["regions"][2]["source_split"] = "fit"
    with pytest.raises(ValueError):
        match(regions, corr, selection)


def test_common_translation_and_no_parallel_depth():
    cam = camera()
    side = CameraData(
        [-100, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
        [100, 0, 0],
        [40, 40],
        [1, 1],
        (81, 81),
        {},
        False,
    )
    mask = np.zeros((81, 81), bool)
    mask[18:63, 21:60] = True
    edge = mv.edge_xy(mask)
    a = mv.make_view(cam, mask, edge + [6, -4], [0, 0, 0])
    b = mv.make_view(side, mask, edge + [-4, 8], [0, 0, 0])
    np.testing.assert_allclose(mv.estimate([a, b])["delta_lps_mm"], [3, -2, 4], atol=0.24)
    assert mv.estimate([a])["delta_lps_mm"][2] == 0
    with pytest.raises(ValueError):
        mv.estimate([a, a])
    with pytest.raises(ValueError):
        mv.make_view(cam, mask, np.array([[1, 1]]), [0, 0, 0])


def test_missing_and_clipped_boundaries_are_not_perfect():
    mask = np.ones((81, 81), bool)
    assert mv.distance_stats(mask, np.array([[1, 1]])) is None
    mask[:, 40:] = False
    assert np.all(mv.edge_xy(mask)[:, 0] == 39)
    assert not mv.weak_samples(np.ones(mask.shape) * 50, mask, np.zeros_like(mask)).size
    assert not mv.weak_samples(np.arange(81 * 81).reshape(81, 81), mask, np.ones_like(mask)).size
    assert vessel_check(mask, np.zeros_like(mask)) is None
    assert vessel_check(~mask, mask)["inside_pct"] == 0


def test_internal_ring_is_not_an_external_outline():
    mask = np.zeros((81, 81), bool)
    mask[10:70, 10:70] = True
    reference = mv.edge_xy(mask)
    mask[30:45, 30:45] = False
    np.testing.assert_array_equal(mv.edge_xy(mask), reference)
    assert not mask[35, 35]
    assert mv.distance_stats(mask, [[30, 30]])["mean_px"] == 20


def test_review_requires_matching_image_and_open_arcs():
    doc = dict(
        schema="s2_open_arcs_v1",
        run="series_02",
        frame=21,
        size=[512, 512],
        sha256="exact",
        geometry_accepted=False,
        confirmed_visible=True,
        arcs=[[[10, 20], [40, 20]], [[100, 200], [150, 200]]],
    )
    p = reviewed_points(doc, "exact")
    assert set(p[:, 1]) == {20.0, 200.0}
    for bad in (
        dict(sha256="other"),
        dict(frame=0),
        dict(geometry_accepted=True),
        dict(confirmed_visible=False),
        dict(arcs=[[[1, 0], [1, 31]]]),
        dict(arcs=[[[1, 1], [np.nan, 50]]]),
    ):
        with pytest.raises(ValueError):
            reviewed_points(dict(doc, **bad), "exact")
