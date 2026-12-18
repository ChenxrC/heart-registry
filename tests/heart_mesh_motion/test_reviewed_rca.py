"""Synthetic two-view review checks. No personal data or local case paths required."""

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import attachment as at
from ctdr_pipeline.heart_mesh_motion import reviewed_rca as rr
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData


def inputs():
    first = CameraData(
        [0, 0, -100],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 100],
        [256, 256],
        [0.5, 0.5],
        (512, 512),
        {},
    )
    second = at.transform_camera(
        first, at.matrix(np.array([0.0, 0.0, 0.0, 0.0, 30.0, 0.0]), np.zeros(3))
    )
    frames = {"22": {"branches": {"A": {"root": 140, "path": [[0.0, 0.0, 0.0]]}}}}
    row = dict(
        branch="A",
        frames=[22, 18],
        decision=None,
        paired_root_confirmed=False,
        views=[dict(root=[256, 256], direction=[250, 250]) for _ in range(2)],
    )
    doc = dict(
        records=[row],
        schema="rca_bifurcation_review_v1",
        source_sha256="source",
        frame_base=0,
        image_size=[512, 512],
        view_order=["S1", "S2"],
        phase_confirmed=False,
        geometry_accepted=False,
        clinical_use=False,
        coordinate_system="native xy, zero-based pixel centres, x right y down",
    )
    return doc, frames, [first, second], np.zeros((7, 3))


def parse(args, extra=()):
    doc, frames, cams, offsets = args
    return rr.read_marks(doc, "source", frames, cams, offsets, extra, {("A", 22, 18)})


def test_null_needs_explicit_confirmation_and_distinct_provenance():
    args = inputs()
    assert parse(args) == []
    (point,) = parse(args, {("A", 22, 18)})
    assert point.confirmation == "explicit_user_reply" and point.upstream
    assert point.weight == 1
    np.testing.assert_allclose(point.point, 0.0, atol=1e-9)
    row = args[0]["records"][0]
    row.update(decision="same", paired_root_confirmed=True)
    assert parse(args)[0].confirmation == "review_file"
    row.update(decision="different", paired_root_confirmed=False)
    assert parse(args, {("A", 22, 18)}) == []


@pytest.mark.parametrize(
    "case", ["duplicate", "pixel", "source", "order", "phase", "direction", "frame"]
)
def test_invalid_review(case):
    args = inputs()
    doc = args[0]
    row = doc["records"][0]
    row.update(decision="same", paired_root_confirmed=True)
    if case == "duplicate":
        doc["records"].append(row)
    elif case == "pixel":
        row["views"][1]["root"][0] = 512
    elif case == "source":
        doc["source_sha256"] = "unrelated"
    elif case == "order":
        doc["view_order"].reverse()
    elif case == "phase":
        doc["phase_confirmed"] = True
    elif case == "direction":
        row["views"][0]["direction"] = [256, 256]
    else:
        row["frames"] = [22, 19]
    with pytest.raises(ValueError):
        parse(args)


def test_unequal_ray_heights_have_less_weight():
    args = inputs()
    row = args[0]["records"][0]
    row.update(decision="same", paired_root_confirmed=True)
    row["views"][1]["root"][1] = 285
    (mark,) = parse(args)
    assert mark.weight < 0.5 and mark.error.max() > 8


def test_root_direction_and_upstream_are_distinct():
    args = inputs()
    (mark,) = parse(args, {("A", 22, 18)})
    trunk = np.zeros((501, 3))
    trunk[128] = [-2, -2, 0.0]
    side = np.zeros((81, 3))
    side[15] = [2, 2, 0.0]
    result = rr.measure(mark, trunk, side, args[2], np.zeros(3))
    assert max(result["direction_deg"]) < 6
    mark.upstream = False
    assert min(rr.measure(mark, trunk, side, args[2], np.zeros(3))["direction_deg"]) > 170
