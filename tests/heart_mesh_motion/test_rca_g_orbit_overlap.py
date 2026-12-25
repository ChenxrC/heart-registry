"""Synthetic projection and overlap checks. No XA image or external files."""

import json

import numpy as np
import pytest

from tools.rca_g_orbit_overlap import measure


P = np.array([[100.0, 0, 0, 0], [0, 100.0, 0, 0], [0, 0, 1.0, 100]])


def test_end_on_trunk_uses_strict_arc_threshold_and_per_frame_geometry():
    # All 31 points overlap in the first frame. Points 10..20 have no
    # neighbour at a distance strictly greater than 20 mm. The two end
    # samples have weights of only 1/2 mm each, leaving 19 mm at risk.
    shaft = np.linspace([0, 0, 0], [0, 0, 30], 31)
    across = shaft[:, ::-1]
    score = measure({"M": shaft}, {}, {"M": np.stack([shaft, across])}, P)
    json.dumps(score, allow_nan=False)
    np.testing.assert_allclose(score["self_fraction"], [19 / 30, 0])
    np.testing.assert_allclose(score["self_near_fraction"], [1, 0])
    np.testing.assert_allclose(score["branch_fraction"], [0, 0])
    np.testing.assert_allclose(score["any_fraction"], score["self_fraction"])
    np.testing.assert_allclose(score["projected_length_px"], [0, 30])
    np.testing.assert_allclose(score["foreshortening"], [0, 1])


def branching():
    trunk = np.zeros((9, 3))
    trunk[:, 0] = [0, 3, 8, 9.5, 10, 11, 12, 19, 20]
    # The branch end projects onto (10,0) but is 10 mm behind the trunk.
    arm = np.array([[0.0, 0, 0], [0, 10, 0], [11, 10, 10], [11, 0, 10]])
    second = arm.copy()
    second[-1, 1] = 6
    return (
        {"M": trunk, "B1": arm},
        {"B1": 0},
        {"M": np.stack([trunk, trunk]), "B1": np.stack([arm, second])},
    )


def test_branch_overlap_uses_arc_weights_and_excludes_root_zone():
    score = measure(*branching(), P)
    # Only x=9.5,10,11 are within 1.25 + 0.65*100/110 px of the end.
    np.testing.assert_allclose(score["branch_fraction"], [2.75 / 20, 0])
    np.testing.assert_allclose(score["self_fraction"], [0, 0])
    np.testing.assert_allclose(score["any_fraction"], score["branch_fraction"])


def test_detector_translation_zoom_and_homogeneous_scale_do_not_change_masks():
    crop = np.array([[0.4, 0, 119.5], [0, 0.4, 119.5], [0, 0, 1]])
    base = measure(*branching(), P)
    shifted = measure(*branching(), 7.5 * crop @ P)
    for k, arr in base.items():
        np.testing.assert_allclose(
            shifted[k], np.array(arr) * (0.4 if k == "projected_length_px" else 1)
        )


def test_fraction_is_a_union_even_if_two_branches_overlap():
    ref, roots, curves = branching()
    base = measure(ref, roots, curves, P)
    ref["B2"] = ref["B1"]
    roots["B2"] = 0
    curves["B2"] = curves["B1"]
    repeated = measure(ref, roots, curves, P)
    assert repeated == base


@pytest.mark.parametrize(
    "case",
    [
        "camera",
        "negative_depth",
        "key",
        "frame",
        "root",
        "nan",
        "detached",
        "collapsed",
    ],
)
def test_rejects_undefined_projections_and_invalid_trees(case):
    ref, roots, curves = branching()
    p = P.copy()
    if case == "camera":
        p[1] = p[2]
    if case == "negative_depth":
        p[2, 3] = -50
    if case == "key":
        del curves["M"]
    if case == "frame":
        curves["B1"] = curves["B1"][:1]
    if case == "root":
        roots["B1"] = 99
    if case == "nan":
        curves["M"][1, 2, 1] = np.nan
    if case == "detached":
        curves["B1"][0, 0, 0] += 1
    if case == "collapsed":
        curves["M"][0] = 0
    with pytest.raises(ValueError):
        measure(ref, roots, curves, p)
