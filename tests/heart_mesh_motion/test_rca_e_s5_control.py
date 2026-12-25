"""Only synthetic probability maps. No reference frame, network or case data."""

import numpy as np
import pytest
from scipy import ndimage as nd

from tools import rca_e_s5_control as optic


def two_limbs(width=8, first=0):
    score = np.zeros((240, 240), np.float32)
    score[72 : 72 + width, first:114] = 0.95
    score[164 : 164 + width, first:128] = 0.93
    return score


@pytest.mark.parametrize("offset", [0, 12, 19])
def test_pair_without_branch_points_or_template(offset):
    source = two_limbs(first=offset)
    source.setflags(write=False)
    row = optic.control(source)
    assert row["stable"] and row["reason"] == "ok"
    assert row["coverage"] == pytest.approx(1) and row["p95_px"] == 0
    a, b = row["lines"]
    assert a[0, 0] > a[-1, 0] and b[0, 0] < b[-1, 0]
    assert all(q[:, 0].min() >= offset for q in (a, b))
    assert a[:, 1].max() < b[:, 1].min()
    assert min(len(a), len(b)) > 60


def test_rim_and_crossing_are_not_used_as_the_trunk():
    score = two_limbs()
    score[72:165, :3] = 0.95
    score[25:125, 50:53] = 0.95
    score[138:210, 87:90] = 0.78
    score[166:169, 125:202] = 0.92
    row = optic.control(score)
    assert row["stable"]
    upper, lower = row["lines"]
    assert upper[:, 0].min() >= 6 and lower[:, 0].min() >= 6
    assert upper[:, 1].max() <= 80 and lower[:, 1].min() >= 161
    assert lower[-1, 0] < 135


def test_moving_endpoint_uses_common_arc_and_reports_fraction():
    score = two_limbs()
    score[72:80, 114:142] = 0.34
    row = optic.control(score)
    assert row["stable"]
    assert 0.70 < row["coverage"] < 0.84
    assert row["lines"][0][0, 0] <= 114
    score[72:80, 142:205] = 0.34
    row = optic.control(score)
    assert not row["lines"] and not row["stable"]
    assert row["coverage"] < optic.MIN_COMMON
    assert row["reason"] == "low_overlap"


def test_no_interpolation_across_an_internal_gap():
    score = two_limbs()
    score[72:80, 64:81] = 0
    row = optic.control(score)
    assert row["stable"]
    assert row["lines"][0][:, 0].max() < 64


@pytest.mark.parametrize(
    "mode", ["blank", "single", "interior", "thin", "ambiguous", "vertical", "short"]
)
def test_no_suitable_pair(mode):
    a = two_limbs()
    if mode == "blank":
        a[:] = 0
    elif mode == "single":
        a[130:] = 0
    elif mode == "interior":
        a[:, :52] = 0
    elif mode == "thin":
        a = two_limbs(width=3)
    elif mode == "ambiguous":
        a[120:128, :120] = 0.96
    elif mode == "vertical":
        a = a.T
    else:
        a[:, 32:] = 0
    row = optic.control(a)
    assert not row["stable"] and row["lines"] == []


def test_curved_with_joint_at_multiple_thresholds():
    a = two_limbs()
    a[30:75, 86:89] = 0.31
    a[164:214, 79:83] = 0.98
    a = nd.gaussian_filter(a, 1.0)
    for i in range(a.shape[1]):
        a[:, i] = nd.shift(a[:, i], 13.0 * np.sin(i / 31.0), order=1)
    row = optic.control(a)
    assert row["stable"]
    assert all(np.ptp(line[:, 1]) >= 10 for line in row["lines"])
    assert row["p95_px"] <= 4


def test_high_threshold_removes_one_arm():
    a = two_limbs()
    a[164:172, 32:44] = 0.34
    row = optic.control(a)
    assert not row["stable"] and row["reason"] == "threshold_no_supported_pair"


def test_internal_shape_difference_cannot_be_clipped_away():
    x = np.arange(100.0)
    straight = np.column_stack((x, x * 0))
    divergent = np.column_stack((x, 16 * np.sin(x / 99.0 * np.pi)))
    _, p95, fraction = optic._overlap((straight, divergent, straight.copy()))
    assert fraction > 0.8 and p95 > optic.MAX_P95


@pytest.mark.parametrize(
    "a",
    [
        np.zeros((240, 250)),
        np.full((240, 240), np.nan),
        np.full((240, 240), 1.5),
        np.full((240, 240), -0.1),
    ],
)
def test_reject_invalid_map(a):
    with pytest.raises(ValueError, match="probability"):
        optic.control(a)
