import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import branch_phase as bp


def observations(values, start=0, scale=1.0, offset=0.0):
    return {
        i: dict(span_px=scale * x + offset, bend_height_px=2 * x + 10, proximal_side_support=True)
        for i, x in enumerate(values, start)
    }


def test_relative_time_with_distinct_scale_and_zero_index_check():
    signal = [3.0, 7.0, 9.0, 11.0, 4.0, 3.0, 8.0, 6.0, 2.0, 10.0, 12.0, 7.0]
    first = observations(signal, start=5)
    second = observations(signal, start=2, scale=1.8, offset=17.0)
    estimate = bp.alignment(first, second)
    row = estimate["best"]
    assert not estimate["phase_sync_verified"] and row["lag"] == -3
    assert (row["first"], row["last"], row["count"]) == (5, 16, 12)
    assert row["r"] == pytest.approx(1.0)
    assert row["change_r"] == pytest.approx(1.0)
    assert row["fixed_window"]["s1_indices"] == list(range(5, 14))
    assert row["fixed_window"]["paired_r"]["span_px"] == pytest.approx(1.0)
    assert bp.alignment(second, first)["best"]["lag"] == 3


def test_no_padding_missing_branches_or_constant_motion():
    a = observations([2, 1, 5, 6, 2, 1, 5, 6, 2, 1, 5])
    b = observations([2, 1, 5, 6, 2, 1, 5, 6, 2, 1, 5])
    a[5]["span_px"] = None
    assert bp.scan_offsets(a, b) == []
    assert bp.scan_offsets(observations([7] * 10), b) == []
    with pytest.raises(ValueError, match="Insufficient"):
        bp.alignment(a, b)


def test_periodic_alias_retained_and_bend_not_used_in_fit():
    a = observations([1, 7, 5, 2] * 4)
    b = observations([1, 7, 5, 2] * 4)
    for row in b.values():
        row["bend_height_px"] *= -1
    result = bp.alignment(a, b)
    assert result["best"]["lag"] == 0 and abs(result["alternative"]["lag"]) == 4
    assert result["best"]["bend_r"] == pytest.approx(-1.0)


def test_distal_connection_must_be_unique_and_supported():
    xy = np.column_stack([np.arange(5, 106), np.full(101, 40)])
    sk = np.zeros((80, 115), bool)
    sk[40, 5:106] = True
    sk[15:41, 35] = True
    assert bp.observe(xy, sk, [35, 42])["b"] is None
    sk[40:65, 90] = True
    row = bp.observe(xy, sk, [35, 42])
    assert row["proximal_side_support"]
    assert row["a"] == [35, 40] and row["b"] == [90, 40] and row["span_px"] == 55
    sk[40:65, 97] = True
    assert bp.observe(xy, sk, [35, 42])["span_px"] is None
    with pytest.raises(ValueError, match="off trunk"):
        bp.observe(xy, sk, [73, 40])
