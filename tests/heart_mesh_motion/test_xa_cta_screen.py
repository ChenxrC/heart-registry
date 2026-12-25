"""Synthetic, non-clinical tests for the aggregate-only CT quality check."""
import json

import numpy as np
import pytest

from tools.collect_rca_cta_screen import _density_check, _series_flags, screen_code


def test_overlapping_thick_slices_no_inference_of_contrast():
    data = [dict(ImageOrientationPatient=[1, 0, 0, 0, 1, 0], PixelSpacing=[.68, .68],
                 SliceThickness=2, ImagePositionPatient=[0, 0, z],
                 SeriesDescription="PRIVATE CHEST") for z in (2, 0, 1)]
    result = _series_flags(data)
    assert result["step_mm"] == 1 and result["thickness_mm"] == 2
    assert result["chest_text"] and not result["contrast_tags"]
    assert "PRIVATE" not in json.dumps(result)
    data[1].update(ContrastBolusVolume=30, CardiacSynchronizationTechnique="PROSPECTIVE")
    assert _series_flags(data)["sync_tags"] and _series_flags(data)["contrast_tags"]
    with pytest.raises(ValueError):
        _series_flags(data + [data[0]])


@pytest.mark.parametrize("hu,expected", [(180, [True, True, False, False]),
                                          (270, [True]*4), (810, [False]*4)])
def test_box_signal_is_ordered_and_excludes_extreme_densities(hu, expected):
    r, c = np.mgrid[238:271,238:271].reshape(2, -1)
    weight = np.full(r.shape, (hu-145)/620)
    rows = [(np.array([0, 0, z]), r, c, weight) for z in range(25)]
    data = _density_check(rows, np.array([255., 255., 12.]), np.array([1, 0, 0]), np.array([0, 1, 0]))
    assert [m["reaches_90pct"] for m in data["metrics"]] == expected
    assert all(m["peak_fraction"] in (0., 1.) for m in data["metrics"])


def test_cta_request_drops_raw_findings():
    plan = {"token": dict(label="A", study="key", runs={"1": dict(key="ref", points="NEVER_SEND")})}
    for active in (False, True):
        code = screen_code(plan, "x", active)
        assert "NEVER_SEND" not in code
        assert ("pixel_array" in code) == active
