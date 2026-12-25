"""No project images or projections. Check the grayscale spot test in isolation."""

import json
import numpy as np
import pytest
from PIL import Image
from tools import rca_g_pulse_audit as check


def test_ridge_center_from_grayscale():
    _, col = np.mgrid[:80, :80]
    image = 190.0 - 100.0 * np.exp(-0.5 * ((col - 41.25) / 2.2) ** 2)
    section = check._section(image, (40, 50), (0, 1))
    assert section["reason"] == "visible"
    np.testing.assert_allclose(section["xy_preview"], [41.25, 50], atol=0.1)
    assert section["width_preview_px"] == pytest.approx(5.3, abs=0.25)


@pytest.mark.parametrize(
    "contrast,center,reason", [(7, 40, "weak"), (90, 2, "cropped")]
)
def test_rejects_low_signal_or_truncation(contrast, center, reason):
    _, col = np.mgrid[:80, :80]
    image = 180.0 - contrast * np.exp(-0.5 * ((col - center) / 2.0) ** 2)
    section = check._section(image, (center, 50), (0, 1))
    assert section["reason"] == reason
    assert "xy_preview" not in section


def test_distance_to_segments_with_duplicate_vertices_and_endpoints():
    path = np.array([[0.0, 0], [0, 0], [3, 0], [3, 4]])
    assert check._distance([1, -2], path) == 2
    assert check._distance([3, 9], path) == 5
    assert check._distance([3, 1.5], path) == 0


def test_fixed_visibility_native_scale_and_swap(monkeypatch):
    # Five vertical sections share one native x-coordinate. The last two
    # are in a flat region. Do not replace missing observations by zero errors.
    key = (3, 6)
    monkeypatch.setattr(check, "GUIDE_KEYS", (key,))
    monkeypatch.setattr(
        check,
        "_guides",
        lambda root: {key: ([(45, 20), (45, 40)], [(45, 60)], [(45, 160), (45, 190)])},
    )
    row, col = np.mgrid[:240, :240]
    image = 180.0 - 90.0 * np.exp(-0.5 * ((col - 45) / 2.0) ** 2) * (row < 100)

    def open_gray(path):
        assert path.as_posix() == "rca_g_coupled_01/images/s3_6.png"
        return Image.fromarray(image.astype(np.uint8))

    monkeypatch.setattr(Image, "open", open_gray)
    old = np.column_stack(
        [np.full(193, 61.5 + (45.5 + 2) * 388 / 240), np.linspace(0, 511, 193)]
    )
    new = old - np.array([2 * 388 / 240, 0])
    forward = check.audit(".", {key: old}, {key: new})
    reverse = check.audit(".", {key: new}, {key: old})
    json.dumps(forward, allow_nan=False)
    score = forward["summary"]
    assert forward["frames"]["S3/6"] == score
    assert score["total"] == 5 and score["visible"] == score["improved"] == 3
    assert score["before_px"] == pytest.approx(2 * 388 / 240, abs=0.0001)
    assert score["after_px"] == 0
    assert reverse["summary"]["delta_px"] == -score["delta_px"]
    assert [s.get("xy_preview") for s in forward["sections"]] == [
        s.get("xy_preview") for s in reverse["sections"]
    ]
    assert forward["by_frame_segment"]["S3/6"]["oblique"]["before_px"] is None
    assert forward["segments"]["oblique"]["visible"] == 0


def test_requires_all_named_exposures(monkeypatch):
    monkeypatch.setattr(check, "_observations", lambda root: [])
    with pytest.raises(ValueError, match="193"):
        check.audit(None, {}, {})


def test_private_input_requires_complete_finite_sections(tmp_path):
    src = tmp_path / "rca_g_pulse_guides.local.json"
    with pytest.raises(FileNotFoundError):
        check._guides(tmp_path)
    values = {f"S{v}/{t}": [[[1, 2]], [[2, 3]], [[3, 4]]] for v, t in check.GUIDE_KEYS}
    src.write_text(json.dumps(values))
    assert tuple(check._guides(tmp_path)) == check.GUIDE_KEYS
    for bad in ([], [[240, 1]], [[1, float("nan")]], [[1, 2, 3]]):
        values["S2/4"][0] = bad
        src.write_text(json.dumps(values))
        with pytest.raises(ValueError, match="finite XY"):
            check._guides(tmp_path)
