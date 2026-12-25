"""Render synthetic geometry in memory. No files or patient data."""

import numpy as np
import pytest
from PIL import Image

from tools import rca_g_local_visual as visual
from tools.rca_e_projection import native


@pytest.fixture
def frame():
    raw = Image.new("L", (240, 240), 70)
    raw.info["note"] = "synthetic"
    return dict(
        raw=raw,
        observed=[native([[20, 80], [220, 80]])],
        before=native([[20, 52], [220, 52]]),
        after=native([[20, 95], [220, 95]]),
        roots=native([[40, 120], [135, 160]]),
        arms=[native([[175, 95], [175, 175]])],
    )


def test_preview_coordinates_and_independent_colours(frame):
    img = visual.render(**frame)
    assert img.mode == "RGB" and img.size == (240, 240) and not img.info
    pixels = np.asarray(img)
    assert (pixels[80, 73] == visual.XA).all()
    assert (pixels[95, 73] == visual.AFTER).all()
    assert (pixels[52, 22] == visual.BEFORE).all()
    assert (pixels[52, 27] == 70).all()
    assert (pixels[133, 175] == visual.ARM).all()
    assert (pixels[120, 35] == visual.WHITE).all()
    assert (pixels[160, 140] == visual.WHITE).all()
    assert (pixels[120, 40] == 70).all() and (pixels[160, 135] == 70).all()
    assert (np.asarray(frame["raw"]) == 70).all()
    # Gaps are sparse and drawn between lines; no blanket colour on the image.
    pink = (pixels[88] == visual.GAP).all(axis=1)
    assert 1 <= pink.sum() <= 3
    assert (pixels[190:] == 70).all()


def test_no_false_connection_between_xa_segments(frame):
    frame["observed"] = [
        native([[20, 80], [90, 80]]),
        native([[147, 80], [220, 80]]),
    ]
    frame["arms"] = None
    pixels = np.asarray(visual.render(**frame))
    assert (pixels[76:93, 94:143] == 70).all()
    assert (pixels[133, 175] == 70).all()
    assert (pixels[80, 84] == visual.XA).all()
    assert (pixels[80, 151] == visual.XA).all()


def test_exact_overlap_and_distal_endpoints_do_not_imply_a_gap(frame):
    frame["after"] = native([[5, 80], [80, 80], [80, 80], [230, 80]])
    pixels = np.asarray(visual.render(**frame))
    assert not (pixels == visual.GAP).all(axis=2).any()
    assert (pixels[80, 124] == visual.AFTER).all()


def test_dashes_are_invariant_to_vertex_count_and_do_not_clamp_crop(frame):
    frame["roots"] = native([[0, 0], [239, 239]])
    frame["arms"] = [native([[-10, 20], [-10, 210]])]
    before = np.asarray(visual.render(**frame))
    assert before[:15, :15].max() == 255 and before[-15:, -15:].max() == 255
    assert (before[30:180, 0] == 70).all()
    frame["before"] = native([[x, 52] for x in range(20, 221, 2)])
    dense = np.asarray(visual.render(**frame))
    np.testing.assert_array_equal(before[52, :, 0] > 190, dense[52, :, 0] > 190)


@pytest.mark.parametrize(
    "bad",
    [
        dict(raw=Image.new("L", (512, 512))),
        dict(raw=Image.new("RGB", (240, 240))),
        dict(observed=[[[100, 20], [np.nan, 80]]]),
        dict(after=[[100, 90]]),
        dict(roots=np.zeros((3, 2))),
        dict(arms=[np.zeros((3, 2))] * 3),
    ],
)
def test_rejects_invalid_geometry(frame, bad):
    with pytest.raises(ValueError):
        visual.render(**(frame | bad))
