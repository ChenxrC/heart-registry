"""Native S7 image controls on synthetic dark silhouettes."""

import json

import numpy as np
import pytest

from experiments.heart_mesh_dynamic.probes.shade_evidence import evaluate


TRACE = np.array([[130, 190], [310, 190], [310, 360], [130, 360], [130, 194]])


def _images(n):
    card = np.zeros((512, 512), np.float32)
    card[275:361, 130:311] = 40
    vessels = np.zeros_like(card)
    vessels[190:275, 130:311] = 40
    full = card + vessels + 100
    raw = np.repeat((250 - full).astype(np.uint8)[None], n, axis=0)
    raw[:, :, :58] = 0
    raw[:, :, 454:] = 0
    fixed = [np.roll(x, 60, axis=1) for x in (full, card, vessels)]
    moving = [np.repeat(x[None], n, axis=0) for x in (full, card, vessels)]
    return raw, *fixed, *moving


def test_dark_contrast_support_and_ablation():
    result = evaluate([TRACE], *_images(1))
    json.dumps(result, allow_nan=False)
    assert result["frames"][0]["gap_px"] == 4
    mean = result["mean"]
    assert mean["raw"] == dict(inside=110, outside=150, contrast=40)
    a = mean["adjusted"]
    assert a["contrast"]["full"]["contrast"] == 40
    assert a["contrast"]["background"]["contrast"] == 0
    assert a["dice"]["card"] < a["dice"]["combined"] == 1
    assert a["coverage"]["combined"] == 1
    assert a["upper_coverage"]["card"] == 0
    assert a["upper_coverage"]["vessels"] > 0
    assert mean["fixed"]["dice"]["combined"] < 1
    for freq in ("low", "bandpass"):
        assert a["ncc"][freq]["full"] == pytest.approx(1, abs=1e-6)
        assert a["ncc"][freq]["background"] is None
        assert mean["fixed"]["ncc"][freq]["full"] < 0.9


def test_open_or_invalid_arcs_do_not_create_silhouettes():
    result = evaluate([TRACE, TRACE[:-1], TRACE * np.nan], *_images(3))
    json.dumps(result, allow_nan=False)
    assert result["n_valid"] == 1
    assert [r["reason"] for r in result["frames"]] == [None, "open_arc", "invalid_xy"]
    assert result["mean"]["adjusted"] == result["frames"][0]["adjusted"]
    assert evaluate([TRACE[:-1]], *_images(1))["mean"] is None


def test_frame_mismatch_fails_before_scoring():
    with pytest.raises(ValueError, match="shape"):
        evaluate([TRACE, TRACE], *_images(1))


def test_each_frame_uses_its_own_projection_and_trace():
    images = _images(2)
    for image in images[-3:]:
        image[1] = np.roll(image[1], 40, axis=0)
    frames = evaluate([TRACE, TRACE + [0, 40]], *images)["frames"]
    assert [row["adjusted"]["dice"]["combined"] for row in frames] == [1, 1]
    assert frames[1]["adjusted"]["upper_coverage"]["card"] == 0
    crossing = np.array([[130, 190], [310, 300], [310, 190], [130, 360], [130, 190]])
    assert evaluate([crossing], *_images(1))["frames"][0]["proper_crossings"] == 1
