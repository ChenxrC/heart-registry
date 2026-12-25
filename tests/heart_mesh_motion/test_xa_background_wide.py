"""Wide-field checks use synthetic texture only."""

import json

import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter

from ctdr_pipeline.heart_mesh_motion.xa_background_wide import reciprocal_control, wide_control


def _texture(seed):
    a = gaussian_filter(np.random.default_rng(seed).normal(size=(512, 512)), 5.)
    return (.5 + .10*a/a.std()).astype("f4")


def _stack(im):
    return np.broadcast_to(im, (6, 512, 512))


@pytest.mark.parametrize("shift,scale", [((132, -48), 1.), ((-112, 20), .95), ((0, 0), 1.)])
def test_wide_magnitude_and_scale_with_transient_dark_lines(shift, scale):
    ref = _texture(11)
    mov = affine_transform(ref, np.eye(2)*scale, offset=255.5*(1-scale)+np.array(shift)[::-1],
                           order=1, mode="nearest")
    frames = _stack(mov).copy()
    for j, frame in enumerate(frames):
        frame[72+40*j:91+40*j, 107:412] -= .35
    result = wide_control(_stack(ref), frames, 1.)
    assert set(result) == {"status", "magnitude_px", "scale", "before_ncc", "after_ncc", "support", "held"}
    json.dumps(result, allow_nan=False)
    assert result["status"] == "consistent"
    assert result["magnitude_px"] == pytest.approx(np.linalg.norm(shift), abs=3)
    assert result["scale"] == pytest.approx(scale)
    assert result["support"] >= 4 and result["held"] >= 4
    assert result["after_ncc"] > .8


def test_single_edge_periodic_and_flat_rejected():
    y, x = np.indices((512, 512))
    for a in [np.zeros_like(x), y > 1.2*x, np.tile(_texture(3)[:32, :32], (16, 16))]:
        result = wide_control(_stack(a), _stack(a))
        assert result["status"] != "consistent"
        json.dumps(result, allow_nan=False)


def test_different_late_frames_rejected_without_changing_fit():
    a, b = _texture(2), _texture(18)
    result = wide_control(_stack(a), np.stack([a, a, b, b]))
    assert result["status"] != "consistent"
    assert result["magnitude_px"] == 0.
    assert result["after_ncc"] < .22


def test_second_half_held_tiles_reject_spatial_outliers():
    a, b = _texture(4), _texture(15)
    mov = _stack(a).copy()
    for i in range(1, 7):
        for j in range(1, 7):
            if (i+j) % 2:
                box = np.s_[64*i:64*(i+1), 64*j:64*(j+1)]
                mov[(slice(3, None), *box)] = b[box]
    result = wide_control(_stack(a), mov)
    assert result["status"] == "held_inconsistent"
    assert result["magnitude_px"] == 0.
    assert result["support"] >= 4


def test_wide_bad_inputs():
    a = _stack(_texture(19))
    with pytest.raises(ValueError):
        wide_control(a[:2], a)
    with pytest.raises(ValueError):
        wide_control(a, a, np.nan)


def test_reciprocal_local_only():
    a = _texture(8)
    b = affine_transform(a, np.eye(2), offset=[-8., 40.], order=1, mode="nearest")
    ok = reciprocal_control(_stack(a), _stack(b))
    assert ok["reciprocal"] and ok["closure_px"] <= 6
    assert "shift_xy" not in ok
    bad = reciprocal_control(_stack(a), _stack(_texture(4)))
    assert not bad["reciprocal"] and bad["closure_px"] is None
