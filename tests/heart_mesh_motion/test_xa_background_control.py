"""Synthetic paired exposures for the near-angle consistency control."""

import json

import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter

from ctdr_pipeline.heart_mesh_motion.xa_background_control import background_control


def _texture(seed):
    field = gaussian_filter(np.random.default_rng(seed).normal(size=(512, 512)), 4.)
    return (.5 + .10*field/field.std()).astype("f4")


def _static(image):
    return np.broadcast_to(image, (4, 512, 512))


def _noisy(image, seed):
    stack = image + np.random.default_rng(seed).normal(0, .03, (8, 512, 512))
    for j, frame in enumerate(stack):
        y = 100 + 28*j
        frame[y:y+14, 105:381] -= .32
    return stack.astype("f4")


@pytest.mark.parametrize("shift,scale", [((0, 0), 1.), ((-32.5, 19.25), .96), ((15.2, -24.7), 1.07)])
def test_recovers_xy_after_scaling_and_ignores_dark_transients(shift, scale):
    ref = _texture(4)
    mov = affine_transform(ref, np.eye(2)*scale, offset=255.5*(1-scale)+np.array(shift)[::-1],
                           order=1, mode="nearest")
    result = background_control(_noisy(ref, 7), _noisy(mov, 11), scale)
    json.dumps(result, allow_nan=False)
    assert result["reliable"] and result["status"] == "consistent"
    np.testing.assert_allclose(result["shift_xy"], shift, atol=.25)
    for key in ("fit", "held"):
        assert result[key]["stable"] >= 4
        assert result[key]["after_ncc"] > .9


def test_held_areas_may_reject_but_do_not_move_fit():
    ref, other = _texture(9), _texture(77)
    mov = ref.copy()
    for j, y in enumerate(range(72, 400, 64)):
        for i, x in enumerate(range(72, 400, 64)):
            if (i+j) % 2:
                box = np.s_[y-5:y+53, x-5:x+53]
                mov[box] = other[box]
    result = background_control(_static(ref), _static(mov))
    assert result["status"] == "held_inconsistent"
    assert not result["reliable"]
    assert result["fit"]["support"] > 12
    np.testing.assert_allclose(result["shift_xy"], [0, 0], atol=.1)


def test_rejects_temporally_unstable_texture_even_if_exposures_match():
    a, b = _texture(8), _texture(11)
    cine = np.stack([a, a, b, b])
    assert not background_control(cine, cine)["reliable"]


def test_rejects_ambiguity_and_missing_texture():
    repeated = np.tile(_texture(2)[:30, :30], (18, 18))[:512, :512]
    for texture in (repeated, np.zeros_like(repeated)):
        result = background_control(_static(texture), _static(texture))
        json.dumps(result, allow_nan=False)
        assert not result["reliable"]
        assert result["shift_xy"] is None


def test_invalid_geometry_and_pixels():
    cine = np.zeros((4, 512, 512), dtype=np.float32)
    with pytest.raises(ValueError):
        background_control(cine, cine, np.nan)
    with pytest.raises(ValueError):
        background_control(cine[:3], cine)
    cine[1, 50, 50] = np.nan
    with pytest.raises(ValueError):
        background_control(cine, cine)
