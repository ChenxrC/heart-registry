"""Synthetic XA split-half matching. No case data or projections are needed."""

import json

import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter

from ctdr_pipeline.heart_mesh_motion.xa_static_pairs import match_static_pair


def _texture(seed):
    field = gaussian_filter(np.random.default_rng(seed).normal(size=(512, 512)), 5.)
    return (.5 + .09*field/field.std()).clip(.01, .99).astype("f")


def _cine(image, n=6):
    return np.broadcast_to(image, (n, 512, 512))


def _check(result):
    pts, stats = result["points"], result["stats"]
    assert pts.shape == (stats["count"], 2, 2)
    assert np.isfinite(pts).all()
    assert all(type(v) is int for v in stats.values())
    json.dumps(stats, allow_nan=False)
    return pts


def test_affine_xy_direction_and_robustness_to_transient_lines():
    a = _texture(2)
    matrix = np.array([[.96, .18], [-.11, 1.08]])
    offset = 255.5 - matrix @ np.full(2, 255.5) + np.array([50., -26.])
    b = affine_transform(a, matrix, offset=offset, order=1, mode="nearest")
    frames = _cine(b, 9).copy()
    rng = np.random.default_rng(5)
    for t, f in enumerate(frames):
        f[:] = .85*f + .01*t + rng.normal(0., .005, f.shape)
        f[60+45*t:67+45*t, 100:420] -= .35
    frames = frames.clip(0., 1.)
    before = frames.copy()
    pairs = _check(match_static_pair(_cine(a), frames))
    assert len(pairs) >= 12
    assert np.array_equal(frames, before)
    row_col = pairs[:, :, ::-1]
    err = np.linalg.norm(row_col[:, 0] - row_col[:, 1] @ matrix.T - offset, axis=1)
    assert np.median(err) < 1. and np.quantile(err, .95) < 3.
    for i, p in enumerate(pairs):
        assert np.all(np.linalg.norm(pairs[:i] - p, axis=2) >= 24.)


def test_unrelated_second_half_cannot_validate_first():
    a = _texture(2)
    b = np.stack([a, a, _texture(8), _texture(8)])
    result = match_static_pair(_cine(a), b)
    assert result["stats"]["early_matches"] >= 12
    assert len(_check(result)) == 0


def test_flat_periodic_single_line_and_border_only_are_rejected():
    border = np.zeros((512, 512), "f")
    border[:32] = _texture(3)[:32]
    y, x = np.indices(border.shape)
    for image in (border*0, border, abs(y-1.25*x) < 4,
                  np.tile(_texture(2)[:32, :32], (16, 16))):
        assert len(_check(match_static_pair(_cine(image), _cine(image)))) == 0


def test_invalid_input_fails_before_feature_extraction():
    reference = _cine(_texture(4))
    for bad in (reference[:3], reference[:, 1:], reference[0], reference*np.nan):
        with pytest.raises(ValueError):
            match_static_pair(reference, bad)
