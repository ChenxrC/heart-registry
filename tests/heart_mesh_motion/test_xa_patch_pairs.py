"""Synthetic controls for the server-only dense patch matcher."""

import json

import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter, shift

from ctdr_pipeline.heart_mesh_motion.xa_patch_pairs import match_patch_pair


def _texture(seed):
    f = gaussian_filter(np.random.default_rng(seed).normal(size=(512, 512)), 4.)
    return f/f.std()


def _cine(texture):
    image = (.5 + .09*texture).clip(.01, .99).astype("f")
    return np.broadcast_to(image, (6, 512, 512))


def _check(result):
    points, stats = result["points"], result["stats"]
    assert all(type(v) is int for v in stats.values())
    json.dumps(stats, allow_nan=False)
    assert points.shape == (stats["count"], 2, 2)
    assert np.isfinite(points).all()
    assert stats["count"] <= stats["context"] <= stats["repeatable"] <= stats["refined"]
    assert stats["refined"] <= stats["distinct"] <= stats["mutual"]
    for i, pair in enumerate(points):
        assert np.all(np.linalg.norm(points[:i]-pair, axis=2) >= 24.)
    return points


def test_subgrid_affine_dark_transits_and_exposure_changes():
    u = _texture(2)
    matrix = np.array([[1.03, -.08], [.07, .95]])
    offset = 255.5 - matrix @ np.full(2, 255.5) + np.array([30.5, -82.2])
    b = _cine(affine_transform(u, matrix, offset=offset, order=1, mode="nearest")).copy()
    for t, frame in enumerate(b):
        frame *= .8 + t*.03
        frame[75+50*t:82+50*t, 80:370] -= .35
    b = b.clip(0., 1.)
    before = b.copy()
    points = _check(match_patch_pair(_cine(u), b))
    assert np.array_equal(b, before)
    assert len(points) >= 15
    rc = points[:, :, ::-1]
    err = np.linalg.norm(rc[:, 0] - rc[:, 1] @ matrix.T - offset, axis=1)
    assert np.quantile(err, .95) < 2.


def test_weak_shared_texture_and_outer_context_rejection():
    a, other = _texture(2), _texture(7)
    b = .4*shift(a, (-10, 85), order=1) + np.sqrt(1-.4**2)*other
    pairs = _check(match_patch_pair(_cine(a), _cine(b)))
    assert len(pairs) >= 3
    assert np.max(np.linalg.norm(pairs[:, 1]-pairs[:, 0]-[85, -10], axis=1)) < 6.
    control = match_patch_pair(_cine(a), _cine(other))
    assert control["stats"]["repeatable"] > 0
    assert len(_check(control)) == 0


def test_ambiguous_fields_and_reversed_late_texture():
    u = _texture(2)
    y, x = np.indices((512, 512))
    for field in (np.ones_like(u), abs(y-x) < 8, np.tile(u[:32, :32], (16, 16))):
        assert not len(_check(match_patch_pair(_cine(field), _cine(field))))
    opposite = np.concatenate([_cine(u), _cine(-u)])
    result = match_patch_pair(_cine(u), opposite)
    assert result["stats"]["stable_b"] == 0
    assert not len(_check(result))


def test_input_validation():
    a = _cine(_texture(4))
    for invalid in (a[:3], a[0], a[:, :-1], a*np.nan):
        with pytest.raises(ValueError):
            match_patch_pair(a, invalid)
