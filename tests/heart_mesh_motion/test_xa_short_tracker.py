"""Short-window synthetic tests without image files."""

import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from ctdr_pipeline.heart_mesh_motion.xa_short_tracker import short_tracks


def _branch():
    y, x = np.indices((512, 512))
    shape = (abs(x-144) < 4) & (abs(y-190) < 50)
    shape |= (x > 144) & (x < 180) & (abs(y-190-.45*(x-144)) < 3)
    return gaussian_filter(shape.astype(np.float32), 1.1)


def test_window_fb_and_missing_contrast():
    rng = np.random.default_rng(700)
    y, x = np.indices((512, 512))
    base = .72 + .07*np.sin(.10*x+.06*y)
    base -= .15*np.exp(-.04*(y-.3*x-135)**2)
    a = _branch()
    frames = []
    shifts = [(0, 0), (15, -37), (29, -9), (-17, 22), (33, 18), (8, -4), (0, 0),
              (-41, 17), (7, 26), (-23, 13), (12, 16), (40, -4), (0, 0)]
    for t, (u, v) in enumerate(shifts):
        image = np.roll(a, (v, u), axis=(0, 1)) + np.roll(a, (130-u, 216+v), axis=(0, 1))
        scale = 0 if t == 8 else (.135 if t % 2 else .215)
        frames.append(base - scale * image + rng.normal(0, .006, base.shape))
    seeds = [[144, 190], [360, 320]]
    rows = short_tracks(np.array(frames, np.float32), 6, seeds)
    json.dumps(rows, allow_nan=False)
    for i, (pair, (u, v)) in enumerate(zip(rows, shifts)):
        if i in (0, 8, 12):
            assert all(not r["ok"] and r["xy"] is None for r in pair), (i, pair)
        else:
            for k, off in enumerate(((u, v), (v, -u))):
                assert pair[k]["ok"], (i, k, pair[k])
                np.testing.assert_allclose(pair[k]["xy"], np.add(seeds[k], off), atol=1.3)


def test_no_pure_background_or_duplicate_match():
    a = _branch()
    seeds = [[144, 190], [360, 320]]
    frames = np.stack([.8-.2*a]*3)
    assert not short_tracks(frames, 0, seeds)[1][0]["ok"]
    noisy = np.stack([.8-.2*a]*5)
    noisy += np.random.default_rng(220).normal(0, .006, noisy.shape)
    assert all(not pair[0]["ok"] for i, pair in enumerate(short_tracks(noisy, 2, seeds)) if i != 2)
    frames[1] = .8 - .2*(np.roll(a, -44, axis=1) + np.roll(a, 44, axis=1))
    frames[2] = .8
    assert not short_tracks(frames, 0, seeds)[1][0]["ok"]
    with pytest.raises(ValueError):
        short_tracks(frames, -1, seeds)
