"""Synthetic 512-square native XA validation points; no clinical files."""

import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from ctdr_pipeline.heart_mesh_motion.xa_landmark_tracker import track_landmarks


def cine():
    rng = np.random.default_rng(201)
    y, x = np.indices((512, 512))
    # Strong stationary background over the moving features.
    background = .67 + .08 * np.sin(.11*x + .09*y)
    background -= .22 * np.exp(-.04 * (y - .25*x - 120)**2)
    background -= .13 * np.exp(-.035 * (y + .54*x - 515)**2)
    motion = np.array([[[-43, 26], [15, -21]], [[17, -12], [-27, -25]],
                       [[0, 0], [0, 0]], [[29, 16], [11, 19]], [[-2, 3], [0, 2]],
                       [[-51, -7], [36, 28]], [[15, -30], [-12, 11]]])
    centers = np.array([[139.2, 167.3], [358.4, 315.6]]) + motion
    images = []
    for t, pair in enumerate(centers):
        img = background.copy()
        for k, (u, v) in enumerate(pair):
            if t == 4:  # no contrast
                continue
            r = np.deg2rad([16., 0., 0., -8., 0., 8., -16.][t])
            dx = (x-u)*np.cos(r) - (y-v)*np.sin(r)
            dy = (y-v)*np.cos(r) + (x-u)*np.sin(r)
            line = (np.abs(dx) < 3.5) & (np.abs(dy) < 49)
            arm = (dx > 0) & (dx < 43) & (np.abs(dy-(.45-k)*dx) < 2.8)
            mask = gaussian_filter((line | arm).astype(float), 1.1)
            img -= (.12 if t in (1, 5) else .22) * mask
        images.append(img + rng.normal(0, .007, img.shape))
    return np.asarray(images, np.float32), centers


def test_bidirectional_native_coordinates_visibility_and_reacquisition():
    frames, xy = cine()
    assert 0 <= frames.min() < frames.max() <= 1
    result = track_landmarks(frames, 2, xy[2])
    json.dumps(result, allow_nan=False)
    assert len(result) == len(frames)
    for t, pair in enumerate(result):
        assert len(pair) == 2
        for k, row in enumerate(pair):
            if t == 4:
                assert not row["ok"] and row["xy"] is None
                continue
            assert row["ok"], (t, k, row)
            np.testing.assert_allclose(row["xy"], xy[t, k], atol=1.)
            if t == 2:
                assert row["reason"] == "manual" and row["xy"] == xy[t, k].tolist()
            else:
                assert row["fb_px"] < 1.5


def test_no_tracking_for_static_scene_or_duplicate_peak():
    ys, xs = np.indices((512, 512))
    image = np.full((512, 512), .75, np.float32)
    traces = (np.abs(xs-159) < 3) & (np.abs(ys-168) < 23)
    traces |= (xs >= 159) & (xs < 182) & (np.abs(ys-168) < 3)
    image[traces] = .22
    pair = [[159, 168], [355, 280]]
    rows = track_landmarks(np.stack([image]*3), 1, pair)
    assert all(not row["ok"] for row in rows[2])
    duplicate = np.minimum(np.roll(image, 45, axis=1), np.roll(image, -45, axis=1))
    series = np.stack([image, duplicate, np.full_like(image, .75)])
    rows = track_landmarks(series, 0, pair)
    assert rows[1][0]["reason"] == "ambiguous"
    assert rows[1][0]["xy"] is None


def test_invalid_tracking_inputs():
    frames = np.zeros((2, 512, 512), dtype=np.float32)
    pts = [[100, 200], [300, 300]]
    for f, t, p in ((frames, 2, pts), (frames[:, :200], 0, pts), (frames, 0, pts[:1]),
                    (frames, -1, pts), (frames, 0, [pts[0], pts[0]]), (frames+2, 0, pts)):
        with pytest.raises(ValueError):
            track_landmarks(f, t, p)
