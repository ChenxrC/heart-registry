"""Anisotropic oblique phantom and synthetic 2-D branch tracks only."""

import numpy as np
import pytest
from PIL import Image

from tools import rca_e_projection as proj
from tools.rca_g_tree_visual import make_ct, make_xa


def _rgb(image):
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB" and image.size == (240, 240)
    assert not image.info
    return np.asarray(image).astype(int)


def test_oblique_slab_uses_mm_and_preserves_lumen_at_root():
    pitch = np.array([0.9, 0.5, 0.45])
    root = np.array([18, 18, 18])
    main = np.array([1, 1, 0]) / np.sqrt(2)
    side = np.array([1, -1, 2]) / np.sqrt(6)
    normal = np.cross(side, main)
    coords = np.indices((41, 73, 81)).transpose(1, 2, 3, 0) * pitch - root
    x, y, depth = (coords @ v for v in (side, main, normal))
    vol = np.zeros(x.shape, np.int16)
    vol[(x**2 + depth**2) < 1.6**2] = 450
    vol[(x > 0) & (x < 10) & (y**2 + depth**2 < 1.25**2)] = 400
    # A dense object far behind the bifurcation must not leak into the MIP.
    vol[(x < -4) & (depth > 7)] = 1100
    trunk = [root - 12 * main, root + 14 * main]  # coarse, no sample at root
    arm = [root, root, root + 10 * side]
    rgb = _rgb(make_ct(vol, pitch, trunk, arm))
    assert rgb[118:122, 88:92].min() > 170
    assert rgb[60, 86].min() > 165 and rgb[182, 86].min() > 165
    assert rgb[116, 150].min() > 140
    assert rgb[120, 30].max() < 50
    assert (rgb[116:124, 112:162, 2] - rgb[116:124, 112:162, 0]).max() > 100


def test_collinear_fallback_and_degenerate_geometry():
    vol = np.zeros((30, 30, 30), np.int16)
    trunk = [[0, 15, 15], [29, 15, 15]]
    arm = [[10, 15, 15], [18, 15, 15]]
    _rgb(make_ct(vol, [1, 1, 1], trunk, arm))
    with pytest.raises(ValueError):
        make_ct(vol, [1, 0, 1], trunk, arm)
    with pytest.raises(ValueError):
        make_ct(vol, [1, 1, 1], trunk, [arm[0]] * 2)


def test_xa_native_to_preview_focus_and_absolute_direction():
    raw = Image.new("L", (240, 240), 77)
    raw.info["note"] = "synthetic"
    tracks = [proj.native([[70, y], [159, y]]) for y in (52, 184)]
    roots = proj.native([[40, 120], [200, 90]])
    # Both absolute XY points are rightward/leftward, not direction vectors.
    directions = proj.native([[95, 120], [160, 90]])
    a, b, all_views = [
        _rgb(make_xa(raw, tracks, roots, directions, i)) for i in (0, 1, None)
    ]
    assert (np.asarray(raw) == 77).all()
    assert a[52, 104, 2] > b[52, 104, 2] + 30
    assert b[184, 104, 2] > a[184, 104, 2] + 30
    np.testing.assert_array_equal(a[52, 104], all_views[52, 104])
    np.testing.assert_array_equal(b[184, 104], all_views[184, 104])
    assert a[120, 35, 1] > 190 and a[120, 50, 1] > 180  # A and arrow
    assert a[90, 205, 0] > 190 and a[90, 190, 0] > 180  # B and arrow
    assert (a[120, 40] == 77).all() and (a[90, 200] == 77).all()
    assert (a[120, 95] == 77).all()


def test_xa_crop_edges_and_no_fake_roots():
    raw = Image.new("RGB", (240, 240), (80, 80, 80))
    roots = proj.native([[0, 0], [239, 239]])
    tracks = [proj.native([[-80, 100], [-30, 100]])]
    rgb = _rgb(make_xa(raw, tracks, roots, [None, None], None))
    assert (rgb[80:120] == 80).all()
    assert rgb[:15, :15, 1].max() > 190
    assert rgb[-15:, -15:, 0].max() > 190
    crossing = [proj.native([[-10, 100], [250, 100]])]
    clipped = _rgb(make_xa(raw, crossing, roots, None, None))
    assert clipped[100, 120, 2] > 160
    assert clipped[84:96, 211:, 2].max() > 160  # visible C1 label
    with pytest.raises(ValueError):
        make_xa(raw, tracks, roots, None, 1)
    with pytest.raises(ValueError):
        make_xa(raw.resize((512, 512)), tracks, roots, None, None)
