"""Analytic solids independent of any patient model or image."""

import json

import numpy as np
import pytest

from tools import rca_g_heart_raster as raster


def box(lo=(-4.0, -3.0, -2.0), hi=(4.0, 3.0, 2.0)):
    unit = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ]
    )
    xyz = np.asarray(lo) + unit * (np.asarray(hi) - lo)
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
    )
    return xyz, faces


def join(*meshes):
    return (
        np.vstack([x for x, _ in meshes]),
        np.vstack([f + i * 8 for i, (_, f) in enumerate(meshes)]),
    )


def camera(degrees=0, cx=22.0, cy=21.5):
    theta = np.deg2rad(degrees)
    u, v = np.cos(theta), np.sin(theta)
    r = np.array([[u, 0, -v], [0, 1.0, 0], [v, 0, u]])
    k = np.array([[141.7, 0.3, -cx], [0.0, 143.8, -cy], [0.0, 0.0, -1.0]])
    return k @ np.column_stack((r, [0.0, 0.0, -61.0]))


def analytic_box(x, p, w):
    # Independent 3-D interval clipping instead of projecting any triangles.
    inv = np.linalg.inv(p[:, :3])
    source = -inv @ p[:, 3]
    y, u = np.indices((w, w))
    rays = np.stack([u, y, np.ones_like(u)], axis=-1) @ inv.T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    with np.errstate(divide="ignore"):
        a = (x.min(0) - source) / rays
        b = (x.max(0) - source) / rays
    entry = np.minimum(a, b).max(-1)
    exit = np.maximum(a, b).min(-1)
    return np.maximum(exit - entry, 0)


@pytest.mark.parametrize("backend", ["numpy", "auto"])
@pytest.mark.parametrize(
    "angle,cx,cy", [(0, 22.3, 21.7), (42, 12.6, 29.2), (80, 2.4, -1.6)]
)
def test_oblique_box_metric_chords_including_clipped_edges(backend, angle, cx, cy):
    x, f = box()
    p = camera(angle, cx, cy)
    reference = analytic_box(x, p, 44)
    actual = raster.thickness(x, f, p, width=44, backend=backend)
    assert actual.dtype == np.float32 and actual.shape == (44, 44)
    assert np.any(actual > 0)
    np.testing.assert_allclose(actual, reference, atol=1e-6)
    # Homogeneous scaling and globally flipped detector handedness are harmless.
    np.testing.assert_allclose(
        raster.thickness(x, f, 3.4 * p, 44, backend=backend), reference, atol=1e-6
    )
    mirror = np.array([[-1, 0, 43], [0, 1, 0], [0, 0, 1.0]])
    np.testing.assert_allclose(
        raster.thickness(x, f, mirror @ p, 44, backend=backend),
        actual[:, ::-1],
        atol=1e-6,
    )


def test_winding_independence_and_shared_diagonal():
    x, f = box()
    p = camera(0, 20, 20)
    standard = raster.thickness(x, f, p, 41)
    assert standard[20, 20] == pytest.approx(4.0)
    flipped = f.copy()
    flipped[::2] = flipped[::2, ::-1]
    assert raster.topology(x, f)["consistent_winding"]
    assert not raster.topology(x, flipped)["consistent_winding"]
    for faces in (flipped, f[:, ::-1], f[::-1]):
        np.testing.assert_array_equal(raster.thickness(x, faces, p, 41), standard)


@pytest.mark.parametrize("cavity", [False, True])
def test_separated_parts_and_cavity_do_not_fill_empty_space(cavity):
    outer = box((-5, -4, -6), (5, 4, 6))
    inner = box((-2, -2, -2), (2, 2, 2)) if cavity else box((-2, -2, 10), (2, 2, 14))
    x, f = join(outer, inner)
    p = camera(11, 23, 20)
    target = analytic_box(outer[0], p, 41) + (-1 if cavity else 1) * analytic_box(
        inner[0], p, 41
    )
    actual = raster.thickness(x, f, p, 41)
    np.testing.assert_allclose(actual, target, atol=2e-6)
    assert raster.topology(x, f)["components"] == 2


def test_off_canvas_and_empty_intersections():
    x, f = box()
    for backend in ("numpy", "auto"):
        a = raster.thickness(x, f, camera(27, 100, 10), 35, backend=backend)
        assert a.shape == (35, 35) and not np.any(a)


def test_topology_and_invalid_inputs():
    x, f = box()
    qc = raster.topology(x, f)
    json.dumps(qc, allow_nan=False)
    assert qc["watertight"] and qc["euler"] == 2
    assert qc["signed_volume_ml"] == pytest.approx(8 * 6 * 4 / 1000)
    assert qc["degenerate_faces"] == 0
    assert raster.topology(x, f[:-1])["boundary_edges"] == 3
    with pytest.raises(ValueError, match="closed"):
        raster.thickness(x, f[:-1], camera())
    with pytest.raises(ValueError, match="front"):
        raster.thickness(x + [0, 0, 65], f, camera())
    with pytest.raises(ValueError, match="pinhole"):
        raster.thickness(x, f, np.zeros((3, 4)))
    with pytest.raises(ValueError, match="indexed"):
        raster.thickness(x, f + 1, camera())
