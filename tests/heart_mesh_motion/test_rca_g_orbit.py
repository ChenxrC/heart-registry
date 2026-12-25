"""Synthetic fixed-centre orbit and detector checks without patient inputs."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools import rca_g_orbit as orbit


def pair(span=25, tilt=4.0):
    k = np.array([[4080.0, 0, -255.5], [0, 4080.0, -255.5], [0, 0, -1]])
    matrices = []
    for i, a in enumerate([0, span]):
        q = Rotation.from_euler("y", a, degrees=True).as_matrix()
        center = q @ [0.0, 0.0, 780.0 + i * 5]
        # Deliberately offset both detector axes; also roll the second one.
        R = Rotation.from_euler("xz", [tilt, 9.0 * i], degrees=True).as_matrix() @ q.T
        matrices.append(k @ np.column_stack([R, -R @ center]))
    return orbit.r.Cameras(matrices)


def trunk():
    x = np.linspace(-23.0, 24.0, 97)
    return np.column_stack([x, 9.0 * np.sin(x / 9), x / 4.0])


def test_ray_angles_and_rotation_centre():
    cam = orbit.Orbit(pair())
    assert cam.span == pytest.approx(25)
    pts = np.array([trunk(), trunk() + [3, -2, 1]])
    margin = cam.frame({"M": pts}, orbit.ANGLES)
    assert min(margin) > 13
    center = []
    projected = []
    for angle in orbit.ANGLES + [cam.span]:
        P, k = cam.camera(angle)
        s = -np.linalg.solve(P[:, :3], P[:, 3])
        q = Rotation.from_euler("y", angle, degrees=True).as_matrix()
        np.testing.assert_allclose(s, q @ [0, 0, 780], atol=1e-9)
        center.append(P[:2, 3] / P[2, 3])
        assert np.linalg.det(np.linalg.solve(k, P[:, :3])) == pytest.approx(1)
        xy = orbit.r.p.graph.project(P, pts)
        assert xy.min() >= min(margin) - 1e-8
        assert xy.max() <= orbit.SIZE - 1 - min(margin) + 1e-8
        projected.append(xy)
    np.testing.assert_allclose(np.ptp(center, axis=0), 0, atol=1e-8)
    assert not np.allclose(projected[4], projected[8])


def test_angle_clamps_only_appearance_and_background_is_fixed():
    cam = orbit.Orbit(pair())
    x = trunk()
    cam.frame({"M": x[None]}, orbit.ANGLES)
    m = [orbit.condition(cam, a, 9.0, {"M": x}, 4.1) for a in [20, 40, 80]]
    assert m[0].shape == (8, 400, 400)
    np.testing.assert_allclose(m[0][3], 0.8)
    assert np.all(m[1][3] == 1) and np.all(m[2][3] == 1)
    np.testing.assert_allclose(m[0][6], orbit.BG)
    np.testing.assert_array_equal(m[1][3:7], m[2][3:7])
    assert not np.allclose(m[1][0], m[2][0])


def test_native_crop_equals_virtual_detector():
    p, k = pair(tilt=0.5).camera(0.0)
    scale = 240.0 / 388.0
    offset = -61.5 * scale - 0.5
    crop = np.array([[scale, 0, offset], [0, scale, offset], [0, 0, 1.0]])
    x = {"M": trunk()}
    original = orbit.r.channels(x, p, k)
    virtual = orbit.r.channels(x, crop @ p, crop @ k, pixel_matrix=True)
    for a, b in zip(original, virtual, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5)
    assert original[0].max() > 0.8


def test_segments_track_reference_indices_across_time():
    x = trunk()
    moving = np.stack([x, x * np.linspace(0.6, 1.3, len(x))[:, None]])
    cam = orbit.Orbit(pair())
    cam.frame({"M": moving}, orbit.ANGLES)
    P, _ = cam.camera(60)
    paths = orbit.segments(x, moving, P)
    assert list(map(len, paths[0])) == list(map(len, paths[1]))
    for line, xyz in zip(paths, moving, strict=True):
        assert line[0][-1] == line[1][0] and line[1][-1] == line[2][0]
        flat = np.array(line[0][:-1] + line[1][:-1] + line[2])
        np.testing.assert_allclose(
            flat * orbit.SIZE - 0.5, orbit.r.p.graph.project(P, xyz), atol=0.0021
        )


def test_invalid_orbits_and_clipping_fail_explicitly():
    with pytest.raises(ValueError, match="collinear"):
        orbit.Orbit(pair(0.0))
    cam = orbit.Orbit(pair())
    with pytest.raises(ValueError, match="area"):
        cam.frame({"M": trunk()[None]}, orbit.ANGLES, size=100)
    with pytest.raises(ValueError, match="Behind"):
        cam.frame({"M": trunk()[None] + [0, 0, 850]}, [0])
