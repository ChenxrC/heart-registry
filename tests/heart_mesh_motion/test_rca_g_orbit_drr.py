"""CPU-only geometry checks using analytic rays, slabs and a pair of off-axis beads."""

import numpy as np
import pytest
import torch

from tools import rca_g_orbit_drr as drr


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def camera(angle, width, distance=180.0, fx=330.0, fy=370.0):
    """Orbit in XZ, looking towards the origin, increasing detector Y along +Y."""
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    right = np.array([c, 0, -s])
    down = np.array([0, 1.0, 0])
    outward = np.array([s, 0, c])
    mid = (width - 1) * 0.5
    p = np.column_stack(
        (
            np.stack([fx * right - mid * outward, fy * down - mid * outward, -outward]),
            [distance * mid, distance * mid, distance],
        )
    )
    y, x = np.indices((width, width))
    rays = (
        -outward + (x - mid)[..., None] * right / fx + (y - mid)[..., None] * down / fy
    )
    return p, distance * outward, rays / np.linalg.norm(rays, axis=-1, keepdims=True)


@pytest.mark.parametrize("angle", [0, 37, 80])
def test_rays_match_pinhole_and_detector_orientation(angle):
    p, source, expected = camera(angle, 12)
    origin, directions = drr.rays(p, 12)
    np.testing.assert_allclose(origin, source, atol=1e-11)
    np.testing.assert_allclose(directions, expected, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1.0, atol=1e-12)
    xyz = origin + 175 * directions
    h = xyz @ p[:, :3].T + p[:, 3]
    np.testing.assert_allclose(
        h[..., :2] / h[..., 2:],
        np.indices((12, 12))[::-1].transpose(1, 2, 0),
        atol=1e-10,
    )


def test_extended_canvas_crops_back_to_identical_rays_and_integrals():
    # LEFT and TOP can differ. Treat them as offsets in pixel centres, without rescaling.
    n = 9
    p, center, rays = camera(34, n)
    expanded = drr.detector(p)
    y, x = drr.TOP, drr.LEFT
    width = max(y, x) + n
    np.testing.assert_allclose(
        expanded[:2] - p[:2], np.array([x, y])[:, None] * p[2], atol=1e-10
    )
    np.testing.assert_allclose(expanded[2], p[2])
    eye, dirs = drr.rays(expanded, width)
    np.testing.assert_allclose(eye, center, atol=1e-10)
    np.testing.assert_allclose(dirs[y : y + n, x : x + n], rays, atol=1e-12)
    volume = torch.zeros((1, 1, 11, 11, 11), dtype=torch.float32, device="cpu")
    volume[0, 0, 3:8, 3:5, 5:8] = 1.0
    origin = np.full(3, 5.0)
    expected = drr.integrate(volume, origin, np.ones(3), p, width=n)
    full = drr.integrate(volume, origin, np.ones(3), expanded, width=width)
    assert expected.max() > 1.0
    np.testing.assert_allclose(full[:, y : y + n, x : x + n], expected, atol=1e-4)


@pytest.mark.parametrize(("angle", "axis"), [(0, 0), (33, 0), (71, 2), (90, 2)])
def test_oblique_integrals_are_lengths_in_mm_not_voxel_counts(angle, axis):
    # The profile is constant in the two transverse directions. A complete
    # trilinear slab integrates to its sum times the spacing divided by the
    # ray's direction cosine. Neither beam endpoints nor volume sides clip it.
    shape = (19, 23, 37)
    pitch = np.array([1.2, 0.7, 0.5])
    origin = (np.array(shape) - 1) * pitch * 0.5
    profiles = np.zeros((3, shape[axis]), dtype=np.float32)
    idx = shape[axis] // 2
    profiles[0, idx - 3 : idx + 4] = 1.0
    profiles[1, idx - 2 : idx + 3] = [0.1, 0.4, 0.8, 0.3, 0.2]
    profiles[2] = 0.25 * profiles[0] + 2 * profiles[1]
    block = [1, 3, 1, 1, 1]
    block[axis + 2] = -1
    vol = torch.from_numpy(profiles).reshape(block).expand(1, 3, *shape).contiguous()
    p, _, directions = camera(angle, 7)
    result = drr.integrate(vol, origin, pitch, p, width=7, step=0.05)
    expected = (
        profiles.sum(axis=1)[:, None, None]
        * pitch[axis]
        / np.abs(directions[..., 2 - axis])
    )
    assert result.shape == (3, 7, 7)
    np.testing.assert_allclose(result, expected, atol=0.004, rtol=0.0002)
    np.testing.assert_allclose(result[2], 0.25 * result[0] + 2 * result[1], atol=1e-5)


@pytest.mark.parametrize("angle", [0, 40, 80])
def test_off_axis_beads_project_to_correct_pixel_centroids(angle):
    # Different ZYX spacing and fractional origin keep axis swaps, half-voxel
    # errors and unintentional recentering visible even on a symmetric grid.
    pitch = np.array([0.6, 0.7, 0.5])
    origin = np.array([9.4, 7.8, 8.2])
    shape = (31, 27, 33)
    z, y, x = [
        np.arange(n) * step - offset
        for n, step, offset in zip(shape, pitch, origin, strict=True)
    ]
    xyz = np.stack(np.meshgrid(z, y, x, indexing="ij")[::-1], axis=-1)
    beads = np.array([[3.2, -2.2, 1.7], [-2.9, 1.4, -2.6]])
    volume = np.stack(
        [
            np.exp(-np.sum((xyz - point) ** 2, axis=-1) / (2 * 0.95**2))
            for point in beads
        ]
    )
    p, _, _ = camera(angle, 41)
    image = drr.integrate(
        torch.from_numpy(volume.astype("f")[None]),
        origin,
        pitch,
        p,
        width=41,
        step=0.13,
    )
    h = beads @ p[:, :3].T + p[:, 3]
    expected = h[:, :2] / h[:, 2:]
    grid = np.indices((41, 41))[::-1]
    centroid = np.einsum("cyx,dyx->cd", image, grid) / image.sum(axis=(1, 2))[:, None]
    np.testing.assert_allclose(centroid, expected, atol=0.03)
    if angle == 0:
        assert centroid[0, 0] > 20 > centroid[1, 0]
        assert centroid[0, 1] < 20 < centroid[1, 1]
    if angle == 80:
        assert centroid[0, 0] < 20 < centroid[1, 0]


def test_rays_missing_volume_receive_no_edge_replication():
    p, _, _ = camera(0, 17, distance=80.0, fx=30.0, fy=30.0)
    volume = torch.ones((1, 1, 9, 9, 9), dtype=torch.float32, device="cpu")
    image = drr.integrate(volume, np.full(3, 4.0), np.ones(3), p, width=17, step=0.1)
    assert image[0, 8, 8] == pytest.approx(9.0, abs=0.001)
    assert not image[:, [0, -1], :].any()
    assert not image[:, :, [0, -1]].any()


@pytest.mark.parametrize(("distance", "step"), [(3, 0.25), (100, 0), (100, -0.1)])
def test_rejects_source_inside_grid_or_nonpositive_step(distance, step):
    p, _, _ = camera(0, 5, distance=distance)
    with pytest.raises(ValueError, match="distance"):
        drr.integrate(
            torch.zeros((1, 1, 9, 9, 9), device="cpu"),
            np.full(3, 4.0),
            np.ones(3),
            p,
            width=5,
            step=step,
        )
