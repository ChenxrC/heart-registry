import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import vessel_motion as vm
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.paired_vessel import arclength, focal, rays


def example():
    camera = CameraData(
        [-100, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
        [150, 0, 0],
        [128, 128],
        [0.6, 0.4],
        (256, 256),
        {},
    )
    t = np.linspace(0, 1, 101)
    uv = np.column_stack([45 + 154 * t, 121 + 12 * np.sin(t * 3)])
    points = camera.source_lps_mm + (80 + 35 * t[:, None]) * rays(camera, uv)
    return camera, points, uv


def trace(xy):
    return {"s": arclength(xy), "xy": xy, "smoothed": xy}


def test_motion_reproduces_reference_exactly():
    cam, p, uv = example()
    moved, projection = vm.lift_motion(p, cam, trace(uv), trace(uv))
    np.testing.assert_array_equal(moved, p)
    np.testing.assert_allclose(projection, uv)


def test_plane_translation_uses_local_depth_and_pixel_spacing():
    cam, p, uv = example()
    offset = np.array([13.0, -19.0])
    moved, projection = vm.lift_motion(p, cam, trace(uv), trace(uv + offset))
    np.testing.assert_allclose(projection, uv + offset, atol=1e-9)
    depth = project_lps(p, cam)[1]
    np.testing.assert_allclose(moved - p, depth[:, None] * np.r_[0.0, offset / focal(cam)], atol=1e-10)
    assert vm.fit_metrics(projection, trace(uv + offset))["mean_px"] < 1e-9
    assert vm.fit_metrics(uv, trace(uv + offset))["mean_px"] > 10


def test_nonrigid_motion_and_different_sample_counts():
    cam, p, uv = example()
    current = uv[::2].copy()
    current[:, 1] += 11 * np.sin(np.linspace(0, np.pi, len(current)))
    moved, proj = vm.lift_motion(p, cam, trace(uv), trace(current))
    assert np.ptp((moved - p) @ cam.v_lps) > 1
    assert vm.fit_metrics(proj, trace(current))["mean_px"] < 1.5
    np.testing.assert_allclose((moved - p) @ cam.n_lps, 0, atol=1e-10)


def test_reject_ambiguous_or_out_of_field_curves():
    cam, p, uv = example()
    with pytest.raises(ValueError, match="reverses"):
        vm.lift_motion(p, cam, trace(uv[::-1]), trace(uv))
    with pytest.raises(ValueError, match="incomplete"):
        vm.lift_motion(p[:40], cam, trace(uv), trace(uv))
    with pytest.raises(ValueError, match="fixed-depth"):
        vm.lift_motion(p, cam, trace(uv), trace(uv + 300))
    with pytest.raises(ValueError, match="ordered trace"):
        vm.lift_motion(p, cam, trace(uv), trace(np.repeat(uv, 2, axis=0)))


def test_temporal_spline_returns_native_frames_and_stops_at_turns():
    cam, p, uv = example()
    times = np.arange(14, 19)
    paths = np.array(
        [
            vm.lift_motion(p, cam, trace(uv), trace(uv + offset))[0]
            for offset in ([0, 0], [3, 5], [18, 5], [19, -3], [10, -6])
        ]
    )
    spline = vm.motion_spline(times, paths, cam)
    np.testing.assert_allclose(spline(times), paths, atol=1e-10)
    np.testing.assert_allclose(spline([14, 18], 1), 0, atol=1e-10)
    assert np.isnan(spline([13.9, 18.1])).all()
    assert np.linalg.norm(spline(15.5) - paths[1]) > 0
    for t in times[1:-1]:
        np.testing.assert_allclose(spline(t - 1e-8, 1), spline(t + 1e-8, 1), atol=1e-6)


def test_interpolation_is_bounded_in_oblique_detector_and_depth():
    from dataclasses import replace

    from scipy.spatial.transform import Rotation

    cam, p, uv = example()
    rotation = Rotation.from_rotvec([0.5, -1.1, 0.42])
    cam = replace(
        cam,
        **{
            key: rotation.apply(getattr(cam, key))
            for key in ("u_lps", "v_lps", "n_lps", "source_lps_mm", "detector_center_lps_mm")
        },
    )
    p = rotation.apply(p)
    depth = project_lps(p, cam)[1]
    offsets = np.array([[0, 0], [5, 22], [6, -15], [-13, -16], [5, 0]])
    anchors = uv[None, :, :] + offsets[:, None, :]
    paths = [cam.source_lps_mm + depth[:, None] * rays(cam, xy) for xy in anchors]
    spline = vm.motion_spline(np.arange(len(paths)), paths, cam)
    for i, (a, b) in enumerate(zip(anchors, anchors[1:])):
        for path in spline(i + np.arange(1, 16) / 16):
            projected, z = project_lps(path, cam)
            np.testing.assert_allclose(depth, z, atol=1e-10)
            assert (projected >= np.minimum(a, b) - 1e-9).all()
            assert (projected <= np.maximum(a, b) + 1e-9).all()


def test_interpolation_rejects_gaps_and_changed_depth():
    cam, p, _ = example()
    for indices in ([2, 4], [4, 3], [2, 2], [2.5, 3.5], [1]):
        with pytest.raises(ValueError, match="consecutive"):
            vm.motion_spline(indices, [p, p], cam)
    with pytest.raises(ValueError, match="fixed per-point depth"):
        vm.motion_spline([2, 3], [p, p + cam.n_lps], cam)
