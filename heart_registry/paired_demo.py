"""Small deterministic example of paired contour registration and vessel recovery."""

from __future__ import annotations

import json

import numpy as np

from ctdr_pipeline.heart_mesh_motion import (
    fused_motion,
    joint_cine,
    multiview_static,
    paired_vessel,
)
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps


def run_demo() -> dict:
    """Use ideal orthogonal cameras and synthetic traces with known correspondences."""
    x_axis, y_axis, z_axis = np.eye(3)
    cameras = [
        CameraData(-100 * normal, u, v, normal, 100 * normal, [40, 40], [1, 1], (81, 81), {})
        for u, v, normal in [(x_axis, y_axis, z_axis), (y_axis, z_axis, x_axis)]
    ]
    # A small translation near the isocentre produces a 2x detector displacement.
    mask = np.zeros((81, 81), dtype=bool)
    mask[18:63, 21:60] = True
    edge = multiview_static.edge_xy(mask)
    truth = np.array([3.0, -2.0, 4.0])
    views = [
        multiview_static.make_view(camera, mask, edge + shift, np.zeros(3))
        for camera, shift in zip(cameras, ([6, -4], [-4, 8]), strict=True)
    ]
    delta = np.asarray(multiview_static.estimate(views)["delta_lps_mm"])

    # Independently test 3D reconstruction on a moving curve with exact projections.
    x = np.linspace(-8, 8, 101)
    base = np.column_stack((x, 0.65 * x, 2 * np.sin(0.3 * x))) + truth
    frames = base + np.arange(5)[:, None, None] * np.array([0.2, -0.3, 1.5])
    xy = np.array([[project_lps(points, c)[0] for points in frames] for c in cameras])
    reference, gap = paired_vessel.midpoint(*cameras, *xy[:, 0])
    recovered = joint_cine.solve_window(cameras, xy, reference, [{} for _ in frames], prior=0)
    spline, _ = fused_motion.smooth_spline(recovered)
    restored = spline(np.arange(len(frames)))
    return {
        "synthetic": True,
        "expected_translation_lps_mm": truth.tolist(),
        "fitted_translation_lps_mm": delta.tolist(),
        "max_ray_gap_mm": float(gap.max()),
        "max_centerline_error_mm": float(np.linalg.norm(restored - frames, axis=-1).max()),
        "native_frames": len(frames),
        "interpolated_samples_including_endpoints": len(spline(np.linspace(0, len(frames) - 1, 33))),
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, allow_nan=False))
