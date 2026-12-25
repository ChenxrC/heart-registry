"""Fixed-camera drift model and geometry checks, no patient data."""

from types import SimpleNamespace

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import exposure as ex
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.ray_drr import pose
from experiments.heart_mesh_dynamic.probes.next_transfer import verify_grid


def pair():
    c = CameraData(
        [0, 0, -120],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 120],
        [255.5, 255.5],
        [0.5, 0.5],
        (512, 512),
        {},
    )
    return c, pose(c, np.zeros(3), [0, 0, 0, 0, 50, 0])


def samples():
    cams = pair()
    x = np.zeros((7, 101, 3))
    x[:, :, 0] = np.linspace(-12, 15, 101)
    x[:, :, 1] = np.linspace(-20, 15, 101)
    x[:, :, 2] = np.sin(np.linspace(0, 3, 101)) * 6
    delta = np.linspace(-4, 4, 7)[:, None] * ex.axis(cams)
    y = ex.observed(x, delta)
    xy = np.stack([[project_lps(curve, cam)[0] for curve in view] for cam, view in zip(cams, y)])
    return cams, x, delta, xy


def test_axis_sign_and_symmetric_projections():
    cams, x, delta, xy = samples()
    raw = ex.residual(cams, xy)
    np.testing.assert_allclose(raw, np.repeat(np.linspace(-4, 4, 7)[:, None], 101, axis=1), atol=1e-8)
    np.testing.assert_allclose(ex.observed(x, delta).mean(0), x, atol=1e-9)
    np.testing.assert_allclose(ex.infer(cams, xy)[0], delta, atol=0.08)
    metrics, projections, _ = ex.score(cams, x, delta, xy.transpose(1, 0, 2, 3))
    assert max(metrics["mean_px"]) < 1e-8
    np.testing.assert_allclose(projections, xy.transpose(1, 0, 2, 3), atol=1e-9)


def test_omitted_frame_and_unseen_stations():
    cams, x, delta, xy = samples()
    q = ex.infer(cams, xy, omit=4)[0]
    xy[:, 4, :, 1] += 13
    xy[0, :, :35, 0] += 15
    xy[1, :, 70:, 0] -= 16
    np.testing.assert_allclose(ex.infer(cams, xy, omit=4)[0], q)
    with pytest.raises(ValueError):
        ex.infer(cams, xy, window=(0.46, 0.12))
    with pytest.raises(ValueError):
        ex.axis([cams[0], cams[0]])


def test_dicom_grid_sign_and_orientation():
    import SimpleITK as sitk

    im = sitk.Image(4, 5, 3, sitk.sitkUInt8)
    seq = [
        SimpleNamespace(
            Rows=5,
            Columns=4,
            ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
            ImagePositionPatient=[0, 0, i],
            PixelSpacing=[1, 1],
        )
        for i in range(3)
    ]
    verify_grid(im, seq)
    im.SetDirection([1, 0, 0, 0, 1, 0, 0, 0, -1])
    with pytest.raises(ValueError, match="grid mismatch"):
        verify_grid(im, seq)
    with pytest.raises(ValueError, match="count"):
        verify_grid(im, seq[:-1])
