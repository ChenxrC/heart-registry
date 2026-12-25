"""Synthetic CT stack with 2 mm slices and a rotated anisotropic in-plane grid."""

import logging
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from experiments.heart_mesh_dynamic.probes import shade_rca_ct_grid as grid


def _phantom(monkeypatch, *, sign=1, change=None, missing_air=False):
    # No image files. Only four distinct raw CT slices back the whole stack.
    row, col = np.ogrid[:512, :512]
    x, y = .7 * (row - 256), .8 * (col - 256)
    body = (x / 143) ** 2 + (y / 130) ** 2 < 1
    lung = ((np.abs(x) - 61) / 45) ** 2 + (y / 74) ** 2 < 1
    hu = np.where(body, 0, -1000).astype(np.int16)
    hu[475:491, 95:411] = 1800  # disconnected table
    hu[256, 256] = 456
    hu[260, 265] = 1450
    hu[249, 244] = 144
    pixels = {}
    for air in (False, True):
        image = hu.copy()
        if air:
            image[lung] = -800
        for slope, offset in [(1, -1024), (2, -1000)]:
            pixels[air, slope] = ((image - offset) // slope).astype("<i2").tobytes()

    def read(k, *, specific_tags):
        assert "PatientName" not in specific_tags and "PatientID" not in specific_tags
        assert "PixelData" in specific_tags
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.Modality = "CT"
        ds.StudyInstanceUID = "2.25.10"
        ds.SeriesInstanceUID = "2.25.11"
        ds.SOPInstanceUID = f"2.25.12.{k}"
        ds.SeriesNumber = 4
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.Rows = ds.Columns = 512
        ds.BitsStored = ds.BitsAllocated = 16
        ds.PixelRepresentation = 1
        ds.HighBit = 15
        ds.SliceThickness = 2.
        ds.PixelSpacing = [.7, .8]
        ds.ImageOrientationPatient = [0., 1., 0., -float(sign), 0., 0.]
        ds.ImagePositionPatient = [151., -52., float(2 * k - 250)]
        slope, offset = [(1, -1024), (2, -1000)][k % 2]
        ds.RescaleSlope, ds.RescaleIntercept = slope, offset
        ds.PixelData = pixels[not missing_air and 92 <= k <= 218, slope]
        if change:
            change(ds, k)
        return ds

    monkeypatch.setattr(pydicom, "dcmread", read)


@pytest.mark.parametrize("n,sign", [(317, 1), (331, -1)])
def test_absolute_lps_and_native_hu_weights(monkeypatch, n, sign):
    _phantom(monkeypatch, sign=sign)
    paths = list(range(0, n, 2)) + list(range(1, n, 2))[::-1]
    xyz, weights, pivot = grid.ct_bone_cloud(paths)
    assert xyz.dtype == weights.dtype == pivot.dtype == np.float32
    assert xyz.shape == (len(weights), 3) and pivot.shape == (3,)
    x, y = 151 - sign * .7 * 256, -52 + .8 * 256
    np.testing.assert_allclose(pivot, [x + 15., y - 20., 18.], atol=3.)
    assert 400 < len(weights) < 450
    assert np.linalg.norm(xyz - pivot, axis=1).max() <= 220.
    # At each z position only the central bone and the adjacent saturated voxel survive.
    central = np.isclose(xyz[:, 0], x)
    np.testing.assert_allclose(xyz[central, 1], y)
    np.testing.assert_allclose(weights[central], (456 - 145) / 620)
    np.testing.assert_allclose(xyz[~central, 0], x - sign * .7 * 4)
    np.testing.assert_allclose(xyz[~central, 1], y + .8 * 9)
    np.testing.assert_allclose(weights[~central], 1.4)
    np.testing.assert_allclose(np.diff(xyz[central, 2]), 2 * sign)


def test_thickness_is_independent_of_reconstruction_step(monkeypatch):
    def overlapping(ds, k):
        ds.ImagePositionPatient = [151., -52., float(k - 125)]
    _phantom(monkeypatch, change=overlapping)
    xyz, weights, pivot = grid.ct_bone_cloud(range(317))
    assert len(weights) == 634
    np.testing.assert_allclose(np.diff(np.unique(xyz[:,2])), 1.)


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("ImageOrientationPatient", [0., 1., 0., 1., 0., 0.], "inconsistent_ct_grid"),
    ("PixelSpacing", [.7, .7], "inconsistent_ct_grid"),
    ("SliceThickness", 3., "invalid_ct_series"),
    ("SOPInstanceUID", "2.25.12.0", "invalid_ct_series"),
    ("SeriesInstanceUID", "2.25.99", "inconsistent_ct_grid"),
    ("RescaleSlope", 0., "invalid_hu_rescale"),
    ("RescaleIntercept", float("nan"), "invalid_hu_rescale"),
    ("RescaleType", "OTHER", "invalid_hu_rescale"),
    ("Rows", 511, "invalid_ct_series"),
    ("ImagePositionPatient", [151., -52., -250.], "nonuniform_ct_positions"),
    ("ImagePositionPatient", [152., -52., -248.], "nonuniform_ct_positions"),
])
def test_no_guessing_on_grid_or_hu_disagreement(monkeypatch, field, value, reason):
    def change(ds, k):
        if k == 1:
            setattr(ds, field, value)

    _phantom(monkeypatch, change=change)
    with pytest.raises(grid.CTGridError, match=reason):
        grid.ct_bone_cloud(range(317))


def test_missing_lung_air_has_no_scan_center_fallback(monkeypatch):
    _phantom(monkeypatch, missing_air=True)
    with pytest.raises(grid.CTGridError, match="lung_air_not_found"):
        grid.ct_bone_cloud(range(317))


def test_error_redaction_in_concatenated_server_code(monkeypatch, caplog, capsys):
    def fail(*args, **kwargs):
        logging.getLogger("pydicom").warning("synthetic private text")
        raise OSError("synthetic private path")

    namespace = {"__package__": None}
    exec(Path(grid.__file__).read_text(encoding="utf-8"), namespace)
    monkeypatch.setattr(pydicom, "dcmread", fail)
    with pytest.raises(ValueError, match="unexpected_ct_slice_count"):
        namespace["ct_bone_cloud"](range(316))
    with pytest.raises(ValueError, match="^ct_read_failed$"):
        namespace["ct_bone_cloud"](range(317))
    assert capsys.readouterr() == ("", "")
    assert "synthetic private text" not in caplog.text
