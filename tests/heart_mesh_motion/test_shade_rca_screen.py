import json

import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    XRayAngiographicImageStorage,
    generate_uid,
)

from experiments.heart_mesh_dynamic.probes import shade_rca_screen as screen


def cine(folder, study, series, angle, description="", **kwargs):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = XRayAngiographicImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = study
    ds.SeriesNumber = series
    ds.PatientName = "Private^Patient"
    ds.SeriesDescription = description
    ds.Modality = "XA"
    ds.NumberOfFrames = 20
    ds.PositionerMotion = "STATIC"
    ds.PositionerPrimaryAngle = angle
    ds.PositionerSecondaryAngle = 0
    ds.DistanceSourceToPatient = 810
    ds.DistanceSourceToDetector = 1075
    ds.ImagerPixelSpacing = [0.26, 0.26]
    for k, v in kwargs.items():
        setattr(ds, k, v)
    pydicom.dcmwrite(folder / f"{series}.DCM", ds, enforce_file_format=True)
    return screen.key("xa:" + ds.SOPInstanceUID)


def test_geometry_alone_cannot_confirm_side_and_no_private_tags(tmp_path):
    folder = tmp_path / "9301856-private"
    folder.mkdir()
    study = generate_uid()
    keys = [
        cine(folder, study, i, angle, "RCA private text")
        for i, angle in enumerate((-30, 0, 40), 1)
    ]
    report = screen.screen(tmp_path)
    assert report["study_counts"] == {
        "geometry_only": 1,
        "rca_with_header_hints": 1,
        "reviewed_rca": 0,
    }
    assert not report["ct_xa_identity_verified"] and not report["phase_sync_verified"]
    for sensitive in ("9301856", "private", "Private", study):
        assert sensitive not in json.dumps(report)
    reviews = dict.fromkeys(keys, "RCA")
    verified = screen.screen(tmp_path, reviews)["cases"][0]["xa_studies"][0]
    assert verified["reviewed_rca"]["min_angle_deg"] == pytest.approx(30)
    reviews[keys[1]] = "LCA"
    assert (
        screen.screen(tmp_path, reviews)["study_counts"]["rca_with_header_hints"] == 0
    )


def test_one_study_only_no_moving_or_short_views(tmp_path):
    folder = tmp_path / "9123456"
    folder.mkdir()
    study = generate_uid()
    cine(folder, study, 1, 10, "LCA + RCA")
    cine(folder, study, 2, 12, "RCA", TriggerTime=500)
    cine(folder, study, 3, -20, "RCA", NumberOfFrames=7)
    cine(folder, study, 4, -30, "RCA", PositionerMotion="DYNAMIC")
    cine(folder, study, 5, 80, "RCA", PositionerPrimaryAngleIncrement=[0.0, 8.0])
    cine(folder, study, 6, 45, "RCA")
    cine(folder, generate_uid(), 7, 0, "RCA")
    (folder / "copy.dcm").write_bytes((folder / "6.DCM").read_bytes())
    (folder / "broken.dcm").write_bytes(b"bad input")
    report = screen.screen(tmp_path)
    assert not any(report["study_counts"].values())
    case = report["cases"][0]
    assert case["counts"] == {"duplicate_sop": 1, "read_errors": 1}
    larger = max(case["xa_studies"], key=lambda s: s["eligible_count"])
    assert larger["eligible_count"] == 3
    assert larger["runs"][0]["header_hint"] == "ambiguous"
    assert larger["runs"][1]["cardiac_tags"] == ["TriggerTime"]


@pytest.mark.parametrize("angles", [(0, 180, 60), (-179, 179, 0), (3, 14, 27)])
def test_parallel_and_nearly_duplicate_axes(angles):
    rows = [
        dict(angles_deg=[angle, 0], frames=23, run_key=str(i), series=i)
        for i, angle in enumerate(angles)
    ]
    assert screen.best_three(rows, 12.0) is None
