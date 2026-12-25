"""Synthetic DICOM only. Neither the selected series nor demographics leave the server."""
import logging
from pathlib import Path

import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage, ExplicitVRLittleEndian, XRayAngiographicImageStorage, generate_uid,
)

from experiments.heart_mesh_dynamic.probes import shade_rca_cine_server as cine
from experiments.heart_mesh_dynamic.probes import shade_rca_ct_link as link


def _write(folder, stem, modality, study, series_number, **kwargs):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = CTImageStorage if modality == "CT" else XRayAngiographicImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = study
    ds.Modality = modality
    ds.SeriesNumber = series_number
    ds.SpecificCharacterSet = "ISO_IR 192"
    ds.PatientName = "ＦＡＢＬＥ^云" if modality == "CT" else "Fable^云"
    ds.PatientBirthDate = "19880229"
    ds.PatientID = "unrelated-" + modality
    for key, value in kwargs.items():
        setattr(ds, key, value)
    pydicom.dcmwrite(folder / (stem + ".dcm"), ds, enforce_file_format=True)
    return cine._key("xa:" + ds.SOPInstanceUID)


@pytest.fixture()
def case(tmp_path):
    folder = tmp_path / "case"
    folder.mkdir()
    xa, ct, stack = generate_uid(), generate_uid(), generate_uid()
    runs = {str(i): {"key": _write(folder, f"xa{i}", "XA", xa, i)} for i in range(1, 4)}
    _write(folder, "control", "XA", xa, 9)
    # These other acquisitions deliberately disagree and must not be compared.
    _write(folder, "other", "XA", generate_uid(), 1, PatientName="Outside")
    _write(folder, "scout", "CT", ct, 1, PatientName="Outside")
    _write(tmp_path, "another_directory", "CT", ct, 4, PatientName="Outside")
    for i in range(3):
        _write(folder, f"ct{i}", "CT", ct, 4, SeriesInstanceUID=stack)
    group = {"study": cine._key("xa-study:" + xa), "runs": runs, "ct_slices": 3}
    return folder, group, cine._locate(folder, group)


def test_server_only_summary_and_headers(case, monkeypatch, capsys, caplog):
    folder, _, _ = case
    read = pydicom.dcmread

    def checked(p, **kwargs):
        assert kwargs["stop_before_pixels"] is True
        assert set(kwargs["specific_tags"]) == {
            "Modality", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID",
            "SeriesNumber", "PatientName", "PatientBirthDate",
        }
        assert p.parent == folder
        return read(p, **kwargs)

    monkeypatch.setattr(pydicom, "dcmread", checked)
    summary, files = link.link_ct(*case)
    assert summary == {"status": "name_birth_date_research_only", "eligible": True}
    assert files == sorted(folder.glob("ct*.dcm"))
    assert capsys.readouterr() == ("", "")
    assert not caplog.records


def test_script_can_be_concatenated_for_remote_execution(case):
    prefix = Path(cine.__file__).read_text(encoding="utf-8").split("def _load(")[0]
    namespace = {"__package__": None}
    exec(prefix + Path(link.__file__).read_text(encoding="utf-8"), namespace)
    assert namespace["link_ct"](*case) == link.link_ct(*case)


@pytest.mark.parametrize(("stem", "field", "value", "status"), [
    ("control", "PatientBirthDate", "19880301", "name_or_birth_date_conflict"),
    ("ct2", "PatientName", "Fable云", "name_or_birth_date_conflict"),
    ("xa1", "PatientName", "Different", "name_or_birth_date_conflict"),
    ("ct1", "PatientName", "", "invalid_name_or_birth_date"),
    ("ct1", "PatientName", "UnKnown", "invalid_name_or_birth_date"),
    ("xa2", "PatientName", "匿名", "invalid_name_or_birth_date"),
    ("xa2", "PatientBirthDate", "", "invalid_name_or_birth_date"),
    ("ct2", "SeriesInstanceUID", generate_uid(), "missing_or_mixed_ct"),
    ("ct2", "StudyInstanceUID", generate_uid(), "missing_or_mixed_ct"),
    ("xa3", "StudyInstanceUID", generate_uid(), "missing_selected_xa"),
    ("xa1", "SOPInstanceUID", generate_uid(), "missing_selected_xa"),
])
def test_any_single_conflict_blocks_the_entire_pair(case, stem, field, value, status):
    folder, _, _ = case
    path = folder / (stem + ".dcm")
    ds = pydicom.dcmread(path)
    setattr(ds, field, value)
    pydicom.dcmwrite(path, ds, enforce_file_format=True)
    assert link.link_ct(*case) == ({"status": status, "eligible": False}, [])


@pytest.mark.parametrize("dob", ["", "1988", "198802", "19890229", "19000101", "99991231"])
def test_birth_date_must_be_complete_and_valid(dob):
    assert link._link_fields({"PatientName": "Fable", "PatientBirthDate": dob}) is None


@pytest.mark.parametrize("name", ["xxxx", "Doe^Jane", "&#\ufffd", "Fa\tble", ["Fable", "Cloud"]])
def test_placeholder_or_multiple_names_are_not_accepted(name):
    assert link._link_fields({"PatientName": name, "PatientBirthDate": "19880229"}) is None


def test_duplicate_missing_and_unreadable_slices(case):
    folder, _, _ = case
    p = folder / "ct2.dcm"
    (folder / "duplicate.dcm").write_bytes(p.read_bytes())
    assert link.link_ct(*case) == ({"status": "ambiguous_instances", "eligible": False}, [])
    (folder / "duplicate.dcm").unlink()
    p.write_bytes(b"invalid")
    assert link.link_ct(*case) == ({"status": "unreadable_header", "eligible": False}, [])
    p.unlink()
    assert link.link_ct(*case) == ({"status": "ct_count_mismatch", "eligible": False}, [])


def test_exceptions_are_redacted_and_logging_restored(case, monkeypatch, caplog, capsys):
    logger = logging.getLogger("pydicom")
    initial = logger.disabled

    def fail(*args, **kwargs):
        logger.warning("synthetic sensitive data")
        raise OSError("synthetic sensitive data")

    monkeypatch.setattr(pydicom, "dcmread", fail)
    assert link.link_ct(*case) == ({"status": "unreadable_header", "eligible": False}, [])
    assert logger.disabled == initial
    assert "synthetic sensitive data" not in caplog.text
    assert capsys.readouterr() == ("", "")
