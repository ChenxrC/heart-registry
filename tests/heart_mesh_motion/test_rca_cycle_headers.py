"""Synthetic-only tests for the standalone header source."""

import io
import itertools
import json
from pathlib import Path

import pydicom
import pytest
from pydicom.dataset import Dataset

from tools import rca_cycle_headers as h

UIDS = itertools.count(1)


def ds(**kw):
    d = Dataset()
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def patient(modality="CT", series=1):
    return ds(
        Modality=modality,
        StudyInstanceUID="1.1" if modality == "CT" else "2.2",
        SeriesInstanceUID=f"3.{series}",
        FrameOfReferenceUID="1.4",
        SOPInstanceUID=f"4.5.6.{next(UIDS)}",
        PatientName="Synth^Alpha",
        PatientBirthDate="19730312",
    )


def stack(phases, series=1, levels=73, step=1.0):
    for phase in phases:
        for k in range(levels):
            d = patient(series=series)
            d.Rows = d.Columns = 512
            d.PixelSpacing = [0.8, 0.8]
            d.SliceThickness = 1.2
            d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            d.ImagePositionPatient = [-111.45, 56, step * k]
            if phase is not None:
                d.NominalPercentageOfCardiacPhase = phase
            yield d


def run(ct, xa=None):
    rows = itertools.chain([patient("XA")] if xa is None else xa, ct)
    result = h._cycle_scan_headers(rows, h._cycle_key)
    raw = json.dumps(result, allow_nan=False)
    assert all(
        key not in raw for key in ["Synth", "19730312", "4.5.6", "-111.45", "Patient"]
    )
    return result


def test_e_coverage_and_wraparound():
    result = run(stack([67, 74, 81]))
    a = result["best"]
    assert result["linked_series"] == 1 and a["phase_pct"] == [67, 74, 81]
    assert a["span_pct"] == 14 and a["max_gap_pct"] == 86 and not a["wide"]
    assert a["thin"] and a["z_mm"] == 72
    assert run(stack([95, 0, 5]))["best"]["span_pct"] == 10


def test_wide_vs_full():
    first = run(stack([0, 10, 20, 30, 40, 50, 60, 70]))["best"]
    assert not first["full"] and first["wide"]
    a = run(stack(range(0, 100, 10)))["best"]
    assert a["full"] and a["wide"] and a["max_gap_pct"] == 10
    assert not run(stack(range(0, 100, 10), levels=65))["best"]["full"]


def test_separate_series_require_uid_and_common_kernel():
    seq = list(
        itertools.chain.from_iterable(
            stack([p], series=i, levels=5) for i, p in enumerate((30, 55, 80))
        )
    )
    a = run(seq)["best"]
    assert a["scope"] == "same_grid" and a["n"] == 3
    for row in seq:
        row.ConvolutionKernel = str(row.SeriesInstanceUID)
    assert run(seq)["best"] is None
    for row in seq:
        del row.ConvolutionKernel
        del row.FrameOfReferenceUID
    assert run(seq)["best"] is None


def test_rr_normalized_delays_and_unscaled_delay():
    seq = list(stack([0, 25, 50, 75], levels=7))
    for d in seq:
        d.TriggerTime = d.NominalPercentageOfCardiacPhase * 8
        del d.NominalPercentageOfCardiacPhase
    a = run(seq)
    assert not a["best"] and a["unscaled_delay"] == a["repeated_untimed"] == 1
    for d in seq:
        d.NominalInterval = 800
    a = run(seq)["best"]
    assert a["source"] == "delay_rr" and a["phase_pct"] == [0, 25, 50, 75]


def test_incomplete_and_oversampled_positions():
    seq = list(stack([40, 50], levels=7))
    assert run(seq[:-1])["incomplete"] == 1
    assert not run(seq[:-1])["best"]
    seq[0].ImagePositionPatient = seq[1].ImagePositionPatient
    assert not run(seq)["best"]
    assert run(stack([None, None], levels=7))["repeated_untimed"] == 1
    assert run(stack([0, 100], levels=7))["best"] is None


def test_multiframe_and_ecg_hint():
    d = patient()
    d.Rows = d.Columns = 512
    d.SharedFunctionalGroupsSequence = [
        ds(
            PixelMeasuresSequence=[ds(PixelSpacing=[1, 1], SliceThickness=1)],
            PlaneOrientationSequence=[ds(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])],
        )
    ]
    d.PerFrameFunctionalGroupsSequence = [
        ds(
            PlanePositionSequence=[ds(ImagePositionPatient=[0, 0, k])],
            CardiacSynchronizationSequence=[ds(NominalPercentageOfCardiacPhase=ph)],
        )
        for ph in (0, 45, 65)
        for k in range(4)
    ]
    d.NumberOfFrames = 12
    xa = patient("XA")
    xa.RWaveTimeVector = [0, 800]
    a = run([d], [xa, patient("ECG")])
    assert a["multiframe_ct"] == 1 and a["best"]["n"] == 3
    assert a["ecg_object"] and a["xa_ecg"] == ["r_wave"]
    d.NumberOfFrames = 13
    assert run([d])["incomplete"] == 1


@pytest.mark.parametrize(
    "attr,value",
    [
        ("PatientName", "Anonymous"),
        ("PatientName", "Other"),
        ("PatientBirthDate", "19000101"),
        ("PatientBirthDate", "19730313"),
    ],
)
def test_link_must_match(attr, value):
    seq = list(stack([55, 65], levels=3))
    setattr(seq[0], attr, value)
    result = run(seq)
    assert result["linked_series"] == 0 and result["best"] is None


def test_synthetic_header_loader_no_pixel_reads(monkeypatch):
    items = [patient("XA"), *stack([67, 74], levels=3)]
    files = {str(i) + ".dcm": d for i, d in enumerate(items)}
    files["secondary.001"] = patient("XA")
    seen = []

    def read(path, **opts):
        assert opts["stop_before_pixels"] and "PixelData" not in opts["specific_tags"]
        seen.append(path.name)
        return files[path.name]

    def folders(path, followlinks, onerror):
        assert not followlinks
        yield path, ["linkdir"], [*files, "linkfile.dcm", "DICOMDIR", "note.txt"]

    monkeypatch.setattr(h.os, "walk", folders)
    monkeypatch.setattr(Path, "is_dir", lambda x: True)
    monkeypatch.setattr(Path, "is_file", lambda x: True)
    monkeypatch.setattr(Path, "is_symlink", lambda x: x.name.startswith("link"))

    def fake_open(p, mode):
        assert mode == "rb" and p.name in ("secondary.001", "note.txt")
        return io.BytesIO(
            b" " * 128 + (b"DICM" if p.name == "secondary.001" else b"TEXT")
        )

    monkeypatch.setattr(Path, "open", fake_open)
    monkeypatch.setattr(pydicom, "dcmread", read)
    result = h.scan("synthetic")
    assert (
        result["read"] == len(files)
        and result["errors"] == 0
        and result["other_dicom"] == 1
        and result["best"]["n"] == 2
    )
    with pytest.raises(ValueError):
        h.scan("linkdir")


def test_separate_unpaired_and_broken_series():
    stream = itertools.chain.from_iterable(
        stack([k], series=i) for i, k in enumerate(range(0, 100, 10))
    )
    result = run(stream, [])
    assert not result["best"] and not result["candidates"]
    assert (
        result["unlinked_multiphase"]
        and result["unlinked_wide"]
        and result["unlinked_full"]
    )
    assert result["timed_series"] == 10 and not result["linked_timed"]
    incomplete = list(stack([20, 30, 40], levels=4))[:-1]
    incomplete.extend(stack([20, 50], series=4, levels=3))
    del incomplete[-2].ImageOrientationPatient
    result = run(incomplete)
    assert result["incomplete_timed"] == result["linked_incomplete_timed"] == 2
    assert not result["best"] and not result["unlinked_multiphase"]
