"""Exercise the actual E payload on synthetic XA only, without SSH."""
import hashlib
import json
import logging
from types import SimpleNamespace
import warnings

import numpy as np
import pydicom
import pytest

from tools.rca_e_dtw import build_code


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:16]


@pytest.fixture
def payload(tmp_path):
    src = tmp_path / "rca_server_screen_02"
    src.mkdir()
    host = tmp_path / "mock_host"
    folder = host / "400-case"
    folder.mkdir(parents=True)
    token = key("registry-research-v1:400")
    inventory = {"available": [f"{i:016x}" for i in range(39)] + [token]}
    runs = []
    for s, n in [(4, 27), (5, 32)]:
        (folder / f"{s}.dcm").touch()
        runs.append(dict(series=s, frames=n, flags=[], run_key=key(f"xa:run{s}"),
                         angles_deg=[s, 0]))
    study = dict(study_key=key("xa-study:study"), runs=runs)
    case = dict(case_key=token, xa_studies=[study], private="not part of the plan")
    (src / "inventory.json").write_text(json.dumps(inventory))
    (src / "headers_01.json").write_text(json.dumps(dict(cases=[case])))
    with pytest.raises(ValueError):
        build_code(tmp_path, host, [39])
    code = build_code(tmp_path, host, [40])
    assert case["private"] not in code
    return code


def motion(offset, n):
    y = np.array([0, -3, -15, -4, 10, 18, 13, 6, 0, -4, -14, -1, 6,
                  14, 10, 4, 1, -1, -12, -3, 13, 18, 15, 3, 0.])
    pad = (offset, n - len(y) - offset)
    power = np.pad(np.ones(len(y)), pad)
    y = np.pad(y, pad)
    return dict(power=power, dy=np.diff(y), similarity=np.exp(-((y[None] - y[:, None]) / 12)**2),
                stabilized=True, drift=[{"ok": True}] * n)


@pytest.mark.parametrize("offset,expected", [(3, (20, 17)), (4, (21, 16))])
def test_unforced_one_based_mapping(payload, offset, expected):
    ns = {}
    exec(payload.split("\ntry:\n")[0], ns)
    report = ns["_summary"]([motion(0, 27), motion(offset, 32)], [66.7, 66.7],
                            ns["visible_motion"], ns["partial_dtw"])
    assert report["frame_base"] == 1
    assert [row["skip"] for row in report["sensitivity"]] == [.25, .45]
    for row in [report["baseline"], *report["sensitivity"]]:
        assert row["count"] == 23
        assert row["anchors_paired"] == (offset == 3)
        assert (row["s4_17_to_s5"], row["s5_20_to_s4"]) == expected
    json.dumps(report, allow_nan=False)


def test_self_contained_code_rejects_flat_motion_and_limits_output(payload, monkeypatch, capsys):
    def read(path, **kwargs):
        s = int(path.stem)
        n = {4: 27, 5: 32}[s]
        return SimpleNamespace(
            StudyInstanceUID="study", SOPInstanceUID=f"run{s}", SeriesNumber=s, Modality="XA",
            Rows=512, Columns=512, NumberOfFrames=n, PhotometricInterpretation="MONOCHROME2",
            SamplesPerPixel=1, PositionerMotion="STATIC", PositionerPrimaryAngle=s,
            PositionerSecondaryAngle=0, FrameTime=66.7, DistanceSourceToDetector=900,
            DistanceSourceToPatient=700, ImagerPixelSpacing=[.25, .25],
            pixel_array=np.broadcast_to(np.arange(512, dtype=np.uint16), (n, 512, 512)))

    monkeypatch.setattr(pydicom, "dcmread", read)
    monkeypatch.setattr(logging, "disable", lambda *_: None)
    with warnings.catch_warnings():
        exec(payload, {})
    raw = capsys.readouterr().out
    report = json.loads(raw)
    assert set(report) == {"schema", "frame_base", "views", "baseline", "sensitivity"}
    assert len(raw) < 1500 and "mock_host" not in raw and "run4" not in raw
    for v in report["views"].values():
        assert set(v) == {"frames", "frame_ms", "anchor", "eligible", "anchor_eligible",
                          "background_valid", "stabilized", "recurrence_frames"}
        assert v["frame_ms"] == 66.7 and not v["anchor_eligible"]
    for row in [report["baseline"], *report["sensitivity"]]:
        assert row == dict(skip=row["skip"], count=0, anchors_paired=False,
                           s4_17_to_s5=None, s5_20_to_s4=None)
