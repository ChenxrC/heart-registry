"""Server-bound cohort screening uses synthetic header fixtures only."""
import json

from pydicom.dataset import Dataset
from pydicom.uid import generate_uid

from tools.collect_rca_cohort import ct_summary, payload
from tools.collect_rca_cta_phase_check import phase_stat
from test_shade_rca_ct_link import _write


def test_different_axes_multiphase_and_brief_stacks():
    r = ct_summary([(1, .6, z, {"axial"}) for z in range(25) for _ in range(3)])
    assert r["thin"] and r["levels"] == 25 and r["span"] == 24 and r["uncertain"]
    scout = ct_summary([(1, .5, z, {"localizer"}) for z in range(70)])
    assert not scout["broad"]
    assert not ct_summary([(1, .5, z, {"axial"}) for z in range(4)])["broad"]
    assert ct_summary([(300, None, None, set())])["multi"]


def test_remote_result_contains_only_aggregate_counts(tmp_path, capsys):
    base = tmp_path / "88888-internal"
    base.mkdir()
    xa, ct, stack = generate_uid(), generate_uid(), generate_uid()
    for i, angle in enumerate((-45, 0, 45)):
        _write(base, "xa"+str(i), "XA", xa, i+1, NumberOfFrames=10,
               PositionerMotion="STATIC", PositionerPrimaryAngle=angle, PositionerSecondaryAngle=0,
               DistanceSourceToPatient=800, DistanceSourceToDetector=1000, ImagerPixelSpacing=[.3, .3])
    for i in range(90):
        _write(base, "ct"+str(i), "CT", ct, 5, SeriesInstanceUID=stack, SliceThickness=1,
               ImageOrientationPatient=[1, 0, 0, 0, 1, 0], ImagePositionPatient=[0, 0, i],
               ProtocolName="CCTA private", ContrastBolusAgent="I")
    exec(payload(str(tmp_path), [], True), {"__package__": None})
    output = capsys.readouterr().out
    assert not any(k in output for k in ("internal", "88888", "private", xa, ct, stack,
                                          "Fable", "19880229", "unrelated"))
    assert "all" in json.loads(output), output
    report = json.loads(output)["all"]
    summary = report["folders_and_files"]
    assert summary["thin_span_link3"] == summary["thin_hint_link3"] == summary["unique_linked3"] == 1
    assert not summary["xa_rca_hint"]
    assert report["thickness"] == {"1.0": 1}
    _write(base, "conflict", "XA", xa, 4, PatientBirthDate="19890501")
    exec(payload(str(tmp_path), []), {"__package__": None})
    new = json.loads(capsys.readouterr().out)["all"]["folders_and_files"]
    assert new["unique_linked3"] == 0 and new["xa_3"] == 1


def test_repeated_coverage_does_not_prove_phase():
    rows = []
    for tag in (200, 300, 400):
        for z in (0, 1, 2):
            h = Dataset()
            h.Rows = h.Columns = 512
            h.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            h.ImagePositionPatient = [0, 0, z]
            h.PixelSpacing = [.4, .4]
            h.TriggerTime = tag
            rows.append(h)
    result = phase_stat(rows)
    assert result["timing"] == {"TriggerTime": [200, 300, 400]}
    assert result["repeats"] == [3] and result["uniform"]
    rows[0].TriggerTime = 300
    partial = phase_stat(rows)
    assert partial["repeats"] == [3] and not partial["timing"]
    assert partial["tag_counts"]["TriggerTime"] == [3, False]
