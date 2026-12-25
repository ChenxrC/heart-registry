"""Synthetic validation of the replay scope and independent mask controls."""

from pathlib import Path
import numpy as np
import pytest


def test_mask_score_is_in_native_pixels_and_includes_exits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_g_local_checks as checks
    from rca_e_projection import native

    mask = np.zeros((240, 240), np.float32)
    mask[100:110, 50:200] = 1
    x = native([[80, 104], [80, 115], [80, 245]])
    for result in checks.mask_metrics(x, mask).values():
        assert result["sections_px"] == pytest.approx([0, 6 * 388 / 240, 30])
        assert result["inside"] == pytest.approx(0.3333)


def test_replay_prefilter_reads_only_headers(monkeypatch):
    from tools import rca_g_source as source

    calls = []

    def read(p, stop_before_pixels, specific_tags):
        assert stop_before_pixels
        assert specific_tags == ["Modality", "NominalPercentageOfCardiacPhase"]
        calls.append(p)
        return dict(Modality="CT", NominalPercentageOfCardiacPhase=57 if p == 1 else 45)

    monkeypatch.setattr(source.pydicom, "dcmread", read)
    monkeypatch.setattr(source, "paths", lambda n: iter(range(n)))
    assert not source.contains_mid(677, replay=True)
    assert not calls
    assert not source.contains_mid(678, replay=True)
    assert len(calls) == 32
    assert source.contains_mid(678)
    assert calls[-1] == 1


def test_missing_upstream_study_rejected(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import run_rca_g

    s = dict(
        bone_args=SimpleNamespace(tree_study=True),
        meta=dict(xa={}),
        stream=None,
        pose_run=True,
    )
    with pytest.raises(ValueError, match="joint study"):
        run_rca_g.step(s, "local_check")
