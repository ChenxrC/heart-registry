"""Fail closed on missing provenance and untrusted supplemental decisions."""

import json

import pytest

from experiments.heart_mesh_dynamic.probes import _rca_inputs as local


def test_no_study_is_embedded_in_example():
    with pytest.raises(ValueError, match="case_id"):
        local.read_profile(local.ROOT / "configs/rca.example.json")


def test_profile_does_not_select_an_output_outside_the_run_root(tmp_path, monkeypatch):
    path = tmp_path / "local.json"
    path.write_text(
        json.dumps(
            dict(
                schema="heart_registry_rca_v1",
                case_id="000",
                paths={"xa": "relative"},
                stages={"rca_wire": "../other"},
            )
        )
    )
    profile, digest = local.read_profile(path)
    assert len(digest) == 64
    monkeypatch.setattr(local, "PROFILE", profile)
    with pytest.raises(ValueError, match="absolute"):
        local.path("xa")
    with pytest.raises(ValueError, match="stage"):
        local.stage("rca_wire")
    with pytest.raises(ValueError, match="sha256"):
        local.pin("review")
    with pytest.raises(ValueError, match="hints"):
        local.hint("edge")


def test_replies_cannot_transfer_to_another_export(monkeypatch):
    profile = {"sha256": {"review": "a" * 64}}
    monkeypatch.setattr(local, "PROFILE", profile)
    assert not local.decisions("same")
    reply = dict(review_sha256="b" * 64, same=[["A", 22, 18]])
    profile["review_decisions"] = reply
    with pytest.raises(ValueError, match="different review"):
        local.decisions("same")
    reply["review_sha256"] = "a" * 64
    assert local.decisions("same") == {("A", 22, 18)}
    assert not local.decisions("upstream")
    reply["same"].append(["A", 22, 17])
    with pytest.raises(ValueError, match="Invalid"):
        local.decisions("same")


def test_synthetic_s7_sources_need_no_local_viewer(monkeypatch):
    from experiments.heart_mesh_dynamic.probes import s7_provisional_motion

    monkeypatch.setattr(local, "PROFILE", {})
    assert s7_provisional_motion.source_snapshots(synthetic_only=True)
