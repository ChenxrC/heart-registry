"""Source authority and explicit human choice, not lowest-loss automatic selection."""

import importlib
import json
from copy import deepcopy

import pytest

from ctdr_pipeline.heart_mesh_motion.inputs import sha256


def api():
    return importlib.import_module("experiments.heart_mesh_dynamic.probes.selected_heart_edge_review")


def report():
    return dict(
        case_id="1000001",
        anatomical_identity_verified=False,
        absolute_geometry_accepted=False,
        clinical_validation=False,
        heart_deformation_executed=False,
        primary_hypothesis="primary",
        hypotheses=[
            dict(id="primary", fit=dict(final_fit_loss_native_px=0.1)),
            dict(
                id="plus1",
                fit=dict(final_fit_loss_native_px=99.0, holdout_consumed=False),
                records=[
                    dict(region_id="R1", structure_id="T8", role="holdout"),
                    dict(region_id="R2", structure_id="T9", role="fit"),
                    dict(region_id="R3", structure_id="T10", role="holdout"),
                ],
            ),
        ],
    )


def test_user_choice_is_selected_even_when_it_does_not_have_lowest_loss():
    source = report()
    before = deepcopy(source)
    chosen = api().select_user_hypothesis(source, case_id="1000001")
    assert chosen["id"] == "plus1"
    assert source == before
    assert source["primary_hypothesis"] == "primary"


def test_wrong_or_promoted_anatomy_cannot_be_silently_frozen():
    value = report()
    value["hypotheses"][1]["records"][1]["structure_id"] = "T8"
    with pytest.raises(ValueError):
        api().select_user_hypothesis(value, case_id="1000001")
    value = report()
    value["clinical_validation"] = True
    with pytest.raises(ValueError):
        api().select_user_hypothesis(value, case_id="1000001")


def fixture(tmp_path):
    source = tmp_path / "trial"
    source.mkdir()
    for name, body in [("input.json", "{}"), ("code.py", "# source"), ("result.json", "{}")]:
        (source / name).write_text(body, encoding="utf-8")
    cp = {
        group: {str(source / name): sha256(source / name)}
        for group, name in [
            ("input_sha256", "input.json"),
            ("code_sha256", "code.py"),
            ("output_sha256", "result.json"),
        ]
    }
    (source / "checkpoint.json").write_text(json.dumps(cp), encoding="utf-8")
    return source, sha256(source / "checkpoint.json")


def test_parent_trial_consumes_the_explicit_preapproved_checkpoint(tmp_path):
    source, expected = fixture(tmp_path)
    cp, snapshots = api().verify_trial_files(source, expected_checkpoint_sha256=expected)
    assert len(cp["output_sha256"]) == 1
    assert snapshots[source / "checkpoint.json"] == expected


def test_self_consistent_rehashed_parent_checkpoint_is_not_the_approved_trial(tmp_path):
    source, expected = fixture(tmp_path)
    (source / "result.json").write_text('{"changed":true}', encoding="utf-8")
    cp = json.loads((source / "checkpoint.json").read_text(encoding="utf-8"))
    cp["output_sha256"][str(source / "result.json")] = sha256(source / "result.json")
    (source / "checkpoint.json").write_text(json.dumps(cp), encoding="utf-8")
    with pytest.raises(ValueError):
        api().verify_trial_files(source, expected_checkpoint_sha256=expected)


def test_material_wrapper_rejects_wrong_digest_and_executable_trailer():
    import base64
    import hashlib

    raw = b'{"test":true}'
    digest = hashlib.sha256(raw).hexdigest()
    data = (
        "window.HEART_EDGE_B64="
        + json.dumps(base64.b64encode(raw).decode())
        + ";\nwindow.EXPECTED_SHA256="
        + json.dumps(digest)
        + ";\n"
    ).encode()
    assert api().decode_material(data, digest) == {"test": True}
    with pytest.raises(ValueError):
        api().decode_material(data + b"alert(1);", digest)
    with pytest.raises(ValueError):
        api().decode_material(data, "f" * 64)


def test_import_validates_original_lexical_paths_before_resolution(tmp_path, monkeypatch):
    from pathlib import Path

    pack = tmp_path / "pack_alias"
    review = tmp_path / "review_alias.json"
    output = tmp_path / "output"

    def forbid_resolution(_path, *args, **kwargs):
        raise AssertionError("Resolved an unchecked lexical input")

    def check_original_inputs(inputs, target):
        assert inputs == [pack, review]
        assert target == output
        raise ValueError("Rejected linked lexical input before resolution")

    monkeypatch.setattr(Path, "resolve", forbid_resolution)
    monkeypatch.setattr(api(), "validate_output", check_original_inputs)
    with pytest.raises(ValueError, match="linked lexical input"):
        api().import_review(pack, review, output)
