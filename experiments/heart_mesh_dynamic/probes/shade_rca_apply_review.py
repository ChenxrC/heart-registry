"""Run the local, frozen-geometry review. Never transmit manual coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_json_snapshot, reserve_output, sha256, write_json,
)
from ctdr_pipeline.heart_mesh_motion.xa_manual_review import parse_review, review_same_view
from ctdr_pipeline.heart_mesh_motion.xa_bone_review_fit import fit_bone_review
from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import vessel_paths
from ctdr_pipeline.heart_mesh_motion.xa_reviewed_curves import evaluate_curves
from .shade_rca_curves import segment,native
from .shade_rca_static_review import inputs


def _strict_document(raw):
    def obj(pairs):
        values=dict(pairs)
        if len(values)!=len(pairs):
            raise ValueError("Non-unique review fields")
        return values
    if not 0<len(raw)<=65536:
        raise ValueError("Unexpected review file size")
    return json.loads(raw.decode("utf-8-sig"),object_pairs_hook=obj)


def analyze(batch, reviews, baseline):
    cams=[v["camera"] for v in batch]
    lines=[native(vessel_paths(v["score"], v["points"])["line"]) for v in batch]
    bones,delta=fit_bone_review(cams,reviews["bone"],reference=2)
    scores=evaluate_curves(cams,lines,reviews["branches"],delta=delta,marks=reviews["bone"])
    expected=baseline["splits"][0]
    if expected["order"]!=[v["series"] for v in batch]:
        raise ValueError("Different camera order")
    for stage in ("before","after"):
        for key,old in expected["views"][2][stage].items():
            if not np.isclose(scores["nominal"][stage][key],old,rtol=0,atol=.001):
                raise ValueError("Frozen curve benchmark did not reproduce")
    paired=[dict(series=v["series"],**review_same_view(p)) for v,p in zip(batch,reviews["pair"])]
    return dict(order=expected["order"],decisions=reviews["decision_counts"],
                same_view=paired,static=bones,curves=scores)


def process(root, snapshots, model_dir):
    views,prior,frozen=inputs(root)
    reviews=parse_review(_strict_document(snapshots),views)
    files=read_json_snapshot(root/"rca_curves_01/checkpoint.json")[0]["inputs"]
    for p in (model_dir/"models.py",model_dir/"ckpt/xcad_4afe3.ckpt",model_dir/"ckpt/fscad_36249.ckpt"):
        frozen[p]=sha256(p)
        if frozen[p]!=files[p.name]:
            raise ValueError("Unrecognized segmentation model")
    segment(views,model_dir)
    groups={lab:analyze(batch,reviews[lab],prior["groups"][lab]) for lab,batch in views.items()}
    assert_unchanged(frozen)
    return dict(schema="rca-static-evaluation-v1",groups=groups,geometry_updated=False,
                cardiac_phase_updated=False,patient_3d_tre_mm=None),frozen


def run(root, review, dest, model_dir):
    if review.suffix.lower()!=".json" or review.stat().st_size>65536:
        raise ValueError("Expected a small exported review file")
    raw=review.read_bytes()
    result,frozen=process(root,raw,model_dir)
    if raw!=review.read_bytes():
        raise ValueError("Review changed during analysis")
    out=reserve_output([*frozen,review],dest)
    write_json(out/"summary.json",result)
    for label,g in result["groups"].items():
        print(label, g["static"]["status"],g["curves"]["status"],len(g["curves"]["nominal"]["branches"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","review","dest","model_dir"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
