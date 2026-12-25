"""Publish a local XA review page, reusing the approved six images in place."""
import argparse
import json
from pathlib import Path

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_json_snapshot, read_bytes_snapshot, reserve_output, sha256, write_json,
)
from tools.collect_rca_bone_preview import read_bundle
from .shade_rca_curves import load_views


def inputs(root):
    views,frozen=load_views(root)
    dual=root/"rca_dual_result_01"
    checks,frozen[dual/"checkpoint.json"]=read_json_snapshot(dual/"checkpoint.json")
    script,frozen[dual/"result.js"]=read_bytes_snapshot(dual/"result.js",expected_sha256=checks["result.js"])
    if (json.loads(script.decode("utf8").strip().removeprefix("window.DUAL=").removesuffix(";"))
            != read_json_snapshot(dual/"report.json",expected_sha256=checks["report.json"])[0]):
        raise ValueError("Mismatched branch review")
    bone=root/"rca_bone_preview_01.js"
    frozen[bone]=sha256(bone)
    dr=read_bundle(bone)
    ct=root/"rca_ct_pose_summary_05.json"
    ref,frozen[ct]=read_json_snapshot(ct)
    curves=root/"rca_curves_01"
    hashes,frozen[curves/"checkpoint.json"]=read_json_snapshot(curves/"checkpoint.json")
    path=curves/"summary.json"
    nominal,frozen[path]=read_json_snapshot(path,expected_sha256=hashes["outputs"]["summary.json"])
    for g,items in views.items():
        if set(dr["groups"][g])!={str(r["series"]) for r in items}:
            raise ValueError("Mismatched CT projections")
        accepted=[row["series"] for row in ref["groups"][g]["projection"]["views"] if row["passed"]]
        if accepted!=([2] if g=="A" else []):
            raise ValueError("Review quality labels")
        if [x["series"] for x in items]!=nominal["groups"][g]["splits"][0]["order"]:
            raise ValueError("Unexpected camera order")
    assert_unchanged(frozen)
    return views,nominal,frozen


def run(root,dest):
    if root.resolve()!=dest.resolve().parent:
        raise ValueError("The review must be a sibling of the checked source directories")
    _,_,frozen=inputs(root)
    ui=Path(__file__).resolve().parents[3]/"web/rca_static_review"
    files={}
    for name in ("index.html","style.css","review.js","app.js"):
        files[name],frozen[ui/name]=read_bytes_snapshot(ui/name)
    assert_unchanged(frozen)
    out=reserve_output(list(frozen),dest)
    for name,content in files.items():
        (out/name).write_bytes(content)
    assert_unchanged(frozen)
    write_json(out/"checkpoint.json",dict(
        files={p.name:sha256(p) for p in out.iterdir()},
        sources={p.relative_to(root).as_posix():v for p,v in frozen.items() if p.is_relative_to(root)}
    ))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    run(**vars(parser.parse_args()))
