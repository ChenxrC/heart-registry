"""Fit 3-D centerlines to the six existing approved XA thumbnails, locally."""
import argparse
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from tools.collect_rca_cine_signals import request
from tools.run_xa_vessel_segmentation import load_deepsa, deepsa_probabilities
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_bytes_snapshot, read_json_snapshot, reserve_output, sha256, write_json,
)
from ctdr_pipeline.heart_mesh_motion.xa_curve_fit import fit_curve

SCALE = 388/240


def preview(p):
    return (np.array(p) - 61.5)/SCALE - .5


def native(p):
    return (np.array(p) + .5)*SCALE + 61.5


def load_views(root):
    root = Path(root)
    plan, parent = request(root)
    folder = root/"rca_landmark_02"
    frozen = {root/"rca_dual_result_01/report.json":parent}
    checks, frozen[folder/"checkpoint.json"] = read_json_snapshot(folder/"checkpoint.json")
    raw, frozen[folder/"data.js"] = read_bytes_snapshot(folder/"data.js",expected_sha256=checks["data.js"])
    data = json.loads(raw.decode("utf8").strip().removeprefix("window.AUDIT=").removesuffix(";"))
    report, frozen[folder/"report.json"] = read_json_snapshot(folder/"report.json",expected_sha256=checks["report.json"])
    if report != data["result"]:
        raise ValueError("Different preview selection")
    src = root/"rca_second_branch_01/geometry.js"
    frozen[src] = sha256(src)
    if frozen[folder/"data.js"] != json.loads(src.read_text(encoding="utf8").strip().removeprefix(
            "window.RCA_GEOMETRY=").removesuffix(";"))["source_sha256"]:
        raise ValueError("Different camera inputs")
    views = {}
    for g in plan.values():
        group = g["label"]
        items = []
        for s in g["order"]:
            r = g["runs"][str(s)]
            key = r["key"]
            entry, = [k for k in report["groups"] if key in k["clicks"]]
            if entry["clicks"][key]["index"]+1 != r["frame"]:
                raise ValueError("Frame mismatch")
            frame = np.asarray(Image.open(io.BytesIO(base64.b64decode(data["images"][key]))))
            if frame.shape != (240,240) or frame.dtype != np.uint8:
                raise ValueError("Unexpected thumbnail")
            items.append(dict(series=s, frame=r["frame"], camera=r["camera"], image=frame,
                              points=preview(r["points"])))
        views[group] = items
    assert_unchanged(frozen)
    return views, frozen


def segment(views, model_dir):
    torch.set_num_threads(4)
    device = torch.device("cpu")
    entries = [v for batch in views.values() for v in batch]
    frames = np.array([v["image"] for v in entries])
    ensemble = []
    for name in ("xcad_4afe3.ckpt","fscad_36249.ckpt"):
        model = load_deepsa(model_dir,model_dir/"ckpt"/name,device)
        prepped = np.pad(frames,((0,0),(8,8),(8,8)),mode="reflect")
        up = np.array([cv2.resize(x,(384,384),interpolation=cv2.INTER_CUBIC) for x in frames])
        p = deepsa_probabilities(prepped,model,device,2)[:,8:-8,8:-8]
        large = deepsa_probabilities(up,model,device,2)
        q = np.array([cv2.resize(x,(240,240),interpolation=cv2.INTER_AREA) for x in large])
        ensemble.append(.5*(p+q))
    for v,a,b in zip(entries,*ensemble):
        v["score"] = (a+b)*.5


def overlay(item, curve, legs, index):
    """One transparent, indexed 240px plot per view. No raw XA or vector export."""
    layers = [item["mask"], item["side"]]
    def line(points, width=1, dash=False):
        target = np.zeros((240,240),np.uint8)
        pts = np.asarray(points,float)
        if dash:
            arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
            for start in np.arange(0.,arc[-1],6.):
                pair = np.stack([np.interp([start,start+2.5],arc,p) for p in pts.T],axis=1)
                cv2.line(target,*np.rint(pair).astype(np.int32),1,width)
        else:
            cv2.polylines(target,[np.int32(np.rint(pts))],False,1,width)
        return target>0

    layers += [line(item["line"],2), line(preview(curve["projected_before"][index]),1,True),
               line(preview(curve["projected_after"][index]))]
    chosen, predicted = [np.zeros((240,240),bool) for _ in range(2)]
    for leg in legs.values():
        if leg["status"]!="exploratory":
            continue
        chosen |= line(preview(leg["observed"][index]),2)
        predicted |= line(preview(leg["projected"][index]),1,True)
    markers = np.zeros((240,240),np.uint8)
    for label,point in enumerate(item["points"],1):
        x,y = np.rint(point).astype(int)
        cv2.circle(markers,(x,y),4,1,1)
        cv2.putText(markers,str(label),(int(np.clip(x+6,3,227)),int(max(y-4,12))),
                    cv2.FONT_HERSHEY_SIMPLEX,.39,1,1)
    layers.extend([chosen,predicted,markers>0])
    # Palette composed of combinations of active plot layers. Controls can
    # switch a layer off without erasing an overlapping line underneath.
    encoded = np.zeros((240,240),np.uint8)
    for i,m in enumerate(layers):
        encoded[m] |= 1<<i
    # Lossless palette-index raster. No coordinates or source pixels.
    raster = Image.fromarray(encoded)
    out = io.BytesIO()
    raster.save(out,format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def assess(batch, split=(0,1,2)):
    order = [batch[i] for i in split]
    model = fit_curve([x["camera"] for x in order],[native(x["line"]) for x in order],
                      count=35,pin_ends=True)
    model["stats"]["order"] = [v["series"] for v in order]
    return model


def analyze(batch):
    from ctdr_pipeline.heart_mesh_motion.xa_extension import estimate_extension
    from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import vessel_paths
    for item in batch:
        item.update(vessel_paths(item["score"], item["points"]))
    main = assess(batch)
    alternates = [assess(batch,k)["stats"] for k in [(0,2,1),(1,2,0)]]
    variations = []
    for threshold in (.24,.38):
        try:
            trial = [dict(v,**vessel_paths(v["score"],v["points"],threshold=threshold)) for v in batch]
            score = assess(trial)["stats"]
            variations.append(dict(threshold=threshold,holdout=score["views"][2],
                                   bound=score["bound_hit"],converged=score["converged"]))
        except ValueError:
            variations.append(dict(threshold=threshold,holdout=None))
    extensions = {k:estimate_extension(batch,main["after"],k,native) for k in ("P1","P2","side")}
    summary = dict(splits=[main["stats"],*alternates], sensitivity=variations,
                   extensions={k:{f:v for f,v in rec.items() if f in ("status","count","stats")}
                               for k,rec in extensions.items()}, views=[])
    plots = []
    for i,view in enumerate(batch):
        d = view["stats"]
        summary["views"].append(dict(series=view["series"],frame=view["frame"],
                                     area_pct=d["area_pct"],snap_px=SCALE*d["max_snap"],
                                     arc_px=SCALE*d["arc"],support_pct=d["supported_pct"],
                                     side_candidates=d["side_candidates"],
                                     terminal_candidates=d["terminal_candidates"]))
        plots.append(overlay(view,main,extensions,i))
    return summary,plots


def run(root,dest,model_dir):
    from tools.collect_rca_bridge import request as request_bridge, bridge_code,validate
    from .shade_rca_pose_report import _unchanged
    if root.resolve()!=dest.resolve().parent:
        raise ValueError("Viewer must be a sibling of the approved preview bundle")
    groups,frozen = load_views(root)
    for file in [model_dir/"ckpt/xcad_4afe3.ckpt",model_dir/"ckpt/fscad_36249.ckpt",model_dir/"models.py"]:
        frozen[file] = sha256(file)
    checks = []
    for name in ("rca_bridge_summary_01.json","rca_bridge_summary_02.json","rca_pose_summary_04.json"):
        p = root/name
        d,frozen[p] = read_json_snapshot(p)
        checks.append(d)
    old,bridge,original = checks
    selection,source = request_bridge(root)
    validate(bridge["groups"])
    if (source!=bridge["parent_sha256"] or source!=old["parent_sha256"] or
            bridge_code(selection,"")[1]!=bridge["code_sha256"]):
        raise ValueError("Different intermediate data source")
    for lab,row in old["groups"].items():
        current = {v["series"]:v for v in bridge["groups"][lab]["views"]}
        if any(not _unchanged(v,current[v["series"]]) for v in row["views"]):
            raise ValueError("Repeated measurements differ")
    template = Path(__file__).with_name("rca_curves.html")
    frozen[template] = sha256(template)
    segment(groups, model_dir)
    results,rasters = {},{}
    for lab,batch in groups.items():
        rec,rasters[lab] = analyze(batch)
        initial = original["groups"][lab]["original"]
        scores = rec["splits"][0]["views"][2]
        for k in ("before","after"):
            if any(abs(scores[k][f"p{i+1}_px"]-p["error_px"]) > 1.e-5 for i,p in enumerate(initial)):
                raise ValueError("Original validation markers moved")
        results[lab] = rec
    report = dict(schema="xa-curves-v1",groups=results,bridge=bridge["groups"],
                  cameras_changed=False,patient_pose_verified=False,approved_3d_branches=0)
    html = template.read_text(encoding="utf8")
    for placeholder,value in [("/*SUMMARY*/",report),("/*PLOTS*/",rasters)]:
        if html.count(placeholder)!=1:
            raise ValueError("Wrong preview template")
        html = html.replace(placeholder,json.dumps(value,separators=(",",":"),allow_nan=False))
    assert_unchanged(frozen)
    out = reserve_output(list(frozen),dest)
    (out/"index.html").write_text(html,encoding="utf8")
    write_json(out/"summary.json",report)
    write_json(out/"checkpoint.json",dict(inputs={p.name:v for p,v in frozen.items()},
               outputs={p.name:sha256(p) for p in out.iterdir()}))
    for lab,rec in results.items():
        print(lab, [s["views"][2]["after"]["mean_px"] for s in rec["splits"]])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("model_dir",type=Path)
    run(**vars(parser.parse_args()))
