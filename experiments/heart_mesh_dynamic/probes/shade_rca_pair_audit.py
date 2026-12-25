"""Two-view diagnostic for the explicitly confirmed, partial A/B manual review.

The original documents remain unchanged. The three-view solver never sees
a guessed third click, a repeated point, or a partial observation.
"""
import argparse
from pathlib import Path
import numpy as np
from build_ct_dr_3d_viewer import detector_basis, OrientationCandidate
from tools.collect_rca_cine_signals import request
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_json_snapshot, reserve_output, sha256, write_json,
)
from ctdr_pipeline.heart_mesh_motion.xa_manual_review import parse_review
from ctdr_pipeline.heart_mesh_motion.xa_curve_fit import fit_curve
from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import vessel_paths
from ctdr_pipeline.heart_mesh_motion.xa_phase_compare import _project_pair
from ctdr_pipeline.heart_mesh_motion.xa_pair_audit import (
    cross_audit, plane_audit, root_audit, _one_component, signed_normal,
)
from .shade_rca_apply_review import _strict_document
from .shade_rca_curves import segment,native
from .shade_rca_static_review import inputs


def _partial(raw1,raw2,views):
    first,second = _strict_document(raw1),_strict_document(raw2)
    for original in (first,second):
        parse_review(original,views)
    if first["groups"]["A"]!=second["groups"]["A"]:
        raise ValueError("A was edited after the two additional confirmations")
    result={}
    for lab,n,pair_slots in (("A",4,(0,1)),("B",3,(1,))):
        batch=views[lab]
        if [r["series"] for r in batch]!=([1,3,2] if lab=="A" else [3,5,4]):
            raise ValueError("Unexpected order")
        g=second["groups"][lab]
        # Explicit chat confirmation applies only to both existing XA clicks.
        marks=g["bone"][:n]
        if (any(r["decision"]!="unclear" or r["points"][2] is not None
                or any(p is None for p in r["points"][:2]) for r in marks)
                or any(r["decision"]!="pending" or any(p is not None for p in r["points"])
                       for r in g["bone"][n:])):
            raise ValueError("Unexpected partial cross-angle review")
        pairs={}
        for i in pair_slots:
            rows=g["pair"][i]
            expected=["same","same","pending","same"]
            if [r["decision"] for r in rows]!=expected:
                raise ValueError("Different paired review decisions")
            # Both A third pairs were explicitly confirmed, including the
            # near-duplicate. Diagnostics report both raw and merged readings.
            selected=[r["points"] for r in rows if lab=="A" or r["decision"]=="same"]
            if (any(p is None for row in selected for p in row)
                    or (lab=="B" and any(p is not None for p in rows[2]["points"]))):
                raise ValueError("Different observation completeness")
            pairs[str(g["views"][i]["series"])]=61.5+388*np.array(selected)
        result[lab]=(61.5+388*np.array([r["points"][:2] for r in marks]),pairs)
    return result,parse_review(second,views)


def _fork_errors(cams,obs,delta):
    return [float(np.linalg.norm(_project_pair(cams,point-delta)[0])) for point in obs]


def _orientation_check(cams, runs, p, markers):
    # Sensitivity analysis only. No convention is chosen by the vascular score.
    rows=[]
    for mode in ("patient_x","rotated_u"):
        for ps,ss in ((1,-1),(-1,-1),(1,1),(-1,1)):
            alt=[]
            for c in cams:
                geom=runs[str(c["series"])]
                db=detector_basis(*geom["angles"],OrientationCandidate(ps,ss,mode,0))
                alt.append(dict(c,n=-db.n_lps,u=db.u_lps,v=db.v_lps,source=810*db.n_lps))
            shift=_one_component([alt[0],alt[2]],p)
            rows.append(dict(mode=mode,primary=ps,secondary=ss,
                             before_px=_fork_errors(alt,markers,0),
                             trial_px=_fork_errors(alt,markers,np.vstack([shift,np.zeros((2,2))]))))
    return rows


def _group(batch, partial, review, runs, previous):
    cams=[v["camera"] for v in batch]
    lines=[native(vessel_paths(v["score"],v["points"])["line"]) for v in batch]
    forks=np.array([native(v["points"]) for v in batch]).transpose(1,0,2)
    arms=review["branches"]
    measure={"forks":forks[:,[0,2]]}
    if len(arms):
        measure["branches"]=arms[:,[0,2],0]
    pair,pairs=partial
    ep,shift=cross_audit([cams[0],cams[2]],pair,measure)
    delta=np.vstack([shift,np.zeros((2,2))])
    base=fit_curve(cams,lines,pin_ends=True)
    # Negative control: put the entire measured component on the first camera,
    # holding both others fixed. No change to the stored camera or frame.
    trial=fit_curve(cams,[x-d for x,d in zip(lines,delta)],pin_ends=True)
    for stage,values in previous["curves"]["nominal"].items():
        if stage in ("before","after"):
            for metric,value in values.items():
                if not np.isclose(base["stats"]["views"][2][stage][metric],value,atol=.001):
                    raise ValueError("Frozen branch comparison did not reproduce")
    stats=dict(order=[v["series"] for v in batch],same_view={s:plane_audit(x) for s,x in pairs.items()},
               cross=ep,baseline=base["stats"]["views"][2]["after"],
               trial=trial["stats"]["views"][2]["after"],
               trial_bound=trial["stats"]["bound_hit"],converged=trial["stats"]["converged"],
               alternative_axes=_orientation_check(cams,runs,pair,forks),
               reviewed=previous["curves"]["nominal"]["branches"])
    # Retrospective sensitivity analysis, never a parameter-selection rule.
    # Fit each partial prior on the remaining bones for held-point errors.
    pair_cams=[cams[0],cams[2]]
    d,n=signed_normal(pair_cams,pair)
    loo=np.asarray([_one_component(pair_cams,np.delete(pair,i,0)) for i in range(len(pair))])
    stats["dose"]=[]
    for strength in (0.,.1,.25,.5,.75,1.):
        candidate=(base if strength==0. else trial if strength==1. else
                   fit_curve(cams,[x-strength*u for x,u in zip(lines,delta)],pin_ends=True))
        test=candidate["stats"]
        item=dict(strength=strength,held_bone_px=float(np.median(abs(d-strength*(n*loo).sum(1)))),
                  bound_hit=test["bound_hit"],converged=test["converged"],
                  **test["views"][2]["after"])
        if len(arms):
            moved=arms-strength*delta[:,None,:]
            branch=root_audit(cams,[x-strength*u for x,u in zip(lines,delta)],candidate["after"],moved)
            item["branch_root_px"]=[x["attached_px"] for x in branch["branches"]]
        stats["dose"].append(item)
    # The quarter-strength value is a retrospective lead. These checks probe
    # stability on the same study, not external validation or a new baseline.
    def replay(correction,order):
        q=fit_curve([cams[i] for i in order],[lines[i]-correction[i] for i in order],pin_ends=True)
        t=q["stats"]
        return dict(**t["views"][2]["after"],bound_hit=t["bound_hit"],converged=t["converged"])
    stats["quarter_rotations"]=[dict(series=cams[o[2]]["series"],
              original=replay(np.zeros_like(delta),o),trial=replay(.25*delta,o))
              for o in ((0,1,2),(0,2,1),(1,2,0))]
    stats["quarter_jackknife"]=[replay(.25*np.vstack([u,np.zeros((2,2))]),(0,1,2)) for u in loo]
    if len(arms):
        roots=root_audit(cams,lines,base["after"],arms)
        for i,item in enumerate(roots["branches"]):
            item["nearest_previous_fork_px"]=np.min(np.linalg.norm(
                arms[i,None,:,0]-forks,axis=2),axis=0).tolist()
            if abs(item["attached_px"]-stats["reviewed"][i]["root_error_px"])>.001:
                raise ValueError("Different root result")
        stats["attachment"]=roots
    return stats


def compute(root, original, latest, model_dir,baseline):
    views,_,frozen=inputs(root)
    partial,review=_partial(original,latest,views)
    plan,_=request(root)
    source,frozen[baseline]=read_json_snapshot(baseline)
    if source["schema"]!="rca-static-evaluation-v1" or source["geometry_updated"]:
        raise ValueError("Baseline required")
    files=read_json_snapshot(root/"rca_curves_01/checkpoint.json")[0]["inputs"]
    for p in (model_dir/"models.py",model_dir/"ckpt/xcad_4afe3.ckpt",model_dir/"ckpt/fscad_36249.ckpt"):
        frozen[p]=sha256(p)
        if frozen[p]!=files[p.name]:
            raise ValueError("Segmentation model changed")
    segment(views,model_dir)
    groups={g["label"]:_group(views[g["label"]],partial[g["label"]],review[g["label"]],
                    g["runs"],source["groups"][g["label"]]) for g in plan.values()}
    assert_unchanged(frozen)
    return dict(schema="xa-pair-audit-v1",groups=groups,geometry_updated=False,phase_updated=False,
                patient_tre_mm=None,confirmed_in_chat=dict(A_pair3=[1,2],A_cross=[1,2,3,4],
                                    B_cross=[1,2,3])),frozen


def run(root,original,latest,model_dir,baseline,dest,confirm_partial):
    if not confirm_partial:
        raise ValueError("This diagnostic needs the explicit pair-only review decisions")
    old,new=original.read_bytes(),latest.read_bytes()
    result,frozen=compute(root,old,new,model_dir,baseline)
    if (old,new)!=(original.read_bytes(),latest.read_bytes()):
        raise ValueError("Review changed during evaluation")
    out=reserve_output([*frozen,original,latest],dest)
    write_json(out/"summary.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","original","latest","model_dir","baseline","dest"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--confirm-partial",action="store_true",
                        help="Only for the exact A/B pair confirmations recorded in this experiment")
    run(**vars(parser.parse_args()))
