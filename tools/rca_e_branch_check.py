"""E research only. Keep geometry, registration fields and manual clicks in memory."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.distance import cdist
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
import rca_e_projection as proj
from rca_e_phase import warp_probe
from rca_tube_probe import unit


def arc(line):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]


def sample(line,length):
    return np.array([np.interp(length,arc(line),x) for x in line.T])


def make_cta(s,phase=74):
    # Local oblique slab only. Align y with antegrade trunk, x with initial side arm.
    i=s["ix"]
    main=s["line"][74]
    arm=s["arms"][0]
    y=unit(main[i+8]-main[i-8])
    d=sample(arm,8.)-arm[0]
    x=unit(d-y*(d@y))
    axes=np.stack([x,y])
    normal=np.cross(x,y)
    scale=6.
    center=np.array([88.,119.5])
    grid=(np.moveaxis(np.indices((240,240)),0,-1)[:,:,::-1]-center)/scale@axes+arm[0]
    def slab(k):
        return ndi.map_coordinates(s["vol"][phase],((grid+normal*k)/s["pitch"]).transpose(2,0,1),
                                   order=1,cval=-1024)
    mip=np.maximum.reduce([slab(k) for k in np.arange(-5.,5.01,.25)])
    img=Image.fromarray(np.clip((mip.astype(float)+80)*255/660,0,255).astype('uint8'))
    if phase!=74:
        img.save(s["out"]/f"branch_{phase}.png")
        return
    img.save(s["out"]/"branch_plain.png")
    overlay=img.convert("RGB").resize((720,720))
    draw=ImageDraw.Draw(overlay)
    for line,c in [(main,"#41f3cb"),(arm,"#ffbd5c")]:
        pts=(((line-arm[0])@axes.T)*scale+center+.5)*3-.5
        valid=abs((line-arm[0])@normal)<5
        for j in np.flatnonzero(valid[1:]&valid[:-1]):
            draw.line([tuple(pts[j]),tuple(pts[j+1])],fill=c,width=5)
    u,v=(center+.5)*3-.5
    for radius,color,width in [(20,"#111d2c",8),(18,"white",5)]:
        draw.ellipse((u-radius,v-radius,u+radius,v+radius),outline=color,width=width)
    overlay.resize((240,240),Image.Resampling.LANCZOS).save(s["out"]/"branch.png")


def reproduce(s):
    obs=[[proj.native(line) for line in pair] for pair in s["xa"][0]]
    cams=[s["cameras"]["E"][str(i)] for i in (4,5)]
    sl=s["selected"]
    origin=s["line"][74][sl].mean(0)
    xyz={p:(line[sl]-origin)[:,::-1] for p,line in s["line"].items()}
    if json.loads(json.dumps(s["phase"]))!=s["prior"]["phase"]:
        raise ValueError("Motion failed to reproduce")
    s.update(xyz=xyz,obs=obs,cams=cams,origin=origin,models={})
    for name,views,shift in [("s4_only",[0],False),("s5_only",[1],False),
                             ("shared",[0,1],False),("adjusted",[0,1],True)]:
        fn,info=proj.fit(xyz[74],obs,cams,views,shift)
        table={str(p):[proj.scores(line,t) for line,t in zip(fn(a),obs)] for p,a in xyz.items()}
        if dict(**info,phases=table)!=s["prior"]["projection"]["trials"][name]:
            raise ValueError("Original contours or initialization changed")
        s["models"][name]=fn
    print("All four fits, 24 phase projections and motion summaries reproduced",flush=True)


def branch(s):
    import rca_e_arms
    main=s["line"][74]
    arm=s["arms"][0]
    i=int(np.linalg.norm(main-arm[0],axis=1).argmin())
    roots=[rca_e_arms.propose(s["vol"][74],s["pitch"],main,t)[0][0] for t in (135,160,185)]
    separation=cdist(arm,main).min(1)
    first=np.flatnonzero(separation>=3.)[0]
    stats=dict(root_spread_mm=round(float(np.ptp(arc(main)[roots])),2),
               length_to_clear_3mm=round(float(arc(arm)[first]),2),
               fraction_on_trunk=round(float(arc(main)[i]/arc(main)[s["selected"].stop-1]),3),
               threshold_votes=3,phase_checks={})
    s.update(ix=i,branch_stats=stats)
    make_cta(s)
    chords={}
    for p in (74,67,81):
        if p==74:
            moved=arm
        else:
            raw,cycle=warp_probe(s["vol"][74],s["vol"][p],arm,s["pitch"])
            gap=s["line"][p][i]-raw[0]
            moved=raw+np.exp(-arc(arm)[:,None]/4.)*gap
            hu=ndi.map_coordinates(s["vol"][p],(moved/s["pitch"]).T,order=1)
            stats["phase_checks"][p]=dict(cycle_p95_before_join_mm=round(float(np.percentile(cycle,95)),3),
                      join_gap_mm=round(float(np.linalg.norm(gap)),3),
                      high_signal_fraction=round(float(np.mean(hu>=150)),3),
                      translated_fraction=s["prior"]["branches"]["repeated"][0]["high_signal_fraction"][str(p)])
        chords[p]=(np.stack([moved[0],sample(moved,5.)])-s["origin"])[:,::-1]
    s["chords"]=chords
    print("Branch checks",stats,flush=True)


def ranking(projected,arms,interior=True):
    q=unit(projected[1]-projected[0])
    rows=[]
    for a in arms:
        if interior and (a["terminal"] or a["votes"]<3):
            continue
        r=proj.native(a["root"])
        d=unit(sample(a["line"],12.)-a["root"])
        err=float(np.linalg.norm(r-projected[0]))
        angle=float(np.degrees(np.arccos(np.clip(d@q,-1.,1.))))
        cost=np.hypot(err/15.,angle/45.)
        rows.append((cost,err,angle,a))
    return sorted(rows,key=lambda item:item[0])


def process(s,command):
    if command in ("prepare","run"):
        if "models" not in s:
            reproduce(s)
        if "chords" not in s:
            branch(s)
    if command in ("analyze","run"):
        analyze(s)
        if not s["review_file"]:
            controls(s)
    if command in ("render","run"):
        render(s)


def stat_d(observed,predicted,trim=0.):
    pts=proj.dense(observed,.65)
    if trim>0:
        pts=pts[arc(pts)<=arc(pts)[-1]-trim]
    line=proj.dense(predicted,.65)
    vis=proj.visible(line)
    if not vis.any() or not len(pts):
        return [None,None]
    d=cdist(pts,line[vis]).min(1)
    return [round(float(d.mean()),3),round(float(np.percentile(d,95)),3)]


def fit_fold(s,trained,pa,pb,anchor=None):
    # S5 annotations are kept out of both folds, including initialization.
    obs=[s["obs"][0],[s["obs"][1][trained]]]
    a,b=s["xyz"][pa],s["xyz"][pb]
    kw={}
    if anchor is not None:
        kw["anchors"]={0:(s["chords"][pa],*anchor)}
    fn,info=proj.fit(a,obs,s["cams"],[0,1],True,partial=True,ordered_part=trained,
                     view_lines=[a,b],return_cost=True,**kw)
    info.update(phase_s4=pa,phase_s5=pb)
    return info,fn(b)[1],fn


def evaluate(s,trained,fit):
    info,line,fn=fit
    held=1-trained
    test=s["obs"][1][held]
    interval=np.array_split(line,2)[held]
    result=dict(**info)
    result["training_cost"]=round(info["training_cost"],4)
    result.update(trained=stat_d(s["obs"][1][trained],line),held=stat_d(test,line),
                  held_ordered=stat_d(test,interval),
                  visibility=round(float(proj.visible(proj.dense(line,.65)).mean()),3),
                  held_half_visibility=round(float(proj.visible(proj.dense(interval,.65)).mean()),3))
    # Diagnostic only. Exclude a fixed 35 preview pixels of distal arc, based on
    # the prior endpoint sensitivity. Do not use this number to train or rank fits.
    if held==1:
        result["held_minus_tip"]=stat_d(test,line,35.*388/240)
    if 1 in s.get("confirmed",{}):
        result["s5_manual_unused"]=point_error(fn(s["chords"][info["phase_s5"]])[1],*s["confirmed"][1])
    pts=proj.dense(test,.65)
    dense=proj.dense(line,.65)
    if proj.visible(dense).any():
        errors=cdist(pts,dense[proj.visible(dense)]).min(1)
        result["held_arc_means"]=[round(float(q.mean()),2) for q in np.array_split(errors,6)]
    return result


def controls(s):
    variants=arm_choices(s)
    if not variants:
        return
    root,d,w=variants["root_direction"]
    # Diagnostic only, after the main analysis. S4 geometry only.
    pred=s["models"]["s4_only"](s["chords"][74])[0]
    alternatives=[v for v in ranking(pred,s["forks"][0]) if v[2]>=90]
    tests={"reverse":(root,-d,w)}
    if alternatives:
        _,err,deg,t=min(alternatives,key=lambda x:x[1])
        tests["opposing"]=proj.native(t["root"]),unit(sample(t["line"],12.)-t["root"]),w
        s["result"]["opposing_candidate"]=dict(root_px=round(err,2),angle_deg=round(deg,2))
    for trained in (0,1):
        label=("distal","proximal")[trained]
        fold=s["result"]["folds"][label]
        for name,anchor in tests.items():
            row=evaluate(s,trained,fit_fold(s,trained,74,74,anchor))
            fold[name]=dict(fixed=row)
            print(label,name,row["held"],row["held_arc_means"],flush=True)


def arm_choices(s):
    # Select by S4-only contour prediction and the S4 graph. S5 isn't consulted.
    pred=s["models"]["s4_only"](s["chords"][74])[0]
    rows=ranking(pred,s["forks"][0])
    if not rows:
        return {}
    _,err,theta,t=rows[0]
    if err>15. or theta>45.:
        return {}
    r=proj.native(t["root"])
    d=unit(sample(t["line"],12.)-t["root"])
    return dict(root=(r,None,3.),root_direction=(r,d,3.))


def graph_summary(s):
    record={}
    for i in (0,1):
        arms=s["forks"][i]
        item=dict(total=len(arms),interior=sum(not a["terminal"] for a in arms),
                  stable_interior=sum(not a["terminal"] and a["votes"]==3 for a in arms))
        for key,model in (("single",("s4_only","s5_only")[i]),("joint","adjusted")):
            projected=s["models"][model](s["chords"][74])[i]
            rows=ranking(projected,arms)
            item[key]=dict(best_error_px=round(rows[0][1],2) if rows else None,
                           best_direction_deg=round(rows[0][2],2) if rows else None,
                           matches_inside_gate=sum(e<=15 and a<=45 for _,e,a,_ in rows),
                           root_in_preview=bool(proj.visible(projected)[0]))
        record["S"+str(4+i)]=item
    return record


def grid(s,trained,anchor):
    fits=[fit_fold(s,trained,a,b,anchor) for a in (67,74,81) for b in (67,74,81)]
    # Freeze selection before accessing the other S5 segment.
    chosen=min(range(9),key=lambda k:fits[k][0]["training_cost"])
    rows=[evaluate(s,trained,f) for f in fits]
    return dict(fixed=rows[4],selected=rows[chosen],trials=rows)


def analyze(s):
    print("views",graph_summary(s),flush=True)
    if s["review_file"]:
        s["confirmed"]=read_review(s["review_file"])
        variants={"manual_s4":(*s["confirmed"][0],3.)} if 0 in s["confirmed"] else {}
    else:
        variants=arm_choices(s)
    result=dict(schema="rca-e-fork-study-v1",calibration_applied=False,patient_tre_mm=None,
                graph=graph_summary(s),review_provided=bool(s["review_file"]),
                confirmed_views=len(s.get("confirmed",{})),branch=s["branch_stats"],
                prior_quality_stripe_reencoded=True,prior_all_projection_metrics_reproduced=True,
                protocol="S4 full + one S5 segment. S4 anchors only. Training loss selects phases. 512 px detector.",
                folds={})
    s["result"]=result
    for trained in (0,1):
        label=("distal","proximal")[trained]
        block={}
        result["folds"][label]=block
        for key,anchor in {"baseline":None,**variants}.items():
            if key=="root":
                v=evaluate(s,trained,fit_fold(s,trained,74,74,anchor))
                block[key]=dict(fixed=v)
            else:
                block[key]=grid(s,trained,anchor)
            row=block[key]["fixed"]
            if key=="baseline":
                old=s["prior"]["projection"]["s5_partitions"][1-trained]["ordered_adjusted"]
                if any(row[name]!=val for name,val in old.items()):
                    raise ValueError("Changed fold")
            best=block[key].get("selected",row)
            print(label,key,"fixed",row["held"],"selected",best["phase_s4"],best["phase_s5"],
                  best["held"],best["at_bound"],flush=True)
    if s["review_file"]:
        result["manual_review"]=manual_fit(s)
    print("Analysis done",flush=True)


def read_review(path):
    """Read local, manually exported clicks only. Never called from the SSH payload."""
    def invalid():
        raise ValueError("Unexpected review structure, frame, judgment or pixel")
    def unique(items):
        if len(dict(items))!=len(items):
            invalid()
        return dict(items)
    def pixel(q):
        if q is None:
            return None
        if type(q)!=list or len(q)!=2 or any(type(x) not in (int,float) or not 0<=x<=239 for x in q):
            invalid()
        return proj.native(q)
    if path.stat().st_size>4096:
        invalid()
    data=json.loads(path.read_bytes(),object_pairs_hook=unique)
    if (type(data)!=dict or set(data)!={"schema","group","views"} or data["group"]!="E" or
        data["schema"]!="rca-e-branch-review-v1" or type(data["views"])!=list or len(data["views"])!=2):
        invalid()
    used={}
    for i,v in enumerate(data["views"]):
        if (type(v)!=dict or set(v)!={"series","frame","root","direction","decision"} or
            type(v["series"])!=int or type(v["frame"])!=int or (v["series"],v["frame"])!=((4,17),(5,20))[i]
            or v["decision"] not in ("same","different","unclear")):
            invalid()
        r,d=pixel(v["root"]),pixel(v["direction"])
        if r is None and (d is not None or v["decision"]=="same"):
            invalid()
        if d is not None and np.linalg.norm(d-r)<.5*388/240:
            invalid()
        if v["decision"]=="same":
            used[i]=(r,None if d is None else unit(d-r))
    return used


def point_error(chord,r,d):
    return dict(root_px=round(float(np.linalg.norm(chord[0]-r)),2),
                angle_deg=None if d is None else round(float(np.degrees(np.arccos(
                    np.clip(unit(chord[1]-chord[0])@d,-1.,1.)))),2))


def manual_fit(s):
    confirmed=s["confirmed"]
    if not confirmed:
        return {"status":"no_confirmed_anchors"}
    chord=s["chords"][74]
    def compare(fn):
        return {"S"+str(4+i):point_error(fn(chord)[i],*v) for i,v in confirmed.items()}
    report={"frozen_joint":compare(s["models"]["adjusted"])}
    for key,views in [("s4_constraint",[0]),("s5_constraint",[1]),("both_constraints",[0,1])]:
        if not set(views)<=set(confirmed):
            continue
        anchors={i:(chord,*confirmed[i],3.) for i in views}
        fn,info=proj.fit(s["xyz"][74],s["obs"],s["cams"],[0,1],True,anchors=anchors)
        report[key]=dict(**info,point_errors=compare(fn),unused_points=["S"+str(4+i) for i in confirmed if i not in views],
                         contour_fit=[proj.scores(p,o) for p,o in zip(fn(s["xyz"][74]),s["obs"])])
    return report


def render(s):
    from rca_e_report import publish
    for p in (67,81):
        make_cta(s,p)
    publish(s["out"],s["result"])
    print("Published local review and aggregate summary",flush=True)
