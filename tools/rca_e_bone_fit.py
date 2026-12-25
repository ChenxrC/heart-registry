"""E XA background-only rigid fitting, evaluated with frozen cameras.

On the server this module follows xa_ct_project in a single read-only stdin job.
All distances are in mm unless specified. The CT grid is centred, with LPS axes.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.signal import fftconvolve
from scipy.spatial.transform import Rotation

if __package__:
    from ctdr_pipeline.heart_mesh_motion.xa_ct_project import (
        _ct_band, _ct_mask, _ct_render, _ct_score, _ct_basis, ct_view)


def eb_reference(cine):
    # Each temporal split has independent contrast normalization and motion rejection.
    out=[]
    for i,half in enumerate(np.array_split(cine,2)):
        f=half.reshape(len(half),128,4,128,4).mean((2,4)).astype("f")
        low,high=np.percentile(f[:,16:112,16:112],[2,98],axis=(1,2))
        f=((f-low[:,None,None])/np.maximum(.02,high-low)[:,None,None]).astype("f")
        bg=np.percentile(f,82,axis=0).astype("f")
        # Exclude mobile or contrast-varying regions. Do not query XA vessel labels.
        change=f-gaussian_filter(f,(0,5,5))
        movement=gaussian_filter(np.std(change,axis=0),1.6)
        mask=_ct_mask(i)
        mask=mask&(movement<=np.percentile(movement[mask],75))
        out.append((_ct_band(-bg),mask))
    return out


def eb_map(ref,mask,wide):
    def corr(x,y):
        return fftconvolve(x,y[::-1,::-1],mode="valid")
    centered=np.where(mask,ref-ref[mask].mean(),0.)
    m=mask.astype("f")
    var=corr(wide*wide,m)-corr(wide,m)**2/m.sum()
    return corr(wide,centered)/np.sqrt(np.maximum(var*(centered**2).sum(),.001))


def eb_view(cloud,w,cam,cine):
    basis=_ct_basis(cam)
    focal=np.asarray(cam["f"])/4.
    if not 800.<np.linalg.norm(cam["source"])<820.:
        raise ValueError("Unexpected E geometry")
    samples=tuple(np.ascontiguousarray(v) for v in (*((cloud@basis.astype("f").T).T),w))
    ref=eb_reference(cine)
    wide=_ct_band(_ct_render(samples,focal,np.zeros(3),size=336))
    maps=[eb_map(r,m,wide) for r,m in ref]
    return dict(basis=basis,focal=focal,samples=samples,ref=ref,maps=maps)


def eb_seeds(views,fold,limit=54):
    # Coarse search in a common physical coordinate frame. Never average pixel translations.
    grid=np.arange(-limit,limit+1,3.)
    candidates=np.stack(np.meshgrid(grid,grid,grid,indexing="ij"),axis=-1).reshape(-1,3)
    joint=np.zeros(len(candidates))
    for v in views:
        heat=v["maps"][fold]
        shifts=(candidates@v["basis"][:2].T)*v["focal"]/810.
        px=np.rint(shifts+(len(heat)-1)*.5).astype(int)
        ok=np.all((px>=0)&(px<len(heat)),axis=1)
        score=np.full(len(candidates),-2.)
        score[ok]=heat[px[ok,1],px[ok,0]]
        joint+=score
    starts=[np.zeros(3)]
    for j in np.argsort(-joint):
        p=candidates[j]
        if all(np.linalg.norm(p-q)>12. for q in starts):
            starts.append(p.copy())
            if len(starts)==6:
                break
    return starts


def eb_image(v,shift,cloud,w,rotation=None,offset=None):
    basis=v["basis"]
    moved=basis@shift
    if offset is not None:
        moved[:2]+=offset
    if rotation is None:
        samples=v["samples"]
    else:
        q=cloud@(basis@Rotation.from_rotvec(rotation).as_matrix()).astype("f").T
        samples=(*q.T,w)
    return _ct_band(_ct_render(samples,v["focal"],moved))


def eb_solve(views,cloud,w,fold):
    def target(x,r=None):
        return np.mean([_ct_score(v["ref"][fold][0],eb_image(v,x,cloud,w,r),
                                 v["ref"][fold][1]) for v in views])
    def descend(start,steps,rigid=False):
        state=np.r_[start,np.zeros(3)] if rigid else start.copy()
        def objective(p):
            if rigid:
                return target(p[:3],p[3:])-.02*(np.linalg.norm(p[3:])/np.deg2rad(6))**2
            return target(p)
        best=objective(state)
        for h in steps:
            for k in range(len(state)):
                base=state.copy()
                for sign in (-1,1):
                    cand=base.copy()
                    cand[k]+=sign*(h if k<3 else np.deg2rad(.9*h))
                    if np.max(abs(cand[:3]))>60 or (rigid and np.max(abs(cand[3:]))>np.deg2rad(6.01)):
                        continue
                    score=objective(cand)
                    if score>best:
                        best,state=score,cand
        return best,state
    seeds=eb_seeds(views,fold)
    # Only the training half and training tiles decide the winning pose.
    coarse=[descend(p,(6.,3.,1.5)) for p in seeds]
    win=max(coarse,key=lambda v:v[0])[1]
    _,fixed=descend(win,(2.,1.,.5,.25))
    _,rigid=descend(fixed,(3.,1.5,.75,.375,.1875),True)
    return fixed,rigid


def eb_metrics(v,cloud,w,first,second):
    basis=v["basis"]
    shift,other=first[:3],second[:3]
    rot=first[3:] if len(first)>3 else None
    alt=second[3:] if len(second)>3 else None
    initial=eb_image(v,np.zeros(3),cloud,w)
    image=eb_image(v,shift,cloud,w,rot)
    (early,train),(late,test)=v["ref"]
    before=_ct_score(late,initial,test)
    fit=_ct_score(early,image,train)
    held=_ct_score(late,image,test)
    diff=basis@(shift-other)
    lateral,depth=float(np.linalg.norm(diff[:2])),float(abs(diff[2]))
    angle=float(np.rad2deg((Rotation.from_rotvec(rot)*Rotation.from_rotvec(alt).inv()).magnitude())) if rot is not None else 0.
    bound=any(np.max(abs(p[:3]))>=59.5 or (len(p)>3 and np.max(abs(p[3:]))>=np.deg2rad(5.9)) for p in (first,second))
    # Sensitivity rather than selection. Neither this nor the second fit changes the pose.
    controls=[_ct_score(late,eb_image(v,shift,cloud,w,rot,np.array([x,y])),test)
              for d in (6.,12.) for x,y in ((d,0),(-d,0),(0,d),(0,-d))]
    passed=(not bound and lateral<=2. and depth<=10. and angle<=2. and
            fit>=.2 and held>=.2 and held-before>=.06 and held>max(controls))
    return dict(train_before=_ct_score(early,initial,train),train_after=fit,held_before=before,
                held_after=held,background_repeat=_ct_score(early,late,train|test),
                same_area_later_ncc=_ct_score(late,image,train),
                other_area_early_ncc=_ct_score(early,image,test),
                split_lateral_mm=lateral,split_axial_mm=depth,split_angle_deg=angle,
                boundary=bool(bound),control_best=max(controls),controls_beaten=sum(int(held>x) for x in controls),
                model_support_fraction=float((abs(image[test])>.10).mean()),passed=bool(passed))


def eb_local(v,cloud,w,start,fold):
    # Sensitivity analysis with the 12 mm lateral limit used by xa_ct_joint.
    # Permit only within-plane corrections, not a per-view depth refit.
    target,mask=v["ref"][fold]
    def score(d):
        im=eb_image(v,start,cloud,w,offset=d)
        return _ct_score(target,im,mask)-.08*float(d@d)/144.
    delta=np.zeros(2)
    best=score(delta)
    for step in (6.,3.,1.5,.75,.375):
        for axis in np.eye(2):
            old=delta
            for sign in (-1,1):
                proposed=old+sign*step*axis
                if np.linalg.norm(proposed)>12.:
                    continue
                value=score(proposed)
                if value>best:
                    best,delta=value,proposed
    return start+delta@v["basis"][:2],float(np.linalg.norm(delta))


def eb_layer(v,shift):
    # 512 detector centre (255.5,255.5), quarter-scale bins at 1.5+4*k,
    # crop [62,450), then 240 pixel centres. Never write camera data to images.
    import base64
    from scipy import ndimage
    image=_ct_render(v["samples"],v["focal"],v["basis"]@shift)
    smooth=gaussian_filter(image,1.35)
    strength=np.hypot(*np.gradient(smooth))
    scale=max(1.e-6,float(np.percentile(strength[16:112,16:112],98.5)))
    coords=(61.5+(np.arange(240)+.5)*388./240-1.5)/4.
    mask=ndimage.map_coordinates(strength/scale,np.array(np.meshgrid(coords,coords,indexing="ij")),order=1)
    return base64.b64encode(np.clip((mask-.15)*240,0,210).astype("uint8").tobytes()).decode("ascii")


def evaluate_bone(cloud,w,stats,views,mode="stats"):
    work=[]
    individual=[]
    baseline=[]
    for cam,cine in views:
        v=eb_view(cloud,w,cam,cine)
        work.append(v)
        diag,model=ct_view(cloud,w,np.zeros(3),cam,cine)
        individual.append((np.asarray(model["source"])-cam["source"]).tolist())
        baseline.append(diag)
    first=eb_solve(work,cloud,w,0)
    second=eb_solve(work,cloud,w,1)
    qc={"individual":baseline}
    poses={"individual":individual}
    for j,key in enumerate(("joint","rigid")):
        qc[key]=[eb_metrics(v,cloud,w,first[j],second[j]) for v in work]
        poses[key]=[first[j].tolist()]*2
    qc["lateral"],poses["lateral"]=[],[]
    for v in work:
        a,length=eb_local(v,cloud,w,first[0],0)
        b,length2=eb_local(v,cloud,w,second[0],1)
        row=eb_metrics(v,cloud,w,a,b)
        row["residual_mm"]=length
        row["passed"]=row["passed"] and max(length,length2)<11.5
        qc["lateral"].append(row)
        poses["lateral"].append(a.tolist())
    summary=dict(bone=stats,background=qc,passed={k:all(t["passed"] for t in a) and stats["status"]=="ok"
                                                for k,a in qc.items()})
    out={"summary":summary}
    if mode in ("memory","overlay"):
        out["private"]=poses
    if mode=="overlay":
        out["layers"]=[eb_layer(v,first[0]) for v in work]
    return out
