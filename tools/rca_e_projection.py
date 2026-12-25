"""Two-view shape-only comparison. Relative pose trials are not CT calibration."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from PIL import Image, ImageDraw


def native(p):
    # Integer preview coordinates are pixel centres. Both image grids start at -0.5.
    return 61.5+(np.asarray(p,float)+.5)*(388/240)


def canvas(p):
    return (np.asarray(p,float)-61.5)*720/388-.5


def project(points,cam):
    a,b=np.radians(cam["angles"])
    sa,ca,sb,cb=np.sin(a),np.cos(a),np.sin(b),np.cos(b)
    n=np.array([sa,-ca*cb,ca*sb])
    uv=np.array([[ca,sa*cb,-sa*sb],[0.,-sb,-cb]])
    f=cam["sid"]/np.asarray(cam["pitch"])[::-1]
    projected=(points@uv.T)*f[None,:]/(cam["sod"]+points@n)[:,None]+255.5
    # Fixed offset from independent XA training, also applied to crop weighting.
    if "fixed_detector_xy" in cam:
        delta=np.asarray(cam["fixed_detector_xy"],float)
        if delta.shape!=(2,) or not np.isfinite(delta).all():
            raise ValueError("Invalid fixed detector offset")
        return projected+delta
    return projected


def dense(path,step=1.3):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    h=np.linspace(0,d[-1],int(d[-1]/step)+2)
    return np.column_stack([np.interp(h,d,col) for col in path.T])


def soft_nearest(a,b):
    # Soft assignments over the actual segments only, never connect crop exits.
    d2=cdist(a,b,"sqeuclidean")
    w=np.exp(-(d2-d2.min(1,keepdims=True))/14.)
    return a-(w@b)/w.sum(axis=1,keepdims=True)


def visible(line):
    return np.all((line>=62)&(line<450),axis=1)


def scores(projected,observed):
    obs=np.vstack([dense(line,.65) for line in observed])
    p=dense(projected,.65)
    keep=visible(p)
    if not keep.any():
        raise ValueError("All samples outside reviewed field")
    d=cdist(p[keep],obs)
    a=d.min(1)
    b=d.min(0)
    return dict(mean_px=round(float((a.mean()+b.mean())/2),3),
                p95_px=round(float(np.percentile(np.r_[a,b],95)),3),
                xa_to_ct_px=round(float(b.mean()),3),ct_to_xa_px=round(float(a.mean()),3),
                in_preview_fraction=round(float(keep.mean()),3))


def fit(lines,observations,cameras,train,allow_offset=False,partial=False,ordered_part=None,
        *, view_lines=None, anchors=None, return_cost=False):
    """Bounded shared rigid transform. Penalize weakly identifiable motion."""
    targets=[np.vstack([dense(a,3.) for a in segments]) for segments in observations]
    contours=[lines]*len(cameras) if view_lines is None else view_lines
    # A direction identifies a tangent, not a homologous point at a known depth.
    # anchors[i] = (3-D short chord, 2-D root, optional unit tangent, weight).
    if anchors and set(anchors).difference(train):
        raise ValueError("Untrained view supplied an anchor")
    def cost(z):
        rot=Rotation.from_rotvec(z[3:6])
        residual=[]
        for i in train:
            pts=rot.apply(contours[i])+z[:3]
            p=project(pts,cameras[i])
            if i==1 and allow_offset:
                p=p+z[6:8]
            if anchors and i in anchors:
                chord,root,tangent,weight=anchors[i]
                q=project(rot.apply(chord)+z[:3],cameras[i])
                if i==1 and allow_offset:
                    q=q+z[6:8]
                residual.append((q[0]-root)*weight)
                if tangent is not None:
                    d=q[1]-q[0]
                    residual.append((d/max(np.linalg.norm(d),1.e-6)-tangent)*10.*weight)
            o=targets[i]
            if partial and i==1:
                # Only the specified observed segment is available in this fold.
                # Its axial location and extent on the 3-D curve are not known.
                subset=p
                if ordered_part is not None:
                    subset=np.array_split(p,2)[ordered_part]
                residual.append((soft_nearest(o,subset)*np.sqrt(2*len(p)/len(o))).ravel())
                continue
            forward=soft_nearest(p,o)
            # Suppress only projection samples beyond the cropped detector.
            margin=np.minimum(p-62,449-p).min(1)
            weight=.05+.95/(1+np.exp(-np.clip((margin-3)/3,-25,25)))
            residual.extend([(forward*weight[:,None]).ravel(),
                             (soft_nearest(o,p)*np.sqrt(len(p)/len(o))).ravel()])
        residual.extend([z[:3]*.75,z[3:6]*95,z[6:8]*2.2])
        return np.concatenate(residual)
    bounds=np.array([85,85,90,.48,.48,.48]+([75,75] if allow_offset else []),float)
    guess=np.zeros_like(bounds)
    # Only the training contours determine initialization.
    design=[]; delta=[]
    for i in train:
        p=project(contours[i],cameras[i])
        design.append(np.stack([(project(contours[i]+vec,cameras[i])-p).mean(0)
                                for vec in np.eye(3)],axis=1))
        delta.append(targets[i].mean(0)-p.mean(0))
    guess[:3]=np.linalg.lstsq(np.vstack(design+[.65*np.eye(3)]),
                              np.r_[np.concatenate(delta),np.zeros(3)],rcond=None)[0]
    guess=guess.clip(-.9*bounds,.9*bounds)
    seeds=[guess]
    if ordered_part is not None:
        # Only contours visible to the fit. No held-arc queries for initialization.
        seeds.append(np.zeros_like(guess))
        if allow_offset:
            for x in (-50.,0.,50.):
                for y in (-50.,50.):
                    z=guess.copy()
                    z[6:]=[x,y]
                    seeds.append(z)
    result=min((least_squares(cost,start,bounds=(-bounds,bounds),loss="soft_l1",f_scale=9.,
                        xtol=2e-6,ftol=2e-6,max_nfev=100) for start in seeds),key=lambda trial:trial.cost)
    z=result.x.copy()
    def apply(line):
        transformed=Rotation.from_rotvec(z[3:6]).apply(line)+z[:3]
        return [project(transformed,c)+(z[6:8] if i==1 and allow_offset else 0)
                for i,c in enumerate(cameras)]
    info=dict(converged=bool(result.success),at_bound=bool((abs(z)>.985*bounds).any()),
              shift_norm_px=round(float(np.linalg.norm(z[6:])),2))
    if return_cost:
        info["training_cost"]=float(result.cost)
    return apply,info


def painted(s,obs,paths,i,arms=()):
    # Each output is a labelled preview comparison, never an array of coordinates.
    name=["E_S4_F17","E_S5_F20"][i]
    with Image.open(s["artifacts"]/"rca_cta_views_01"/(name+".png")) as source:
        img=source.convert("RGB").resize((720,720))
    draw=ImageDraw.Draw(img)
    for line in obs:
        draw.line([tuple(v) for v in canvas(line)], fill="#41f3cb",width=6)
    for k,line in enumerate(paths):
        px=canvas(line)
        for j,(a,b) in enumerate(zip(px,px[1:])):
            if k==0 and (j//3)%2:
                continue
            draw.line([tuple(a),tuple(b)],fill=("#ffbd5c","#eb70ff")[k],width=5)
    for line in arms:
        draw.line([tuple(v) for v in canvas(line)], fill="#8ac6ff",width=4)
    img.resize((240,240),Image.Resampling.LANCZOS).save(s["out"]/("projection_S%d.png"%(i+4)))


def compare(s):
    import rca_e_xa_paths
    if "xa" not in s:
        s["xa"]=rca_e_xa_paths.assess(s["artifacts"])
    paths,stability=s["xa"]
    obs=[[native(x) for x in lines] for lines in paths]
    cams=[s["cameras"]["E"][str(i)] for i in (4,5)]
    # Reject long unsupported terminal tails, but audit all interior samples as
    # a geometric hypothesis. Support is based solely on the 74% CT phase.
    ok=s["accepted"][74]
    keep=np.flatnonzero(np.convolve(ok.astype(int),np.ones(9),mode="same")>=6)
    if len(keep)<30:
        raise ValueError("Reference track insufficient")
    selected=slice(keep[0],keep[-1]+1)
    origin=s["line"][74][selected].mean(0)
    xyz={k:(line[selected]-origin)[:,::-1] for k,line in s["line"].items()}
    record=dict(pixel_center_mapping=True,xa_stability=stability,track_samples=len(xyz[74]),
                count_without_support=int((~ok[selected]).sum()),trials={})
    trial={}
    for name,train,shift in [("s4_only",[0],False),("s5_only",[1],False),
                             ("shared",[0,1],False),("adjusted",[0,1],True)]:
        fn,info=fit(xyz[74],obs,cams,train,shift)
        trial[name]=fn(xyz[74])
        table={}
        for ph,line in xyz.items():
            table[ph]=[scores(p,v) for p,v in zip(fn(line),obs)]
        record["trials"][name]=dict(**info,phases=table)
        print(name,info,"means",[(ph,[r["mean_px"] for r in t]) for ph,t in table.items()],flush=True)
    for i,lines in enumerate(obs):
        arms=[fn((a-origin)[:,::-1])[i] for a in s.get("arms",[])]
        painted(s,lines,[trial[("s5_only","s4_only")[i]][i],trial["adjusted"][i]],i,arms)
    record["s5_partitions"]=[]
    for held in (0,1):
        item=dict(held=("proximal","distal")[held])
        for allow,ordered in [(False,False),(True,False),(False,True),(True,True)]:
            fitobs=[obs[0],[obs[1][1-held]]]
            fn,info=fit(xyz[74],fitobs,cams,[0,1],allow,partial=True,
                        ordered_part=(1-held) if ordered else None)
            predicted=fn(xyz[74])[1]
            val=dense(predicted,.65)
            visible_line=val[visible(val)]
            qa={}
            for label,ix in (("trained",1-held),("held",held)):
                dist=cdist(dense(obs[1][ix],.65),visible_line).min(1)
                qa[label]=[round(float(dist.mean()),3),round(float(np.percentile(dist,95)),3)]
            key=("ordered_" if ordered else "")+("adjusted" if allow else "shared")
            item[key]=dict(**info,**qa)
        record["s5_partitions"].append(item)
        print("S5 split",item,flush=True)
    return record
