"""Two matched-detector, vessel-only projections. Volume, poses and point lists stay in memory."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import rca_e_projection as pr


def preview(points):
    return (np.asarray(points)-61.5)*240/388-.5


def vessel_sample(volume, spacing, main, side):
    """Restrict the enhanced region to connected components next to the recovered axes."""
    both=np.vstack([main,side])
    lo=np.maximum(0,np.floor((both.min(0)-4.)/spacing).astype(int))
    hi=np.minimum(volume.shape,np.ceil((both.max(0)+4.)/spacing).astype(int)+1)
    hu=ndi.gaussian_filter(volume[tuple(map(slice,lo,hi))].astype("f"),.20/spacing)
    at=np.argwhere(hu>=150)
    loc=(at+lo)*spacing
    dm,ds=[cKDTree(pr.dense(line,.18)).query(loc)[0] for line in (main,side)]
    inside=(dm<=2.6)|(ds<=1.8)
    seed=np.minimum(dm,ds)<.55
    region=np.zeros_like(hu,dtype=bool)
    region[tuple(at[inside].T)]=True
    labels,total=ndi.label(region,structure=np.ones((3,3,3)))
    ids=labels[tuple(at.T)]
    sizes=np.bincount(ids[seed],minlength=total+1)
    valid=(ids>0)&(sizes[ids]>=5)
    if not valid.any():
        raise ValueError("Unsupported CTA window")
    # This partition only assigns display colors. It cannot prove shared anatomy.
    arm=(ds[valid]<dm[valid])&(ds[valid]<=1.8)
    value=np.clip((hu[tuple(at[valid].T)]-85)/270.,.1,1.30)
    return loc[valid],arm,value


def deposit(xy,weight,size=240):
    """Bilinear splat to pixel centers. Outside samples never wrap to the opposite edge."""
    low=np.floor(xy).astype(int)
    x,y=low.T
    u,v=(xy-low).T
    result=np.zeros((size,size))
    for dx,dy,w in [(0,0,(1-u)*(1-v)),(0,1,(1-u)*v),(1,0,u*(1-v)),(1,1,u*v)]:
        i,j=x+dx,y+dy
        keep=(i>=0)&(i<size)&(j>=0)&(j<size)
        np.add.at(result,(j[keep],i[keep]),(weight*w)[keep])
    return result


def thickness(s,fn):
    """Project subvoxels using the frozen perspective model, with local pixel-area correction."""
    loc,arm,value=s["samples"]
    xyz=(loc-s["origin"])[:,::-1]
    area=[]
    center=fn(xyz)
    derivatives=[fn(xyz+d*.05) for d in np.eye(3)]
    for i,q in enumerate(center):
        jac=np.stack([(preview(plus[i])-preview(q))/.05 for plus in derivatives],axis=-1)
        area.append(np.linalg.norm(np.cross(jac[:,0,:],jac[:,1,:]),axis=1))
    out=np.zeros((2,2,240,240))
    pitch=s["pitch"]
    offsets=(np.indices((3,2,2)).reshape(3,-1).T+.5)/[3.,2.,2.]-.5
    # Spreading one voxel over subvoxels avoids stripes from anisotropic CT slices.
    for offset in offsets:
        projected=fn(xyz+(pitch*offset)[::-1])
        for i,pos in enumerate(projected):
            weight=value*pitch.prod()*area[i]/len(offsets)
            for k,choose in enumerate((~arm,arm)):
                out[i,k]+=deposit(preview(pos[choose]),weight[choose])
    return ndi.gaussian_filter(out,(0,0,.54,.54),mode="constant")


def paint(density,root):
    a,b=1.-np.exp(-density*np.array([1.12,1.75])[:,None,None])
    # Composite side on top when paths overlap. This is display order, never depth.
    alpha=b+(1-b)*a
    color=(b[...,None]*[255,165,34]+((1-b)*a)[...,None]*[32,221,198])/np.maximum(alpha[...,None],1.e-8)
    rgba=np.dstack([color,255*alpha])
    im=Image.fromarray(np.clip(np.rint(rgba),0,255).astype("uint8"))
    if np.all((root>=-.5)&(root<239.5)):
        mark=Image.new("RGBA",(960,960))
        draw=ImageDraw.Draw(mark)
        x,y=(root+.5)*4-.5
        for r,c,w in [(27,"#09243b",10),(25,"white",6)]:
            for start in (8,98,188,278):
                draw.arc((x-r,y-r,x+r,y+r),start,start+69,fill=c,width=w)
        im=Image.alpha_composite(im,mark.resize((240,240),Image.Resampling.LANCZOS))
    return im


def alternatives(s):
    from rca_e_xa_paths import assess
    obs=[[pr.native(x) for x in group] for group in assess(s["artifacts"])[0]]
    xyz=(s["trunk"]-s["origin"])[:,::-1]
    fn,info=pr.fit(xyz,obs,s["cams"],[0,1],False)
    prior=json.loads((s["artifacts"]/"rca_e_study_01/summary.json").read_bytes())
    old=prior["projection"]["trials"]["shared"]
    metrics=[pr.scores(a,b) for a,b in zip(fn(xyz),obs)]
    if metrics!=old["phases"]["74"] or any(old[k]!=v for k,v in info.items()):
        raise ValueError("Different common pose")
    return {"shared":(fn,info,metrics),"adjusted":(s["pose"],s["fit_info"],s["fit_metrics"])}


def render(s):
    if "modes" not in s:
        s["modes"]=alternatives(s)
    if "samples" not in s:
        s["samples"]=vessel_sample(s["vol"][74],s["pitch"],s["trunk"],s["branch"])
    result=dict(schema="rca-e-projection-v1",phase=74,manual_points_used=0,branch_used_for_fit=False,
                calibration_applied=False,patient_tre_mm=None,method="Vessel-only CTA subvoxel forward splat",
                views={})
    origins=[]
    path=pr.dense(s["branch"],.12)
    joined=np.argmin(np.linalg.norm(s["trunk"]-path[0],axis=1))
    for name,(fn,info,metrics) in s["modes"].items():
        data=thickness(s,fn)
        branches=fn((path-s["origin"])[:,::-1])
        trunks=fn((s["trunk"]-s["origin"])[:,::-1])
        origins.append(np.array([p[0] for p in branches]))
        result["views"][name]=dict(shift_norm_px=info["shift_norm_px"],series={})
        for i,b in enumerate(branches):
            if not np.allclose(b[0],trunks[i][joined],atol=1.e-6):
                raise ValueError("Discontinuous projection")
            pos=preview(b)
            inside=np.all((pos>=-.5)&(pos<239.5),axis=1)
            im=paint(data[i],pos[0])
            im.save(s["out"]/f"{name}_S{i+4}.png")
            item=dict(main_fit_px=metrics[i]["mean_px"],branch_root_in_view=bool(inside[0]),
                      branch_inside_fraction=round(float(inside.mean()),3),
                      trunk_inside_fraction=metrics[i]["in_preview_fraction"])
            result["views"][name]["series"]["S"+str(i+4)]=item
            print(name,i+4,item,flush=True)
    result["root_separation_detector_px"]=np.linalg.norm(origins[0]-origins[1],axis=1).round(2).tolist()
    print("Projected root sensitivity",result["root_separation_detector_px"],flush=True)
    (s["out"]/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    template=Path(__file__).with_name("rca_e_projection.html")
    if template.exists():
        publish(s["out"], result)


def publish(out,result):
    template=Path(__file__).with_name("rca_e_projection.html").read_text(encoding="utf8")
    (out/"index.html").write_text(template.replace("__STUDY__",json.dumps(result,allow_nan=False)),encoding="utf8")
