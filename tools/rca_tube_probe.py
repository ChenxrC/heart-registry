"""Research-only local curved-plane CT probing, in-memory paths and masks."""
from pathlib import Path
import os
import sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline


def arc(line, step=.72):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
    if np.any(np.diff(d)<1.e-6) or d[-1]<3:
        raise ValueError("Degenerate path")
    return CubicSpline(d,line)(np.linspace(0,d[-1],int(np.ceil(d[-1]/step))+1))


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-9)


def bases(line):
    t=unit(np.gradient(ndi.gaussian_filter1d(line,2,axis=0,mode="nearest"),axis=0))
    u=np.eye(3)[np.argmin(abs(t[0]))]
    axes=[]
    for a in t:
        u=unit(u-a*np.dot(a,u))
        axes.append(u)
    return np.array(axes), np.cross(t,np.array(axes))


def sections(vol, line, spacing, n=96, res=.16):
    u,v=bases(line)
    idx=(np.arange(n)-(n-1)*.5)*res
    grid=(line[:,None,None,:]+u[:,None,None,:]*idx[None,None,:,None]+
          v[:,None,None,:]*idx[None,:,None,None])
    return ndi.map_coordinates(vol, (grid/spacing).transpose(3,0,1,2),order=1,cval=-1024)


def ridge_path(vol, spacing, hints, threshold=150., band=4.8):
    """Segment-wise geodesic in a tube around approximate local image hints."""
    from skimage.graph import MCP_Geometric
    rough=arc(hints,step=.45)
    lo=np.maximum(0,np.floor((rough.min(0)-band-2)/spacing).astype(int))
    hi=np.minimum(vol.shape,np.ceil((rough.max(0)+band+2)/spacing).astype(int))
    crop=vol[tuple(map(slice,lo,hi))]
    data=ndi.gaussian_filter(crop.astype(np.float32),.25/spacing)
    # Only calculate the distance to the proposal around its sampled centre.
    marks=np.ones(crop.shape,bool)
    marks[tuple(np.rint(rough/spacing-lo).astype(int).T)]=False
    dist=ndi.distance_transform_edt(marks,sampling=spacing)
    core=np.asarray(data>=threshold)
    depth=ndi.distance_transform_edt(core,sampling=spacing).clip(0,1.8)
    cost=(1+0.22*dist**2+1.5/(depth+.28)+
          (np.maximum(0,285.-data)/90.)**2+.002*np.maximum(0,data-690.))
    cost[dist>band]=np.inf
    path=[]
    centres=[]
    for x in hints:
        p=x/spacing-lo
        a=np.maximum(0,np.floor(p-2.4/spacing).astype(int))
        b=np.minimum(np.ceil(p+2.4/spacing+1).astype(int),data.shape)
        box=tuple(map(slice,a,b))
        pos=(np.moveaxis(np.indices(b-a),0,-1)+a-p)*spacing
        value=cost[box]+.45*np.sum(pos**2,axis=-1)
        centres.append(np.array(np.unravel_index(value.argmin(),value.shape))+a)
    for p,q in zip(centres,centres[1:]):
        a=np.maximum(0,np.minimum(p,q)-np.ceil((band+2)/spacing).astype(int))
        b=np.minimum(data.shape,np.maximum(p,q)+np.ceil((band+2)/spacing).astype(int)+1)
        solver=MCP_Geometric(cost[tuple(map(slice,a,b))],sampling=tuple(spacing))
        solver.find_costs([tuple(p-a)],[tuple(q-a)])
        segment=np.array(solver.traceback(tuple(q-a)))+a+lo
        path.extend(segment[1:] if path else segment)
    points=arc(np.asarray(path)*spacing, step=.35)
    line=arc(ndi.gaussian_filter1d(points,2.3,axis=0,mode="nearest"))
    return line


def shape_mask(img, cut=170, radius=3.4, resolution=.16):
    """Component near the predicted lumen, no enforced interpolation of gaps."""
    n=img.shape[0]
    y,x=np.ogrid[:n,:n]
    d=np.hypot(y-(n-1)*.5,x-(n-1)*.5)*resolution
    m=(ndi.gaussian_filter(img.astype(float),.8)>cut)&(d<radius)
    labels,num=ndi.label(m)
    if num==0 or not (m&(d<1.05)).any():
        return np.zeros_like(m)
    i=labels.ravel()[np.argmin(np.where(m,d,np.inf))]
    return labels==i


def recenter(vol,spacing,line,steps=2):
    for _ in range(steps):
        a,b=bases(line)
        move=[]
        for i,im in enumerate(sections(vol,line,spacing)):
            mask=shape_mask(im)
            if mask.sum()<10 or mask.sum()>650:
                move.append(np.zeros(3))
                continue
            dy,dx=(np.array(ndi.center_of_mass(mask))-47.5)*.16
            move.append((dx*a[i]+dy*b[i])*min(1.,.7/max(np.hypot(dx,dy),.01)))
        line=line+ndi.gaussian_filter1d(np.array(move),1.15,axis=0)
    return line


def diagnostics(vol,line,spacing):
    stack=sections(vol,line,spacing)
    core=stack[:,46:50,46:50].mean(axis=(1,2))
    radius=np.sqrt(np.array([shape_mask(im).sum() for im in stack])/np.pi)*.16
    return dict(sections=len(line),length_mm=float(np.linalg.norm(np.diff(line,axis=0),axis=1).sum()),
                core_p10_median_p90_hu=np.percentile(core,[10,50,90]).round(1).tolist(),
                core_above_150=int((core>=150).sum()),
                diameter_p10_median_p90_mm=np.round(np.percentile(2*radius,[10,50,90]),2).tolist())


def sam31_directory():
    """Resolve a locally installed, trusted SAM adapter."""
    import json
    directory = os.environ.get("RCA_SAM31_DIR")
    local = Path(__file__).with_name("rca_sam31.local.json")
    if not directory and local.is_file():
        directory = json.loads(local.read_bytes())["path"]
    if not directory or not (Path(directory) / "engine.py").is_file():
        raise FileNotFoundError("Set RCA_SAM31_DIR to the trusted folder containing engine.py")
    return Path(directory).resolve()


def tracker():
    import types
    root = sam31_directory()
    sys.path.insert(0,str(root))
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import engine
    if Path(engine.__file__).resolve()!=(root/"engine.py").resolve():
        raise ValueError("Unexpected model adapter")
    # Keep upstream demo paths untouched and caches out of the prior project.
    engine.os=types.SimpleNamespace(environ={})
    return engine.Segmenter()


def sam_masks(net, stack, gray, chunk=23):
    masks=np.zeros(stack.shape,dtype=bool)
    prompts=[]
    for indices in np.array_split(np.arange(len(stack)),int(np.ceil(len(stack)/chunk))):
        pos=len(indices)//2
        start=indices[pos]
        seed=shape_mask(stack[start])
        if seed.sum()<12 or seed.sum()>620:
            continue
        y,x=np.nonzero(seed)
        box=[int(x.min()-2),int(y.min()-2),int(x.max()+3),int(y.max()+3)]
        clicks=[[48,48,1],[23,48,0],[73,48,0],[48,23,0],[48,73,0]]
        prompt_y,prompt_x=np.unravel_index(np.argmax(ndi.distance_transform_edt(seed)),seed.shape)
        clicks[0]=[int(prompt_x),int(prompt_y),1]
        frames=np.ascontiguousarray(gray(stack[indices],-100,720))
        out=net.run(object(),frames,pos,box,clicks)
        net.feature_key=net.features=None
        for i in range(len(indices)):
            masks[indices[i]]=out[i]
        prompts.append(int(start))
        print("SAM sections processed",int(indices[-1])+1,flush=True)
    return masks,prompts
