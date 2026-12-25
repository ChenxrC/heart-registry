"""Exploratory side-track candidates, independent of the XA contours."""
import numpy as np
from scipy import ndimage as ndi


def propose(vol,spacing,main,threshold):
    from skimage.graph import MCP_Geometric
    from rca_tube_probe import arc
    lo=np.maximum(0,np.floor((main.min(0)-19)/spacing).astype(int))
    hi=np.minimum(vol.shape,np.ceil((main.max(0)+19)/spacing).astype(int))
    hu=ndi.gaussian_filter(vol[tuple(map(slice,lo,hi))].astype(np.float32),.26/spacing)
    mask=np.ones(hu.shape,bool)
    coords=np.rint(arc(main,.16)/spacing-lo).astype(int)
    mask[tuple(coords.T)]=False
    dist=ndi.distance_transform_edt(mask,sampling=spacing)
    tissue=(hu>threshold)&(dist>=3.0)&(dist<=16.)
    labels,_=ndi.label(tissue,structure=np.ones((3,3,3)))
    boxes=ndi.find_objects(labels)
    sizes=np.bincount(labels.ravel())*spacing.prod()
    paths=[]
    for i,b in enumerate(boxes,1):
        if not 5<=sizes[i]<=275:
            continue
        a=labels[b]==i
        d=dist[b]
        if d[a].min()>3.6 or d[a].max()<8.:
            continue
        origin=np.array([r.start for r in b])
        start=np.array(np.unravel_index(np.where(a,d,np.inf).argmin(),a.shape))
        end=np.array(np.unravel_index(np.where(a,d,-np.inf).argmax(),a.shape))
        center=(start+origin+lo)*spacing
        near=np.linalg.norm(main-center,axis=1)
        root=near.argmin()
        if not 6<=root<len(main)-6 or near[root]>4:
            continue
        # Any route must have image support even at its attachment.
        r=main[root]/spacing-lo
        first=np.maximum(0,np.minimum(origin,np.rint(r).astype(int))-4)
        last=np.minimum(np.maximum(origin+np.array(a.shape),np.rint(r).astype(int)+1)+4,hu.shape)
        bbox=tuple(map(slice,first,last))
        allowed=(labels[bbox]==i)|(dist[bbox]<3.15)
        depth=ndi.distance_transform_edt((hu[bbox]>threshold)&allowed,sampling=spacing)
        cost=np.where(allowed,1.+1./(.20+depth)+np.maximum(0,threshold-hu[bbox])*.05,np.inf)
        solver=MCP_Geometric(cost,sampling=tuple(spacing))
        begin=tuple(np.rint(r).astype(int)-first)
        finish=tuple(end+origin-first)
        solver.find_costs([begin],[finish])
        path=(np.array(solver.traceback(finish))+lo+first)*spacing
        if np.linalg.norm(np.diff(path,axis=0),axis=1).sum()>35:
            continue
        path=arc(ndi.gaussian_filter1d(path,.8,axis=0,mode="nearest"),.4)
        path[0]=main[root]
        samples=ndi.map_coordinates(vol,(path/spacing).T,order=1)
        if np.percentile(samples,10)<125 or np.min(samples)<55:
            continue
        paths.append((root,path))
    return sorted(paths,key=lambda item:-len(item[1]))


def assess(s):
    vol=s["vol"][74]
    pitch=s["pitch"]
    main=s["line"][74]
    ok=s["accepted"][74]
    three=[propose(vol,pitch,main,t) for t in (135,160,185)]
    rows=[]
    paths=[]
    for ix,path in three[1]:
        if not ok[ix] or ix>=len(main)*.84:
            continue
        counts=1
        for more in [three[0],three[2]]:
            if any(abs(ix-j)<=6 and np.linalg.norm(path[-1]-p[-1])<4 for j,p in more):
                counts+=1
        if counts<2:
            continue
        info={}
        for ph in (67,74,81):
            shifted=path+s["line"][ph][ix]-main[ix]
            hu=ndi.map_coordinates(s["vol"][ph],(shifted/pitch).T,order=1)
            info[ph]=round(float(np.mean(hu>=150)),3)
        rows.append(dict(threshold_votes=counts,
                    length_mm=round(float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),2),
                    high_signal_fraction=info))
        paths.append(path)
    return dict(counts=[len(p) for p in three],repeated=rows),paths
