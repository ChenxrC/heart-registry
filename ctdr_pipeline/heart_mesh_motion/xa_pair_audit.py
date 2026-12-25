"""Local, descriptive two-view audit for partial manual XA reviews.

One observed epipolar direction is probed, with the second view fixed.
Never substitute this result for a multiview camera solution.
"""
import numpy as np
from itertools import combinations
from scipy.spatial.distance import pdist
from .xa_pose import _pose_rays
from .xa_manual_review import review_same_view
from .xa_curve_fit import _curve_camera, _curve_project, _curve_offsets
from .xa_reviewed_curves import _attach
from .xa_phase_compare import _project_pair


def pixel_pairs(points):
    p = np.asarray(points,float)
    if p.ndim!=3 or p.shape[1:]!=(2,2) or not np.isfinite(p).all() or np.any((p<0)|(p>511)):
        raise ValueError("Need paired native pixels")
    return p


def _summarize(d):
    return dict(median_px=float(np.median(d)), max_px=float(np.max(d)),
                errors_px=np.asarray(d,float).tolist())


def _map_error(train, held, model):
    fixed = train[:,0]
    moving = train[:,1]
    if model=="translation":
        return float(np.linalg.norm(held[0]-held[1]-np.median(fixed-moving,axis=0)))
    x,y = moving-moving.mean(0),fixed-fixed.mean(0)
    u,s,vt = np.linalg.svd(x.T@y)
    det = np.linalg.det(u@vt)
    rotation = u@np.diag([1,det])@vt
    scale = 1.
    if model=="similarity":
        scale = (s[0]+det*s[1])/max(1.e-9,float(np.sum(x*x)))
    prediction = fixed.mean(0) + (held[1]-moving.mean(0)) @ rotation * scale
    return float(np.linalg.norm(prediction-held[0]))


def plane_audit(points):
    """Compare 2D predictions with and without holding near-duplicates together."""
    p = pixel_pairs(points)
    if len(p)<3:
        raise ValueError("Not enough XA/DRR pairs")
    spread = [float(np.linalg.svd(x-x.mean(0),compute_uv=False)[-1]/np.sqrt(len(x)))
              for x in p.transpose(1,0,2)]
    clusters = [{i} for i in range(len(p))]
    near = []
    for i,j in combinations(range(len(p)),2):
        d=np.linalg.norm(p[i]-p[j],axis=1)
        if d.min()<4*388/240:
            near.append(dict(indices=[i+1,j+1],xa_px=float(d[0]),drr_px=float(d[1])))
            joined=clusters[i]|clusters[j]
            for k in joined:
                clusters[k]=joined
    metrics = {k:_summarize([_map_error(np.delete(p,i,0),v,k) for i,v in enumerate(p)])
               for k in ("translation","rigid","similarity")}
    # Average the readings within each repeated site so it gets one vote.
    site = np.array([p[sorted(c)].mean(0) for i,c in enumerate(clusters) if min(c)==i])
    after = None
    if len(site)>=3 and len(site)<len(p):
        after = _summarize([_map_error(np.delete(site,i,0),v,"translation")
                            for i,v in enumerate(site)])
    return dict(observations=len(p),sites=len(site),near=near,minor_spread_px=spread,
                before=_summarize(np.linalg.norm(p[:,0]-p[:,1],axis=1)), loo=metrics,
                collapsed_loo=after,decision=review_same_view(site)["status"])


def signed_normal(cams, observations):
    """Signed distance of the first observation to the line from view two."""
    p=pixel_pairs(observations)
    a,b=cams
    x,dx=_pose_rays(a,p[:,0])
    y,_=_pose_rays(b,p[:,1])
    base=np.subtract(b["source"],a["source"])
    normal=np.cross(y,base)@dx.T
    length=np.linalg.norm(normal,axis=1)
    if length.min()<1.e-9:
        raise ValueError("Undefined epipolar line")
    return (np.cross(x,y)@base)/length,normal/length[:,None]


def _one_component(cams,pairs):
    d,n=signed_normal(cams,pairs)
    axis=n.mean(axis=0)
    if np.linalg.norm(axis)<.9:
        raise ValueError("No common normal")
    axis=axis/np.linalg.norm(axis)
    if min(n@axis)<.9:
        raise ValueError("Normals disagree")
    return axis*np.median(d/(n@axis))


def cross_audit(cams,marks,series):
    """Unapplied shift is returned for negative-control projections in RAM only."""
    p=pixel_pairs(marks)
    if len(p)<3 or any(pdist(v).min()<6 for v in p.transpose(1,0,2)):
        raise ValueError("Require three distinct correspondences for a one-parameter holdout")
    d,n=signed_normal(cams,p)
    offsets=np.array([_one_component(cams,np.delete(p,i,0)) for i in range(len(p))])
    loo=np.abs(d-np.sum(n*offsets,axis=1))
    shift=_one_component(cams,p)
    holdout={}
    for name,xy in series.items():
        raw,u=signed_normal(cams,xy)
        # The two signed residuals r_i=d_i-n_i*shift differ by at least
        # |d_i-d_j|-D||n_i-n_j|| for every shift of norm <= D. Consequently
        # at least one absolute residual is no smaller than half that bound.
        gap=np.abs(d[:,None]-raw[None,:])
        spread=np.linalg.norm(n[:,None,:]-u[None,:,:],axis=2)
        bound=np.maximum(0.,gap-512*np.sqrt(2)*spread)/2
        holdout[name]=dict(before_px=np.abs(raw).tolist(),after_px=np.abs(raw-u@shift).tolist(),
                           worst_lower_bound_px=float(bound.max()),
                           any_pair_lower_bound_px=float(bound.min()))
    cond=float(np.linalg.cond(n))
    return dict(n=len(p),axis_magnitude_px=float(np.linalg.norm(shift)),
                normal_condition=cond if np.isfinite(cond) else None,
                before=_summarize(np.abs(d)), after_loo=_summarize(loo),
                independent=holdout,applied=False),shift


def root_audit(cams,lines,model,branches):
    """Check visible trunk attribution, free roots and constrained roots."""
    refs=[_curve_camera(c) for c in cams]
    roots=np.asarray(branches)[:,:,0]
    if len(roots)!=2:
        raise ValueError("Expected two manual branches")
    free,attached=[],[]
    rows=[]
    for observations in roots:
        err,_=_project_pair(cams,observations)
        free.append(err)
        pt,_=_attach(refs[:2],model,observations[:2])
        residual=_curve_project(refs[2],pt)[0][0]-observations[2]
        attached.append(residual)
        own=[float(np.sqrt(_curve_offsets(x[None],y)[2].min())) for x,y in zip(observations,lines)]
        rows.append(dict(image_trunk_px=own,free_px=float(np.linalg.norm(err)),
                         attached_px=float(np.linalg.norm(residual))))
    def transfer(errors):
        return float(np.linalg.norm(errors[0]-errors[1]))
    return dict(branches=rows, free_transfer_px=transfer(free),
                attached_transfer_px=transfer(attached),minimax_lower_bound_px=transfer(attached)/2)
