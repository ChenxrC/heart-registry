"""Small-sample three-view adjustment using only matched static landmarks.

The result is a relative detector shift in native pixels. It cannot certify
absolute depth, a CT transform or full camera poses. Keep delta in memory.
The two observations of a left-out landmark are triangulated only after
training without ANY observation of that landmark.
"""
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

from .xa_curve_fit import _curve_camera, _curve_project, _curve_triangulate


def _free(reference):
    if isinstance(reference, bool) or not isinstance(reference, (int, np.integer)) or reference not in range(3):
        raise ValueError("Expected a zero-based reference view")
    return np.delete(np.eye(6), (2*reference, 2*reference+1), axis=1)


def _projection(cam, xyz):
    pos, depth = _curve_project(cam, xyz)
    deriv = (cam[2] - (pos-255.5)[:, :, None]*cam[1])/depth[:, :, None]
    return pos, deriv


def bone_shift_basis(cams, reference=2):
    """Return orthonormal columns B for delta = (B @ z).reshape(3, 2).

    The reference shift is zero. A shared displacement along its principal
    ray behaves almost like two constant detector shifts in a narrow field.
    Exclude that weak direction *before* seeing any marks. The linearization
    site on this ray minimizes summed squared distance to the three axes.
    """
    free = _free(reference)
    if len(cams) != 3:
        raise ValueError("Expected three cameras")
    cameras = [_curve_camera(c) for c in cams]
    for a,b in combinations(cameras, 2):
        if np.linalg.norm(np.cross(a[1],b[1])) < .08 or np.linalg.norm(a[0]-b[0]) < 1.e-3:
            raise ValueError("Insufficient angular baseline")
    origin, axis = cameras[reference][:2]
    perpendicular = np.array([np.eye(3)-np.outer(c[1],c[1]) for c in cameras])
    a = perpendicular @ axis
    b = np.einsum("ijk,ik->ij", perpendicular, [c[0]-origin for c in cameras])
    site = origin + axis * (np.sum(a*b)/np.sum(a*a))
    derivative = np.vstack([_projection(c, site[None])[1][0] for c in cameras])
    weak = free.T @ derivative @ axis
    if np.linalg.norm(weak) < 1.e-8:
        raise ValueError("No transverse parallax")
    return free @ np.linalg.svd(weak[None], full_matrices=True)[2][1:].T


def _spread(marks):
    # Distinct landmarks with extent along two image directions in each view.
    for p in marks.transpose(1, 0, 2):
        s = np.linalg.svd(p-p.mean(axis=0), compute_uv=False)/np.sqrt(len(p))
        if pdist(p).min() < 6. or s[0] < 36. or s[1] < 14.:
            return False
    return True


def _linear_points(cameras, marks):
    # Intersect all three rays by minimizing the sum of squared distances.
    rays = np.stack([cam[1]+(marks[:, i]-255.5)@cam[3] for i,cam in enumerate(cameras)], axis=1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    proj = np.eye(3)-rays[:, :, :, None]*rays[:, :, None, :]
    rhs = np.einsum("nvij,vj->ni",proj,[cam[0] for cam in cameras])
    return np.linalg.solve(proj.sum(axis=1),rhs[:, :, None])[:, :, 0]


def _system(cameras, marks, basis, params):
    # Recompute this unregularized system when checking identifiability.
    xyz = params[3:].reshape(-1,3)
    mapped = [_projection(cam, xyz) for cam in cameras]
    residual = (np.hstack([p for p,_ in mapped]) - marks.reshape(-1,6)) + basis @ params[:3]
    point_jac = np.concatenate([j for _,j in mapped], axis=1)
    return residual, point_jac


def _fit(cameras, marks, basis, reference):
    n = len(marks)
    start = np.r_[np.zeros(3), _linear_points(cameras,marks).ravel()]
    # Isotropic offset prior in the orthonormal reduced basis. It must never
    # count as an observation for the rank or noise test.
    prior = np.eye(3)/48.

    def fun(x):
        residual, _ = _system(cameras,marks,basis,x)
        return np.r_[residual.ravel(),prior@x[:3]]

    def jac(x):
        _, point_jac = _system(cameras,marks,basis,x)
        j = np.zeros((n*6+3,len(x)))
        j[-3:,:3] = prior
        j[:-3,:3] = np.tile(basis,(n,1))
        for i, block in enumerate(point_jac):
            j[i*6:i*6+6, 3+3*i:6+3*i] = block
        return j

    opt = least_squares(fun,start,jac=jac,loss="soft_l1",f_scale=2.,max_nfev=120)
    delta = (basis @ opt.x[:3]).reshape(3,2)
    residual, points = _system(cameras,marks,basis,opt.x)
    norms = np.linalg.norm(residual.reshape(n,3,2), axis=2)

    # Eliminate independent 3D point increments with an orthogonal projector.
    # For unit-variance pixel errors the worst unit shift direction has
    # linearized gain 1/s_min. This diagnostic ignores the offset prior.
    q = np.linalg.qr(points,mode="complete")[0][:,:,3:].transpose(0,2,1)
    reduced = q.reshape(-1,6)
    def spectrum(d):
        sv = np.linalg.svd(reduced@d,compute_uv=False)
        rank = int(np.sum(sv>max(1.e-9,sv[0]*1.e-6)))
        if rank < d.shape[1]:
            return rank, None, None
        return rank, float(1./sv[-1]), float(sv[0]/sv[-1])

    full_rank, full_noise, _ = spectrum(_free(reference))
    rank, noise, condition = spectrum(basis)
    stats = dict(rank=rank, condition=condition, worst_axis_px_per_px=noise,
                 full_rank=full_rank, full_worst_axis_px_per_px=full_noise,
                 fit_median_px=float(np.median(norms)), fit_max_px=float(norms.max()))
    if rank != 3 or condition > 25:
        return stats, None, "ill_conditioned"
    if noise > 5.:
        return stats, None, "noise_sensitive"
    if (not opt.success or not np.isfinite(opt.x).all()
            or np.linalg.norm(delta,axis=1).max() > 64.):
        return stats, None, "unstable_fit"
    return stats, delta, None


def _held_errors(cameras, mark):
    """Rotate the test detector, each time using only the two other rays."""
    errors = []
    for held in range(3):
        pair = [i for i in range(3) if i!=held]
        xyz, _ = _curve_triangulate([cameras[i] for i in pair],[mark[i:i+1] for i in pair])
        pred, _ = _curve_project(cameras[held],xyz)
        errors.append(np.linalg.norm(pred[0]-mark[held]))
    return errors


def fit_bone_review(cams, marks, reference=2):
    """Fit three identifiable shift components from 4-6 confirmed bone points.

    marks[j,i] is landmark j in view i in native xy. Project with +delta
    and triangulate with measured xy minus delta. The scalar report may be
    serialized. The second return is None for *any* rejection.
    """
    _free(reference)  # Validate even on an incomplete review.
    a = np.asarray(marks,float)
    if a.shape == (0,):
        a = a.reshape(0,3,2)
    if (len(cams)!=3 or a.ndim!=3 or a.shape[1:]!=(3,2) or len(a)>6
            or not np.isfinite(a).all() or np.any((a<0)|(a>511))):
        raise ValueError("Expected up to six corresponding sets of three native xy points")
    stats = dict(n=len(a),reference=int(reference),rank=None, condition=None,
                 worst_axis_px_per_px=None,full_rank=None,full_worst_axis_px_per_px=None,
                 fit_median_px=None,fit_max_px=None,loo_before_px=None,loo_after_px=None,
                 loo_after_p90_px=None,loo_max_delta_px=None,loo_improved=None,loo_views=[])

    def reject(status):
        return dict(stats,status=status),None

    if len(a)<4:
        return reject("insufficient_landmarks")
    if not _spread(a):
        return reject("poor_coverage")
    try:
        basis = bone_shift_basis(cams,reference)
        cameras = [_curve_camera(c) for c in cams]
        info, delta, failure = _fit(cameras,a,basis,reference)
        stats.update(info)
        if failure is not None:
            return reject(failure)
        before, after, drift = [], [], []
        for i, test in enumerate(a):
            # No initialization, seed, weights or inlier choices from the full fit.
            _, shifted, failure = _fit(cameras,np.delete(a,i,axis=0),basis,reference)
            if failure is not None:
                return reject(failure)
            before.append(_held_errors(cameras,test))
            after.append(_held_errors(cameras,test-shifted))
            drift.append(float(np.linalg.norm(shifted-delta,axis=1).max()))
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return reject("invalid_geometry")

    before, after = np.array(before), np.array(after)
    views = [dict(before_px=float(np.median(b)),after_px=float(np.median(c)))
             for b,c in zip(before.T,after.T)]
    improved = int(np.sum(np.median(before,axis=1)>np.median(after,axis=1)))
    stats.update(loo_before_px=float(np.median(before)),loo_after_px=float(np.median(after)),
                 loo_after_p90_px=float(np.percentile(after,90)),loo_improved=improved,
                 loo_max_delta_px=max(drift),loo_views=views)
    # Screening heuristics in native pixels, never clinical error tolerances.
    if max(drift)>4.:
        return reject("unstable_jackknife")
    if (stats["fit_max_px"]>9. or stats["loo_after_px"]>6.
            or stats["loo_after_p90_px"]>12. or after.max()>18.):
        return reject("held_inconsistent")
    if (stats["loo_before_px"]-stats["loo_after_px"] < 1.
            or improved < np.ceil(2*len(a)/3)
            or any(v["after_px"]>v["before_px"]+.5 for v in views)):
        return reject("no_clear_gain")
    return dict(stats,status="candidate"),delta
