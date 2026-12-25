"""Evaluate reviewed XA branches and a constrained camera/curve experiment.

The third detector defines the offset reference. Only its *static* landmarks
may be used in the joint objective. Its vascular observations are held out.
Direction clicks are points on a projected tangent, never homologous tips.
All geometry is transient. The public result contains scalar diagnostics only.
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .xa_bone_review_fit import bone_shift_basis
from .xa_curve_fit import (
    _curve_camera, _curve_directed, _curve_fit_pair, _curve_metrics,
    _curve_offsets, _curve_project, _curve_samples,
)


def _attach(cameras, trunk, roots):
    """Find one point on the fitted trunk using the two training roots."""
    def residuals(xyz):
        return np.stack([_curve_project(c, xyz)[0] - p
                         for c, p in zip(cameras, roots)], axis=1)

    # Bracket a common fractional trunk position before a sub-segment search.
    axis = np.arange(len(trunk))
    probes = np.linspace(0., axis[-1], (len(trunk)-1)*8+1)
    def at(t):
        return np.column_stack([np.interp(t, axis, col) for col in trunk.T])

    choice = np.argmin(np.sum(residuals(at(probes))**2, axis=(1,2)))
    interval = (probes[max(0,choice-1)], probes[min(len(probes)-1,choice+1)])
    opt = minimize_scalar(lambda t: np.sum(residuals(at(t))**2), bounds=interval,
                          method="bounded", options={"xatol":1.e-8})
    return at(opt.x), float(np.sqrt(opt.fun / 2.))


def _tangent(camera, root, direction):
    p, _ = _curve_project(camera, root)
    dp = direction @ camera[2].T - (direction @ camera[1])*(p[0]-255.5)
    # Drop near-axial directions: their detector angle is not reliable.
    norm = np.linalg.norm(dp)
    if norm < .01*np.linalg.norm(camera[2], axis=1).min():
        return None
    return dp / norm


def _branch(cameras, trunk, observed):
    training = cameras[:2]
    roots = observed[:,0]
    root, rms = _attach(training, trunk, roots[:2])
    prediction = _curve_project(cameras[2],root)[0][0]
    projected = _curve_project(cameras[2],trunk)[0]
    d2 = _curve_offsets(roots[2:],projected)[2]
    result = dict(root_error_px=float(np.linalg.norm(prediction-roots[2])),
                  train_root_rms_px=rms, root_to_trunk_px=float(np.sqrt(d2.min())),
                  direction_deg=None, plane_angle_deg=None)
    arrows = observed[:,1]-roots
    lengths = np.linalg.norm(arrows, axis=1)
    if lengths.min() < 2.:
        return dict(result,status="short_direction")
    arrows = arrows / lengths[:,None]
    normals = []
    for c, p, d in zip(training, roots, arrows):
        normal = np.cross(c[1]+(p-255.5)@c[3], d@c[3])
        normals.append(normal / np.linalg.norm(normal))
    tangent = np.cross(*normals)
    sine = np.linalg.norm(tangent)
    result["plane_angle_deg"] = float(np.degrees(np.arcsin(min(sine,1.))))
    if sine < np.sin(np.radians(3.)):
        return dict(result,status="near_parallel_planes")
    tangent /= sine
    signs = []
    for c, d in zip(training, arrows):
        t = _tangent(c,root,tangent)
        if t is None:
            return dict(result,status="foreshortened")
        signs.append(np.dot(t,d))
    if signs[0]*signs[1] <= 0:
        return dict(result,status="inconsistent_directions")
    # Resolve the line's sign using input arrows only.
    predicted = _tangent(cameras[2],root,np.sign(signs[0])*tangent)
    if predicted is None:
        return dict(result,status="foreshortened")
    dot = np.clip(predicted@arrows[2],-1.,1.)
    return dict(result,status="exploratory",direction_deg=float(np.degrees(np.arccos(dot))))


def _xyz_grad(camera, projected, depth, g):
    return (g @ camera[2] - np.sum(g*(projected-255.5), axis=1, keepdims=True)*camera[1])/depth


def _initial_bones(cameras, marks):
    """Least-squares intersection of three corrected rays per static point."""
    projectors = []
    for i,c in enumerate(cameras):
        rays = c[1]+(marks[:,i]-255.5)@c[3]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        projectors.append(np.eye(3) - rays[:,:,None]*rays[:,None,:])
    h = sum(projectors)
    if np.min(np.linalg.eigvalsh(h)) < 1.e-5:
        raise ValueError("Degenerate static geometry")
    rhs = sum(q @ c[0] for q,c in zip(projectors,cameras))
    return np.linalg.solve(h,rhs[...,None])[...,0]


def _joint_loss(xyz, offsets, bones, initial, cameras, targets, arcs, marks):
    """Gradients of vessel loss, static reprojection and shift prior."""
    value = .5*np.sum(offsets**2)
    grad = np.zeros_like(xyz)
    shift_grad = offsets.copy()
    bone_grad = np.zeros_like(bones)
    # Equal per-curve weight irrespective of the chosen sampling density.
    n = len(xyz)
    for i,c in enumerate(cameras[:2]):
        p, depth = _curve_project(c,xyz)
        observed = p+offsets[i]
        fwd,g = _curve_directed(observed,targets[i])
        back,h = _curve_directed(targets[i],observed,variable_poly=True)
        ratio = n / len(targets[i])
        weight = np.full((n,1),.035)
        weight[[0,-1]] = 2.
        r = observed-arcs[i]
        value += (fwd+ratio*back+.5*np.sum(weight*r*r))/n
        g = (g+ratio*h+weight*r)/n
        grad += _xyz_grad(c,p,depth,g)
        shift_grad[i] += g.sum(axis=0)
    d = xyz-initial
    bend = np.diff(xyz,n=2,axis=0)
    value += .5*(.2*np.sum(d*d)+14.*np.sum(bend*bend))/n
    grad += .2*d/n
    grad[:-2] += 14.*bend/n
    grad[1:-1] -= 28.*bend/n
    grad[2:] += 14.*bend/n

    # Static correspondences tie all cameras to the fixed third detector.
    for i,c in enumerate(cameras):
        p,depth = _curve_project(c,bones)
        r = p-marks[:,i]
        if i<2:
            r += offsets[i]
        scale = np.sqrt(1.+np.sum(r*r,axis=1,keepdims=True)/9.)
        value += 9.*np.mean(scale-1.)
        g = r/(scale*len(r))
        bone_grad += _xyz_grad(c,p,depth,g)
        if i<2:
            shift_grad[i] += g.sum(axis=0)
    return float(value),grad,shift_grad,bone_grad


def _radius(cameras, xyz):
    limits = []
    for c in cameras:
        z = _curve_project(c,xyz)[1]
        limits.append(np.minimum(z,c[-1]-z))
    r = np.minimum(10.,np.minimum.reduce(limits)/(2*np.sqrt(3.)))
    return np.broadcast_to(r,xyz.shape)


def _static_rms(cameras, bones, marks, offsets):
    residual = [_curve_project(c,bones)[0] - marks[:,i] + (offsets[i] if i<2 else 0.)
                for i,c in enumerate(cameras)]
    return float(np.sqrt(np.mean(np.sum(np.square(residual),axis=-1))))


def _joint(cameras, lines, marks, initial, fitted, basis):
    bones = _initial_bones(cameras,marks)
    arcs = [_curve_samples(p,len(initial)) for p in lines]
    targets = [_curve_samples(p,2*len(initial)-1) for p in lines]
    # Keep both reviewed endpoints exactly at the bone-corrected triangulation.
    free = slice(1,-1)
    width = initial[free].size
    # Work in the same reduced subspace as the independent bone fit.
    # The infinity norm bound enforces at most 1.5 px on every detector axis.
    reduced = basis[:4]
    limit = 1.5 / np.linalg.norm(reduced,ord=np.inf)
    r = np.r_[_radius(cameras[:2],initial)[free].ravel(),
              np.full(3,limit),_radius(cameras,bones).ravel()]

    def unpack(z):
        curve = initial.copy()
        curve[free] += z[:width].reshape(-1,3)
        offsets = (reduced @ z[width:width+3]).reshape(2,2)
        return curve,offsets,bones+z[width+3:].reshape(-1,3)

    def objective(z):
        v,g,s,b = _joint_loss(*unpack(z),initial,cameras,targets,arcs,marks)
        return v,np.r_[g[free].ravel(),reduced.T @ s.ravel(),b.ravel()]

    z = np.zeros_like(r)
    z[:width] = (fitted-initial)[free].ravel()
    start = objective(z)[0]
    fit = minimize(objective,z,jac=True,method="L-BFGS-B",bounds=np.column_stack([-r,r]),
                   options=dict(maxiter=240,ftol=1.e-11,gtol=1.e-6))
    if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all() or fit.fun>start+1.e-6:
        raise ValueError("Invalid joint solution")
    curve,offsets,points = unpack(fit.x)
    stats = dict(converged=bool(fit.success),bound_hit=bool(np.any(np.abs(fit.x)>=r-1.e-6)),
                 objective_before=start,objective_after=float(fit.fun),
                 max_axis_update_px=float(np.max(abs(offsets))),
                 bone_before_px=_static_rms(cameras,bones,marks,np.zeros((2,2))),
                 bone_after_px=_static_rms(cameras,points,marks,offsets))
    return curve,np.vstack([offsets,np.zeros(2)]),stats


def _audit(cameras, before, after, holdout, branches, stats):
    cam = cameras[2]
    return dict(before=_curve_metrics(_curve_project(cam,before)[0],holdout),
                after=_curve_metrics(_curve_project(cam,after)[0],holdout),
                branches=[_branch(cameras,after,b) for b in branches],
                converged=stats["converged"],bound_hit=stats["bound_hit"])


def evaluate_curves(cams, lines, branches, delta=None, marks=None):
    """Return aggregate diagnostics. Pass delta only after a separate bone audit.

    Input polylines and roots/direction clicks are native detector xy.
    Both original and bone-only metrics compare triangulation to fixed-camera
    curve fitting. Joint metrics compare the bone-only result to a restricted
    simultaneous fit. No experimental model is promoted by this function.
    """
    if len(cams)!=3 or len(lines)!=3:
        raise ValueError("Need three views")
    cameras = [_curve_camera(c) for c in cams]
    lines = [np.asarray(line,dtype=float) for line in lines]
    arms = [np.asarray(b,dtype=float) for b in branches]
    if any(b.shape!=(3,2,2) or not np.isfinite(b).all() for b in arms):
        raise ValueError("Need three pairs of finite root and direction clicks")
    initial,fitted,stats = _curve_fit_pair(cameras[:2],lines[:2],35,True)
    result = dict(status="nominal_only",nominal=_audit(cameras,initial,fitted,lines[2],arms,stats),
                  bone_only=None,joint=None,camera_updated=False)
    result["nominal"]["endpoint_policy"] = "fixed_nominal_triangulation"
    if delta is None:
        return result
    delta = np.asarray(delta,dtype=float)
    marks = np.asarray(marks,dtype=float)
    if (delta.shape!=(3,2) or not np.isfinite(delta).all() or np.any(delta[2]!=0.)
            or marks.ndim!=3 or marks.shape[1:]!=(3,2) or not 4<=len(marks)<=6
            or not np.isfinite(marks).all() or np.any((marks<0.) | (marks>511.))):
        raise ValueError("Expected validated offsets and corresponding static landmarks")
    pair = [p-s for p,s in zip(lines[:2],delta[:2])]
    try:
        initial,fitted,stats = _curve_fit_pair(cameras[:2],pair,35,True)
        result["bone_only"] = _audit(cameras,initial,fitted,lines[2],
                                      [b-delta[:,None,:] for b in arms],stats)
        result["bone_only"]["endpoint_policy"] = "fixed_bone_triangulation"
        curve,update,info = _joint(cameras,pair,marks-delta,initial,fitted,bone_shift_basis(cams))
        result["joint"] = _audit(cameras,fitted,curve,lines[2],
                                  [b-(delta+update)[:,None,:] for b in arms],info)
        result["joint"].update(info)
        result["joint"]["endpoint_policy"] = "fixed_bone_triangulation"
        result["status"] = "experimental_joint"
    except (ValueError,np.linalg.LinAlgError):
        result["status"] = "invalid_candidate_geometry"
    return result
