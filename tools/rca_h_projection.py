"""Exploratory H registration with two asynchronous sequences and a sealed third.

The shared rigid pose maps CTA LPS millimetres to the nominal XA frame.
Only the within-sequence motion models differ. Their translations are
restricted to the detector plane. Without independent timing, searching a
held image for the closest training state is explicitly a conditional score.
All geometry and trajectories in this module are for in-memory use only.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from . import rca_e_projection as proj, rca_g_local_fit as geo, rca_g_4d_drr as drr
else:
    import rca_e_projection as proj
    import rca_g_local_fit as geo
    import rca_g_4d_drr as drr

VIEWS = (1, 2)
PHASES = (70, 78, 86)
MIN_QUALITY = 0.2
MIN_PREVIEW_LENGTH = 30.0


def _preview(p):
    return (p - 61.5) * (240.0 / 388.0) - 0.5


def _cam(cam):
    # Accept only nominal geometry. Per-view corrections are not transferable.
    if "fixed_detector_xy" in cam:
        raise ValueError("Provide unadjusted cameras")
    a, b = (np.asarray(cam[k], float).copy() for k in ("angles", "pitch"))
    sid, sod = float(cam["sid"]), float(cam["sod"])
    if (
        a.shape != (2,)
        or b.shape != (2,)
        or not np.all(np.isfinite(np.r_[a, b, sid, sod]))
        or not sid > sod > 0
        or b.min() <= 0
    ):
        raise ValueError("Invalid nominal camera")
    return dict(angles=a, pitch=b, sid=sid, sod=sod)


def _basis(cam):
    a, b = np.deg2rad(cam["angles"])
    return np.array(
        [
            [np.cos(a), np.sin(a) * np.cos(b), -np.sin(a) * np.sin(b)],
            [0.0, -np.sin(b), -np.cos(b)],
        ]
    )


def _length(path):
    return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()


def _observations(xa):
    paths = xa["paths"]
    quality = np.asarray(xa["quality"], float)
    if (
        quality.shape != (len(paths),)
        or not np.isfinite(quality).all()
        or np.any((quality < 0) | (quality > 1))
    ):
        raise ValueError("One quality in [0,1] per frame required")
    visible = {}
    for i, path in enumerate(paths):
        if path is None or quality[i] < MIN_QUALITY:
            continue
        p = np.asarray(path, float)
        if p.size == 0:
            continue
        if (
            p.ndim != 2
            or p.shape[1] != 2
            or not np.all(np.isfinite(p))
            or p.min() < -0.5
            or p.max() > 239.5
        ):
            raise ValueError("Expected 240 preview XY")
        if _length(p) >= MIN_PREVIEW_LENGTH:
            visible[i] = proj.native(p)
    return visible, quality


def _uniform(p, n=72):
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0.0, arc[-1], n)
    return np.stack([np.interp(t, arc, c) for c in p.T], axis=1)


def _reference(obs, weights):
    # An actual observed medoid avoids creating a centreline between branches.
    lines = np.stack([_uniform(p) for p in obs.values()])
    distances = np.linalg.norm(lines[:, None] - lines[None, :], axis=-1).mean(axis=-1)
    return lines[np.argmin(distances @ weights[list(obs)])]


def _rigid(x, cams, targets):
    """Initialize from centroids then jointly optimize unordered contours."""

    def evaluate(z):
        y = Rotation.from_rotvec(z[3:]).apply(x) + z[:3]
        return [proj.project(y, cams[k]) for k in VIEWS]

    def cost(z, initial):
        out = []
        for pred, obs in zip(evaluate(z), targets, strict=True):
            if initial:
                # Weak ordering for initialization only. Not homologous points.
                out.append((_uniform(pred) - obs).ravel())
            else:
                out.extend(
                    [
                        proj.soft_nearest(pred, obs).ravel(),
                        proj.soft_nearest(obs, pred).ravel(),
                    ]
                )
        return np.concatenate(out + [z[:3] * 0.65, z[3:] * 95])

    jac = []
    offsets = []
    for k, target in zip(VIEWS, targets, strict=True):
        p, j = geo._projection(lambda y: proj.project(y, cams[k]), x)
        jac.append(j.mean(0))
        offsets.append(target.mean(0) - p.mean(0))
    guess = np.linalg.lstsq(
        np.vstack(jac + [0.5 * np.eye(3)]),
        np.r_[np.concatenate(offsets), np.zeros(3)],
        rcond=None,
    )[0]
    lim = np.r_[85.0, 85.0, 90.0, 0.45, 0.45, 0.45]
    g = np.clip(np.r_[guess, np.zeros(3)], -0.95 * lim, 0.95 * lim)

    def solve(seed, initial=False):
        return least_squares(
            cost,
            seed,
            args=(initial,),
            bounds=(-lim, lim),
            loss="soft_l1",
            f_scale=12.0 if initial else 8.0,
            max_nfev=100,
            ftol=1e-6,
        )

    result = min(
        (solve(seed) for seed in [solve(g, True).x, g, np.zeros(6)]),
        key=lambda r: r.cost,
    )
    z = result.x
    return (
        Rotation.from_rotvec(z[3:]),
        z[:3],
        dict(
            converged=bool(result.success), at_bound=bool(np.any(abs(z) > 0.98 * lim))
        ),
    )


def _world_curves(curves):
    if set(curves) != set(PHASES):
        raise ValueError("Provide the aligned 70, 78 and 86 percent curves")
    curves = np.stack([np.asarray(curves[k], float) for k in PHASES])
    if (
        curves.ndim != 3
        or curves.shape[2] != 3
        or curves.shape[1] < 3
        or not np.isfinite(curves).all()
        or _length(curves[1]) < 5
        or np.max(np.linalg.norm(curves, axis=-1)) > 250
    ):
        raise ValueError("Expected corresponding centred CTA curves in LPS mm")
    # Resample all phases on the same reference material indices.
    ds = np.linalg.norm(np.diff(curves[1], axis=0), axis=1)
    keep = np.r_[True, ds > 1e-6]
    s = np.r_[0.0, ds.cumsum()][keep]
    grid = np.linspace(0, s[-1], 72)
    return np.array(
        [np.array([np.interp(grid, s, c) for c in p[keep].T]).T for p in curves]
    )


def _solve_motion(shape, cam, obs, quality, probs):
    # z[0] is a shape coordinate on the measured CTA arc, not ECG phase.
    # z[1:3] are translations (mm) along the detector X and Y axes.
    basis = _basis(cam)

    def fn(x):
        return proj.project(x, cam)

    ref = shape(0.0)
    visible = fn(ref)
    keys = np.array(list(obs))
    times = len(keys)
    confidence = quality[keys]
    terms = [geo._image_loss(visible, [obs[i]]) for i in keys]
    use_drr = probs is not None
    images = [None] * times
    if use_drr:
        if np.shape(probs) != (len(quality), 240, 240):
            raise ValueError("Expected a probability image per XA frame")
        # The reused calibrated Gaussian integrator supports 25 mm depth excursion.
        if np.max(np.linalg.norm(shape([-1.0, 1.0]) - ref, axis=-1)) <= 20:
            for j, i in enumerate(keys):
                try:
                    images[j] = drr.build(ref, lambda y: [fn(y)], 0, probs[i], obs[i])
                except ValueError as error:
                    if str(error) != "No XA contrast on the observed trunk":
                        raise
    edges = np.diff(np.eye(times), axis=0)
    adjacent = np.diff(keys) == 1
    velocity = edges[adjacent]
    acceleration = np.diff(edges, axis=0)[adjacent[1:] & adjacent[:-1]]
    # Fixed regularizers in nominal XA frame units. No smoothing across dropout.
    smooth = (
        (np.eye(times), np.array([1.8, 7.0, 7.0])),
        (velocity, np.array([2.5, 6.0, 6.0])),
        (acceleration, np.array([2.0, 5.0, 5.0])),
    )

    def objective(z):
        state = z.reshape(-1, 3)
        world = shape(state[:, 0]) + (state[:, 1:] @ basis)[:, None, :]
        deriv = shape(state[:, 0], 1)
        grad = np.zeros_like(state)
        loss = 0.0
        for j, (x, term, image) in enumerate(zip(world, terms, images, strict=True)):
            p, jac = geo._projection(fn, x)
            value, gp = term(p)
            gx = np.einsum("ij,ijk->ik", gp, jac)
            if image is not None:
                score, back = image(x)
                value += 0.65 * score
                gx += 0.65 * back
            grad[j] = confidence[j] * np.r_[np.sum(gx * deriv[j]), basis @ gx.sum(0)]
            loss += confidence[j] * value
        for op, scale in smooth:
            r = op @ state / scale
            loss += 0.5 * np.sum(r * r)
            grad += op.T @ (r / scale)
        return loss, grad.ravel()

    init = np.zeros((times, 3))
    for j, term in enumerate(terms):
        init[j, 0] = min((0.0, -1.0, 1.0), key=lambda t: term(fn(shape(t)))[0])
    result = minimize(
        objective,
        init.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-1.0, 1.0), (-7.0, 7.0), (-7.0, 7.0)] * times,
        options={"ftol": 2e-7, "maxiter": 70},
    )
    states = result.x.reshape(-1, 3)
    if not np.isfinite(states).all():
        raise ValueError("Nonfinite motion solution")
    # These are model smoothness diagnostics, not 3-D errors against ground truth.
    worlds = shape(states[:, 0]) + (states[:, 1:] @ basis)[:, None, :]

    def rms_p95(operator):
        if not len(operator):
            return None
        delta = np.einsum("ij,jnd->ind", operator, worlds)
        rms = np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=-1))
        return round(float(np.percentile(rms, 95)), 4)

    diagnostic = dict(
        converged=bool(result.success),
        drr_frames=sum(s is not None for s in images),
        shape_boundary_frames=int(np.sum(abs(states[:, 0]) > 0.995)),
        translation_boundary_frames=int(
            np.sum(np.max(abs(states[:, 1:]), axis=1) > 6.96)
        ),
        adjacent_pairs=int(adjacent.sum()),
        adjacent_triplets=len(acceleration),
        model_step_rms_p95_mm=rms_p95(velocity),
        model_second_difference_rms_p95_mm=rms_p95(acceleration),
    )
    return keys, states, diagnostic


def _line(xy):
    points = proj.dense(xy, 0.65)
    inside = proj.visible(points)
    pts = points[inside]
    return pts, cKDTree(pts) if len(pts) else None, float(inside.mean())


def _measure(model, target):
    p, a, fraction = model
    q, b, _ = target
    if a is None or b is None:
        return None
    forward = b.query(p)[0]
    reverse = a.query(q)[0]
    return np.array(
        [
            0.5 * (forward.mean() + reverse.mean()),
            forward.mean(),
            reverse.mean(),
            fraction,
        ]
    )


def _aggregate(values, frames):
    a = [x for x in values if x is not None]
    n = len(a)

    def value(x):
        return round(float(x), 4)

    return dict(
        n=n,
        failed=frames - n,
        coverage=value(n / frames) if frames else 0.0,
        mean_px=value(np.mean([x[0] for x in a])) if n else None,
        median_px=value(np.median([x[0] for x in a])) if n else None,
        p95_px=value(np.percentile([x[0] for x in a], 95)) if n else None,
        ct_to_xa_px=value(np.mean([x[1] for x in a])) if n else None,
        xa_to_ct_px=value(np.mean([x[2] for x in a])) if n else None,
        visible_fraction=value(np.mean([x[3] for x in a])) if n else None,
        low_visibility_frames=sum(int(x[3] < 0.5) for x in a),
    )


def _summarize(static, dynamic, frames, name):
    # Same-frame comparison disallows dropping dynamic failures for a gain.
    joint = [
        (a, b)
        for a, b in zip(static, dynamic, strict=True)
        if a is not None and b is not None
    ]
    diff = [float(b[0] - a[0]) for a, b in joint]
    return dict(
        frames=frames,
        usable=len(static),
        excluded=frames - len(static),
        static=_aggregate(static, frames),
        **{name: _aggregate(dynamic, frames)},
        paired_n=len(joint),
        paired_delta_px=round(float(np.mean(diff)), 4) if diff else None,
        worse_frames=sum(d > 0 for d in diff),
        degraded=bool(not diff or len(diff) < len(static) or np.mean(diff) > 0.0),
    )


class Fitted:
    def __init__(self, cams, shape):
        self._cams = cams
        self._shape = shape
        self._states = {}
        self._frames = {}
        self.summary = {}

    def _at(self, view, index):
        # Linear interpolation is bounded, including across missing-frame gaps.
        # Only adjacent observed intervals are ever used for held-view scoring.
        if view not in VIEWS or not 0 <= index < self._frames[view]:
            raise IndexError("Expected an in-range, zero-based S1/S2 frame")
        keys, states = self._states[view]
        z = np.array([np.interp(index, keys, v) for v in states.T])
        return self._shape(z[0]) + z[1:] @ _basis(self._cams[view])

    def project(self, view, frame_index):
        """240 preview XY. Missing frames are interpolated or clamped, never scored."""
        return _preview(proj.project(self._at(view, frame_index), self._cams[view]))

    def static(self, view):
        return _preview(proj.project(self._shape(0.0), self._cams[view]))

    def observed(self, view, frame_index):
        return bool(frame_index in self._states[view][0])

    def _predictions(self, cam):
        for view in VIEWS:
            indices = self._states[view][0]
            for i in indices:
                yield proj.project(self._at(view, i), cam)
                if i + 1 in indices:
                    yield proj.project(self._at(view, i + 0.5), cam)


def fit(curves, cams, xa):
    """Fit a shared pose and independent motions using only S1 and S2.

    Returns a Fitted object. The summary contains aggregate metrics only.
    A pose on its bound or a degraded dynamic estimate remains available
    for diagnostics and is explicitly flagged rather than silently dropped.
    """
    if set(cams) != set(VIEWS) or set(xa) != set(VIEWS):
        raise ValueError("Fit requires S1 and S2 only")
    cams = {k: _cam(cams[k]) for k in VIEWS}
    if np.allclose(cams[1]["angles"], cams[2]["angles"]):
        raise ValueError("Distinct cameras required")
    obs = {k: _observations(xa[k]) for k in VIEWS}
    if min(len(obs[k][0]) for k in VIEWS) < 2:
        raise ValueError("At least two usable frames per fitted view required")
    lines = _world_curves(curves)
    targets = [_reference(*obs[k]) for k in VIEWS]
    rot, shift, pose = _rigid(lines[1], cams, targets)
    shape = PchipInterpolator(
        [-1.0, 0.0, 1.0],
        np.stack([rot.apply(p) + shift for p in lines]),
        extrapolate=False,
    )
    fitted = Fitted(cams, shape)
    views = {}
    pooled_static = []
    pooled_dynamic = []
    frames = 0
    flags = []
    if pose["at_bound"]:
        flags.append("pose_at_bound")
    if not pose["converged"]:
        flags.append("pose_solver_not_converged")
    for k in VIEWS:
        observed, quality = obs[k]
        fitted._frames[k] = len(quality)
        keys, states, details = _solve_motion(
            shape, cams[k], observed, quality, xa[k].get("probs")
        )
        fitted._states[k] = (keys, states)
        ref = _line(proj.project(shape(0.0), cams[k]))
        static, dynamic = [], []
        for i, path in observed.items():
            measured = _line(path)
            static.append(_measure(ref, measured))
            dynamic.append(
                _measure(_line(proj.project(fitted._at(k, i), cams[k])), measured)
            )
        report = _summarize(static, dynamic, len(quality), "dynamic")
        report.update(details)
        if report["degraded"]:
            flags.append(f"S{k}_dynamic_degraded")
        if report["dynamic"]["low_visibility_frames"]:
            flags.append(f"S{k}_low_visibility")
        if details["translation_boundary_frames"] or details["shape_boundary_frames"]:
            flags.append(f"S{k}_motion_at_bound")
        if not details["converged"]:
            flags.append(f"S{k}_motion_solver_not_converged")
        if not details["adjacent_pairs"]:
            flags.append(f"S{k}_no_adjacent_frames")
        views[str(k)] = report
        frames += len(quality)
        pooled_static.extend(static)
        pooled_dynamic.extend(dynamic)
    fitted.summary = dict(
        views=views,
        pooled=_summarize(pooled_static, pooled_dynamic, frames, "dynamic"),
        pose=pose,
        flags=flags,
        drr_frames=sum(v["drr_frames"] for v in views.values()),
        phase_reference_pct=78,
        shape_range_pct=[70, 86],
        min_quality=MIN_QUALITY,
        min_preview_length=MIN_PREVIEW_LENGTH,
        units="native_512_px",
        p95_definition="95th percentile of frame symmetric mean distances",
        model="shared rigid pose, CTA shape PCHIP plus in-plane translation per asynchronous view",
        temporal="adjacent frames only; no ECG, no cross-view time labels",
        drr="instantaneous vessel Gaussian projection for valid confidence maps",
        limitations=[
            "training_residuals",
            "unverified_branch_identity",
            "unknown_depth_and_table_shift",
            "shape_coordinate_is_not_ECG_phase",
            "not_full_CT_DRR",
        ],
    )
    return fitted


def _held_camera(fitted, cam3):
    cam = _cam(cam3)
    if any(np.allclose(cam["angles"], c["angles"]) for c in fitted._cams.values()):
        raise ValueError("Held view must use a new direction")
    return cam


def _candidates(fitted, cam):
    return [(p, _line(p)) for p in fitted._predictions(cam)]


def _best(candidates, measured):
    evaluated = [(p, _measure(model, measured)) for p, model in candidates]
    # No invisible prediction earns a zero residual. Each selected state
    # may be different, so the resulting bound has no temporal interpretation.
    return min(
        ((p, v) for p, v in evaluated if v is not None),
        key=lambda pair: pair[1][0],
        default=(None, None),
    )


def held_preview(fitted, cam3, path):
    """Fixed 78% projection and a conditional nearest-state overlay, in preview XY."""
    cam = _held_camera(fitted, cam3)
    static = _preview(proj.project(fitted._shape(0.0), cam))
    obs, _ = _observations(dict(paths=[path], quality=[1.0]))
    if not obs:
        return static, None
    p, _ = _best(_candidates(fitted, cam), _line(obs[0]))
    return static, None if p is None else _preview(p)


def score(fitted, cam3, xa3):
    """No S3 alignment, recentering, calibration or model updates.

    The conditional score searches all admitted training states from both
    asynchronous sequences plus the midpoint of each adjacent pair. It is
    a shape search using S3 contours, never a blind dynamic prediction.
    """
    cam = _held_camera(fitted, cam3)
    obs, quality = _observations(xa3)
    base = _line(proj.project(fitted._shape(0.0), cam))
    candidates = _candidates(fitted, cam)
    static, conditional = [], []
    for path in obs.values():
        measured = _line(path)
        static.append(_measure(base, measured))
        conditional.append(_best(candidates, measured)[1])
    report = _summarize(static, conditional, len(quality), "conditional")
    report.update(
        view=3,
        units="native_512_px",
        candidate_states=len(candidates),
        visible_states=sum(candidate[1][1] is not None for candidate in candidates),
        nominal_geometry_only=True,
        static_visible_fraction=round(base[2], 4),
        used_for_fit=False,
        conditional_uses_held_contour=True,
        blind_dynamic=False,
        caveats=[
            "no_ECG",
            "unverified_branch_identity",
            "unknown_table_shift",
            "conditional_minimum_over_training_states",
            "conditional_frames_unordered",
        ],
    )
    return report
