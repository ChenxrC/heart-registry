"""Common CT translation plus constrained lateral corrections in three XA views."""
import numpy as np

if __package__:
    from .xa_ct_project import _ct_render, _ct_score, _ct_band


def _joint_solve(views, fold, anchor=None):
    # A common translation preserves the original inter-camera baselines.
    # Small, individually penalized transverse shifts can change those baselines.
    seeds = [v["seeds"][fold] for v in views]
    seeds += [np.zeros(3), np.mean(seeds, axis=0)]

    def cost(i, common, delta):
        v = views[i]
        q = v["basis"] @ common
        q[:2] += delta
        model = _ct_band(_ct_render(v["samples"], v["focal"], q))
        measured = _ct_score(v["targets"][fold], model, v["masks"][fold])
        return measured - .08*float(delta@delta)/144.

    def overall(common):
        return np.mean([cost(i,common,np.zeros(2)) for i in range(3)])

    common = max(seeds, key=overall).copy() if anchor is None else seeds[anchor].copy()
    value = overall(common)
    for step in ((6.,3.,1.5,.75) if anchor is None else ()):
        for axis in range(3):
            base = common.copy()
            for sign in (-1,1):
                trial = base.copy()
                trial[axis] += sign*step
                score = overall(trial)
                if score > value:
                    common, value = trial, score
    offsets, scores = [], []
    for i, v in enumerate(views):
        # Use only this fold for both the discrete search and the regularizer.
        d = np.zeros(2)
        score = cost(i, common, d)
        for step in (() if i == anchor else (6.,3.,1.5,.75,.375)):
            for axis in range(2):
                for sign in (-1,1):
                    t = d.copy()
                    t[axis] += sign*step
                    if np.linalg.norm(t) > 12.:
                        continue
                    test = cost(i, common, t)
                    if test > score:
                        d, score = t, test
        offsets.append(d)
        q = v["basis"] @ common
        q[:2] += d
        final = _ct_band(_ct_render(v["samples"], v["focal"], q))
        scores.append([_ct_score(r, final, m) for r,m in zip(v["targets"],v["masks"])])
    return common, np.asarray(offsets), scores


def joint_ct(views, independent, anchor=None):
    if len(views) != 3 or len(independent) != 3:
        raise ValueError("Expected three views")
    if anchor is not None and not independent[anchor]["passed"]:
        raise ValueError("Unstable reference camera")
    base, residual, scores = _joint_solve(views, 0, anchor)
    other, alternate, _ = _joint_solve(views, 1, anchor)
    cameras, rows = [], []
    for v, ref, d, alt, (train, held) in zip(views, independent, residual, alternate, scores):
        cam = v["cam"]
        source = cam["source"] + base + d@v["basis"][:2]
        cameras.append(dict(cam, source=source.tolist()))
        diff = v["basis"] @ (base-other)
        lateral = float(np.linalg.norm(diff[:2]+d-alt))
        axial = float(abs(diff[2]))
        magnitude = float(np.linalg.norm(d))
        passed = (held >= .20 and held-ref["held_before"] >= .06 and train >= .20 and
                  lateral <= 2 and axial <= 10 and magnitude < 11.5)
        rows.append(dict(series=int(cam["series"]), train_after=train, held_after=held,
                         split_lateral_mm=lateral, split_axial_mm=axial,
                         residual_mm=magnitude, passed=bool(passed)))
    return dict(views=rows, background_pass=all(v["passed"] for v in rows)), cameras


def ct_repeat_check(ref, repeat, scale, offset):
    """Compare two CT poses with an independent same-angle image registration.

    Probe the center and four corners on planes at various depths in the repeat
    camera. A best-depth mismatch is an optimistic bound for this family of
    single-plane models. It is not a 3D positioning error.
    """
    p = np.array([[0.,0.],[-128.,-128.],[128.,-128.],[-128.,128.],[128.,128.]])
    direction = repeat["n"] + (p/repeat["f"]) @ np.array([repeat["u"], repeat["v"]])
    target = p*scale + offset
    def mismatch(depth):
        rays = np.subtract(repeat["source"],ref["source"]) + depth*direction
        q = (rays @ np.array([ref["u"],ref["v"]]).T)*ref["f"]/(rays @ ref["n"])[:,None]
        return float(np.sqrt(np.mean(np.sum((q-target)**2,axis=1))))
    return dict(iso_rms_px=mismatch(810.), best_plane_rms_px=min(map(mismatch, range(690,931,10))))
