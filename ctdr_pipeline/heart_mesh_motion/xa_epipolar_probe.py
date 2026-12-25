"""Diagnostic only. Look for a common signed epipolar residual on held tiles."""
import numpy as np

if __package__:
    from .xa_pose import _pose_rays


def support_probe(cams, points, seed=0, repeats=999, evaluation=None):
    """Fit a scalar residual mode. Refit inside each independent shuffle.

    The signed residual is only approximately constant under small detector
    shifts. This test neither solves for those shifts nor validates landmark
    identity. Shuffling within each split preserves both point distributions.
    """
    if len(cams) != 2 or len(points.shape) != 3 or points.shape[1:] != (2,2) or repeats < 1:
        raise ValueError("Expected two cameras and native pixel pairs")
    a, b = cams
    baseline = np.subtract(b["source"], a["source"])
    rng = np.random.default_rng(seed)
    fit = (points[:, 0]//64).sum(axis=1) % 2 == 0
    held = points[~fit]
    if evaluation is not None:
        # Keep the same first detector, exclude the original fitting tiles,
        # and do not re-estimate the offset on the repeat acquisition.
        held = evaluation[(evaluation[:,0]//64).sum(axis=1) % 2 == 1]
    result = dict(fit=int(fit.sum()), held=len(held), shuffles=repeats,
                  hits=None, null95=None, tail=None)
    if min(result["fit"], result["held"]) < 8:
        return result

    def residuals(t):
        x, dx = _pose_rays(a, t[:, 0])
        y, dy = _pose_rays(b, t[:, 1])
        # Row zero contains the true candidate pairing, the rest are shuffled.
        order = np.vstack([np.arange(len(t)), rng.random((repeats, len(t))).argsort(axis=1)])
        y = y[order]
        ga, gb = np.cross(y, baseline) @ dx.T, np.cross(baseline, x) @ dy.T
        den = np.sqrt((ga**2+gb**2).sum(axis=-1))
        if den.min() < 1e-10:
            raise ValueError("Invalid camera pair")
        return (np.cross(x, y) @ baseline)/den

    m = residuals(points[fit])
    h = residuals(held)
    # Choose a training peak only. Use smallest magnitude for ties.
    offsets = np.arange(-120, 121)
    offsets = offsets[np.argsort(np.abs(offsets), kind="stable")]
    counts = np.stack([(abs(m-o) <= 3.).sum(axis=1) for o in offsets], axis=1)
    centers = offsets[counts.argmax(axis=1)]
    if evaluation is not None:
        centers[:] = centers[0]
    hits = (abs(h-centers[:,None]) <= 3.).sum(axis=1)
    result.update(hits=int(hits[0]), null95=float(np.percentile(hits[1:], 95)),
                  tail=float((hits >= hits[0]).mean()))
    return result
