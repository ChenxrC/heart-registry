"""CTA-only wide capture range refinement, with no access to XA or projection fits."""

import numpy as np
from scipy import ndimage as nd
import rca_validation_ct as ct
import rca_tube_probe as tube
from rca_e_phase import metrics


def chain(evidence, step=0.5):
    """Quadratic transverse strain and bounded drift on transported normal planes."""
    n, m, w = evidence.shape
    if (
        not n
        or not np.isfinite(step)
        or step <= 0
        or m != w
        or m % 2 != 1
        or not np.isfinite(evidence).all()
    ):
        raise ValueError("Invalid search field")
    mid = m // 2
    a = (np.arange(m) - mid) * step
    loss = 0.006 * (a[:, None] ** 2 + a[None, :] ** 2) - evidence.astype(np.float32)
    parents = []
    cost = loss[0]
    for x in loss[1:]:
        best = np.full_like(cost, np.inf)
        parent = np.zeros_like(cost, dtype=int)
        # Separable minimum with original flattened parent indices.
        back = np.arange(m * m).reshape(m, m)
        for dim in (0, 1):
            best[:] = np.inf
            parent[:] = -1
            for r in range(-2, 3):
                before = slice(max(0, -r), min(m, m - r))
                after = slice(max(0, r), min(m, m + r))
                src = (before, slice(None)) if dim == 0 else (slice(None), before)
                dst = (after, slice(None)) if dim == 0 else (slice(None), after)
                new = cost[src] + 0.95 * (r * step) ** 2
                better = new < best[dst]
                np.copyto(best[dst], new, where=better)
                np.copyto(parent[dst], back[src], where=better)
            back = parent.copy()
            cost = best.copy()
        parents.append(back.ravel())
        cost += x
    p = [int(cost.argmin())]
    for parent in reversed(parents):
        p.append(int(parent[p[-1]]))
    return a[np.stack(np.unravel_index(p[::-1], (m, m)), axis=1)]


def refine(vol, pitch, reference, raw):
    # Anchor displacements to 57% planes, including through low-contrast gaps.
    u, v = tube.bases(reference)
    axis = np.arange(-20, 21) * 0.5
    grid = (
        reference[:, None, None, :]
        + axis[None, :, None, None] * u[:, None, None, :]
        + axis[None, None, :, None] * v[:, None, None, :]
    )
    hu = nd.map_coordinates(
        vol, (grid / pitch).transpose(3, 0, 1, 2), order=1, cval=-1024
    ).astype(float)
    core = nd.gaussian_filter(hu.clip(-100, 800), (0.55, 1.0, 1.0))
    surround = nd.gaussian_filter(hu.clip(-100, 800), (0.55, 5.0, 5.0))

    def positive(x):
        return x.clip(0, 1)

    strength = 0.60 * positive((core - 100) / 480.0) + 0.80 * positive(
        (core - surround - 25) / 280.0
    )
    prior = np.stack([np.sum((raw - reference) * a, axis=1) for a in (u, v)], axis=1)
    delta = (axis[None, :, None] - prior[:, 0, None, None]) ** 2 + (
        axis[None, None, :] - prior[:, 1, None, None]
    ) ** 2
    d = chain(strength - 0.002 * delta)
    d = nd.gaussian_filter1d(d, 1.65, axis=0, mode="nearest")
    q = reference + u * d[:, 0, None] + v * d[:, 1, None]
    return q


def evaluate(s):
    if "evaluated" in s:
        raise ValueError("CTA already evaluated")
    old = s["private"]["line_zyx_mm"]
    points = {57: old[57]}
    output = {}
    for k in (45, 69):
        q = refine(s["vol"][k], s["pitch"], old[57], old[k])
        points[k] = q
        result = metrics(s["vol"][k], q, s["pitch"])
        result.update(
            length_mm=round(float(ct._arc(q)[-1]), 3),
            signal_fraction=round(float(result["core_above_150"] / len(q)), 5),
            motion_p95_mm=round(
                float(np.percentile(ct._distance(q, points[57]), 95)), 3
            ),
            update_p95_mm=round(float(np.percentile(ct._distance(q, old[k]), 95)), 3),
        )
        output[k] = result
    curves, midpoint, geometry = ct._grid(points, s["private"]["origin_zyx_mm"])
    s.update(
        alternative=curves,
        comparison=dict(phases=output, midpoint=midpoint, geometry=geometry),
    )
    print("Independent CTA refinement", s["comparison"], flush=True)
    from rca_g_analysis import cpr

    if not s.get("pose_run"):
        cpr(dict(s, private={"line_zyx_mm": points}), prefix="adjusted")
