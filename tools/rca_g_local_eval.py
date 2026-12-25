"""Single-source CTA deformation. Do not pass held labels into registrations."""

from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import rca_g_local_fit as fit
    import rca_g_local_arms as arms
    import rca_e_frozen_eval as frozen
    import rca_e_projection as proj
    import rca_g_branch_match as match
    import rca_g_tree_run as tree
finally:
    if __package__:
        sys.path.pop(0)

MODES = ("base", "shift", "rigid", "local")
MEASURED = (45, 57, 69)


def avg(x):
    return round(float(np.mean(x)), 4)


def score(q, obs):
    d = frozen._scores(q, obs)[0]
    if d["mean_px"] is None:
        raise ValueError("Entire curve outside field")
    return d


def single(paths, project, obs, policy, modes):
    """The sole input from the held pair is one observed centreline."""
    domain = {"measured": MEASURED, "fixed": [57], "dense": tuple(range(45, 70))}[
        policy
    ]
    phase = min(
        domain, key=lambda p: (score(project(paths[p]), obs)["mean_px"], abs(p - 57), p)
    )
    x = paths[phase]
    outputs = {"base": (x, dict(status="baseline", converged=True, at_bound=False))}
    for m in modes:
        if m != "base":
            outputs[m] = fit.fit(x, project, obs, m)
    return phase, outputs


def sample(x, n=32):
    f = np.arange(n)[:, None] / n
    q = (x[:-1, None] + np.diff(x, axis=0)[:, None] * f).reshape(-1, 3)
    return np.vstack([q, x[-1]])


def root_test(x, y, fn, points, v):
    """Map source clicks via the trunk, with and without refreshing the index."""
    ref = fn(sample(x))[v]
    q = fn(sample(y))
    src, held = q[v], q[1 - v]

    def errors(line):
        ids = cKDTree(line).query(points[:, v])[1]
        return np.linalg.norm(held[ids] - points[:, 1 - v], axis=1).round(4).tolist()

    return dict(
        cross_px=errors(src),
        fixed_px=errors(ref),
        nearest_px=cKDTree(held).query(points[:, 1 - v])[0].round(4).tolist(),
    )


def sections(x, y, project, obs):
    # Fixed equal-arc intervals of the *initial* CTA, one-way and uncropped.
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    at = (np.arange(600) + 0.5) * s[-1] / 600
    pts = project(np.stack([np.interp(at, s, col) for col in y.T], axis=1))
    target = cKDTree(np.vstack([proj.dense(q, 0.65) for q in obs]))
    return target.query(pts)[0].reshape(3, -1).mean(axis=1).round(4).tolist()


def daughters(candidates, phase, x, y):
    out = []
    for arm in candidates:
        if phase not in arm["paths"]:
            continue
        side = arm["paths"][phase]
        j = int(np.argmin(np.linalg.norm(x - side[0], axis=1)))
        moved = arms.transport(x, y, side, j)
        out.append(dict(name=arm["name"], primary=arm["primary"], paths={phase: moved}))
    return out


def forks(candidates, phase, fn, measurements, source):
    # Bind the choice to the source view only. The held observation is used
    # solely by the held scoring fields in the reviewed match routine.
    result = {}
    for tag in ("primary", "expanded"):
        subset = [a for a in candidates if a["primary"] or tag == "expanded"]
        rep = tree.compare(subset, fn, measurements, phase)
        cross = [r["cross"][match.CROSS[source]] for r in rep["slots"].values()]
        result[tag] = dict(
            candidates=len(subset),
            source=sum(item["source_pass"] for item in cross),
            unique=sum(item["unique_pass"] for item in cross),
            passed=[item["chosen"] if item["unique_pass"] else None for item in cross],
        )
    return result


def evaluate(x, y, fn, obs, points, view, info):
    v = 1 - view
    q = fn(y)
    src = score(q[view], obs[view])
    held = score(q[v], obs[v])
    return dict(
        source_px=src["mean_px"],
        held_px=held["mean_px"],
        p95_px=held["p95_px"],
        coverage=held["in_preview_fraction"],
        segments_px=sections(x, y, lambda p: fn(p)[v], obs[v]),
        **root_test(x, y, fn, points, view),
        qc=dict(
            status=info["status"],
            at_bound=bool(info["at_bound"]),
            converged=bool(info["converged"]),
            **{k: round(v, 5) for k, v in arms.geometry(x, y).items()},
        ),
    )


def group(rows, modes):
    out = {}
    for m in modes:
        vals = [r["modes"][m] for r in rows]

        def values(key):
            return [t[key] for t in vals]

        diff = np.array(values("held_px")) - np.array(
            [r["modes"]["base"]["held_px"] for r in rows]
        )
        quality = values("qc")

        def highest(k):
            return max(abs(t[k]) for t in quality)

        summary = dict(
            **{
                k: avg(values(k))
                for k in (
                    "source_px",
                    "held_px",
                    "p95_px",
                    "cross_px",
                    "fixed_px",
                    "nearest_px",
                )
            },
            min_coverage=min(values("coverage")),
            improved=int((diff < -1.0e-4).sum()),
            worse=int((diff > 1.0e-4).sum()),
            segments_px=np.mean(values("segments_px"), 0).round(4).tolist(),
            avg_nonrigid_rms_mm=avg([t["nonrigid_rms_mm"] for t in quality]),
            peak={
                key: highest(key)
                for key in (
                    "max_mm",
                    "length_change_pct",
                    "strain_p95_pct",
                    "strain_max_pct",
                    "max_tangent_deg",
                )
            },
            failed=sum(not t["converged"] for t in quality),
            bounds=sum(t["at_bound"] for t in quality),
        )
        if "forks" in vals[0]:
            summary["forks"] = {
                tag: {
                    k: sum(r["forks"][tag][k] for r in vals)
                    for k in ("source", "unique")
                }
                for tag in ("primary", "expanded")
            }
        out[m] = summary
    return out
