"""Seeded synthetic accuracy benchmark. No XA frames or landmarks are used."""
import numpy as np

from .xa_pose import fit_pose, POSE_EDGES, _project_pair, _pose_rays


def simulated_points(cams, offsets, world):
    projections = []
    for c, d in zip(cams, offsets):
        w = world - c["source"]
        q = w @ np.array([c["u"], c["v"]]).T
        projections.append(255.5 + d + c["f"]*q/(w @ c["n"])[:, None])
    return np.stack(projections, axis=1)


def simulate_pose(cams, seed, count, noise=.5, contamination=.10):
    """Use disjoint objects for each detector pair and an unseen target."""
    if count < 1 or not 0 <= contamination < 1 or noise < 0:
        raise ValueError("Invalid simulation")
    rng = np.random.default_rng(seed)
    delta = np.array([[0., 0.], [13., -18.], [-37., 21.]])
    edges = {}
    for k in POSE_EDGES:
        pts = simulated_points(cams, delta, rng.uniform(-35, 35, (8*count, 3)))[:, k, :]
        p = pts[(abs(pts-255.5) < 190).all(axis=(1, 2))][:count].copy()
        if len(p) != count:
            raise ValueError("Simulation has insufficient field of view")
        p += rng.normal(0, noise, p.shape)
        n_bad = int(count*contamination)
        p[:n_bad, 1] = rng.uniform(70, 440, (n_bad, 2))
        edges[k] = p
    report, x = fit_pose(cams, edges)
    if x is None:
        return dict(status=report["status"])
    world = rng.uniform(-20, 20, (12, 3))
    target = simulated_points(cams, delta, world)

    def median_error(offsets):
        return float(np.median([np.linalg.norm(_project_pair(cams, p-offsets)[0]) for p in target]))

    def median_3d(offsets):
        a, b = cams[:2]
        base = np.subtract(b["source"], a["source"])
        errors = []
        for xyz, xy in zip(world, target-offsets):
            p, q = [_pose_rays(c, pair)[0] for c, pair in zip((a,b), xy)]
            u, v = np.linalg.lstsq(np.column_stack([p, -q]), base, rcond=None)[0]
            midpoint = .5*(a["source"] + u*p + b["source"] + v*q)
            errors.append(np.linalg.norm(midpoint-xyz))
        return float(np.median(errors))

    return dict(status=report["status"], condition=report["condition"],
                worst_offset_error_px=float(np.linalg.norm(x-delta, axis=1).max()),
                before_3d_mm=median_3d(0), after_3d_mm=median_3d(x),
                target_before_px=median_error(0), target_after_px=median_error(x))


def pose_benchmark(cams, trials=30):
    rows = []
    for n in [24, 48, 96]:
        runs = [simulate_pose(cams, 20261100+i, n) for i in range(trials)]
        passed = [r for r in runs if "condition" in r]
        row = dict(per_pair=n, trials=trials, passed=len(passed))

        def percentile(key, q=50):
            return float(np.percentile([r[key] for r in passed], q)) if passed else None

        row.update(worst_offset_median_px=percentile("worst_offset_error_px"),
                   worst_offset_p95_px=percentile("worst_offset_error_px", 95),
                   condition=percentile("condition"),
                   before_3d_mm=percentile("before_3d_mm"), after_3d_mm=percentile("after_3d_mm"),
                   after_3d_p95_mm=percentile("after_3d_mm", 95),
                   before_px=percentile("target_before_px"), after_px=percentile("target_after_px"))
        rows.append(row)
    return rows
