"""Quantify disagreement with the G 57% CTA under the archived two-view geometry.

Only reads local display products and XA QC. No camera, point, or trajectory is
exported. Distances are in the centered 57% CTA frame before the fixed global
pose, which is absorbed into the two projection matrices.

For every sample of the first 2D trace, intersect its epipolar line with ALL
segments of the other 2D trace. Among finite intersections in front of both
cameras, retain only the smallest 3D point-to-reference-polyline distance.
Aggregate one vote per matched source sample, in each direction separately.
Missing intersections are counted, never imputed as zero. Report n and valid.

These are optimistic, conditional distances for *exact* 2D intersections.
There is no order, anatomy, smoothness or correspondence constraint. Missing
portions, trace errors, small angles, timing and calibration affect the result.
It is neither a motion measurement nor a 3D accuracy estimate or a lower bound
for a fit allowing image noise. Self-projection checks the calculation only.
"""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .rca_e_projection import native
    from .rca_g_cine_geometry import load_geometry
else:
    from rca_e_projection import native
    from rca_g_cine_geometry import load_geometry


PAIRS = ((9, 14), (10, 15), (10, 16), (13, 20))


def projection_matrix(xyz, xy):
    """Recover the viewer's fixed mapping using its model, never XA traces."""
    x = np.asarray(xyz, float).reshape(-1, 3)
    y = np.asarray(xy, float).reshape(-1, 2)
    u = np.column_stack([x, np.ones(len(x))])
    z = np.zeros_like(u)
    # Scale so the depth at the reference centroid (0, 0, 0) is +1.
    lhs = np.block([[u, z, -y[:, :1] * x], [z, u, -y[:, 1:] * x]])
    coef, _, rank, _ = np.linalg.lstsq(lhs, y.T.ravel(), rcond=None)
    if rank != 11:
        raise ValueError("Insufficient 3D variation to recover the viewer projection")
    return np.r_[coef, 1.0].reshape(3, 4)


def project(p, xyz):
    h = xyz @ p[:, :3].T + p[:, 3]
    if not np.isfinite(h).all() or np.any(h[..., 2] <= 0):
        raise ValueError("Invalid camera depth")
    return h[..., :2] / h[..., 2:]


def rays(p, xy):
    # Do not normalize these rays before interpolating along image segments.
    inv = np.linalg.inv(p[:, :3])
    center = -inv @ p[:, 3]
    directions = np.column_stack([xy, np.ones(len(xy))]) @ inv.T
    return center, directions


def nearest(points, line):
    edges = np.diff(line, axis=0)
    squared = np.sum(edges**2, axis=1)
    if np.any(squared < 1.0e-12):
        raise ValueError("Degenerate reference edge")
    delta = points[:, None] - line[:-1]
    t = np.einsum("ijk,jk->ij", delta, edges) / squared
    delta -= np.clip(t, 0, 1)[..., None] * edges
    return np.linalg.norm(delta, axis=2).min(axis=1)


def direction(pa, pb, xa, xb, reference):
    a, u = rays(pa, xa)
    b, v = rays(pb, xb)
    baseline = b - a
    normals = np.cross(u, baseline)
    scale = np.linalg.norm(normals, axis=1)
    if np.any(scale < 1.0e-10):
        raise ValueError("Source trace crosses epipole")
    signed = (normals / scale[:, None]) @ v.T
    left, right = signed[:, :-1], signed[:, 1:]
    # Coplanar segments and parallel rays do not determine unique points.
    i, j = np.nonzero((left * right <= 0) & (abs(left - right) > 1.0e-10))
    t = (left[i, j] / (left[i, j] - right[i, j]))[:, None]
    target = v[j] + t * (v[j + 1] - v[j])
    cross = np.cross(u[i], target)
    den = np.sum(cross**2, axis=1)
    limit = 1.0e-12 * np.sum(u[i] ** 2, axis=1) * np.sum(target**2, axis=1)
    good = den > limit
    i, j, t, target, cross, den = (k[good] for k in (i, j, t, target, cross, den))
    da = np.sum(np.cross(baseline, target) * cross, axis=1) / den
    db = np.sum(np.cross(baseline, u[i]) * cross, axis=1) / den
    front = (da > 0) & (db > 0) & np.isfinite(da) & np.isfinite(db)
    points = (a + da[:, None] * u[i])[front]
    np.testing.assert_allclose(
        points, (b + db[:, None] * target)[front], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(project(pa, points), xa[i[front]], atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        project(pb, points), (xb[j] + t * (xb[j + 1] - xb[j]))[front], atol=1e-5, rtol=0
    )
    dist = np.full(len(xa), np.inf)
    np.minimum.at(dist, i[front], nearest(points, reference))
    valid = dist[np.isfinite(dist)]
    return dict(
        n=len(dist),
        valid=len(valid),
        nonpositive_or_invalid_depth_intersections=int((~front).sum()),
        median_mm=round(float(np.median(valid)), 4) if len(valid) else None,
        p75_mm=round(float(np.percentile(valid, 75)), 4) if len(valid) else None,
    )


def analyze(artifacts):
    geo = load_geometry(artifacts / "rca_route_01")
    page = (artifacts / "rca_g_arms_01/cine.html").read_text(encoding="utf8")
    data, _ = json.JSONDecoder().raw_decode(page, page.index(",data=") + 6)
    np.testing.assert_allclose(data["centers"], geo.centers, rtol=0, atol=1e-7)
    np.testing.assert_allclose(data["scaleMm"], geo.scale_mm, rtol=0, atol=1e-7)
    frames = data["frames"][::8]
    if len(data["frames"]) != 281 or not all(r["measured"] for r in frames):
        raise ValueError("Expected 36 acquired steps of the G coupled path")
    qc = json.loads((artifacts / "rca_g_cine_01/segments/qc.json").read_bytes())
    obs = {}
    steps = []
    for row in frames:
        pair = tuple(int(row[f"s{v}"]) for v in (2, 3))
        steps.append(pair)
        for v, t in zip((2, 3), pair):
            if not qc[str(v)][str(t)]["ok"]:
                continue
            xy = native(row[f"c{v}"])
            if xy.shape != (1, 193, 2) or not np.isfinite(xy).all():
                raise ValueError("Expected the complete archived scoring line")
            np.testing.assert_array_equal(obs.setdefault((v, t), xy[0]), xy[0])
    accepted = sorted(int(k) for k, rec in qc["2"].items() if rec["ok"])
    if steps[14] != (10, 15) or not set(PAIRS).issubset(steps):
        raise ValueError("Different DTW pairing")

    # All 3D inputs are centered LPS in mm. All image inputs are converted
    # from the 240 x 240 cropped preview to the native 512 detector grid.
    x = geo.xyz_mm
    delta = np.array([f["delta"] for f in frames]).reshape(len(frames), len(x), 3)
    moved = x + geo.physical_delta(delta)
    xy = native([[f["p2"], f["p3"]] for f in frames])
    use = [
        i
        for i, (s, t) in enumerate(steps)
        if s not in accepted and t not in (14, 15, 16, 20)
    ]
    p = [projection_matrix(moved[use], xy[use, v]) for v in range(2)]
    errors = [
        np.linalg.norm(project(m, moved) - xy[:, v], axis=-1) for v, m in enumerate(p)
    ]
    maximum = float(np.max(errors))
    if not maximum < 0.001:
        raise ValueError("Recovered projection disagrees with the displayed model")
    axes = np.stack([m[2, :3] / np.linalg.norm(m[2, :3]) for m in p])
    angle = float(np.rad2deg(np.arccos(np.clip(axes[0] @ axes[1], -1, 1))))

    def summary(i, j, lines=None):
        a, b = (obs[2, i], obs[3, j]) if lines is None else lines
        return dict(
            s2=i,
            s3=j,
            from_s2=direction(p[0], p[1], a, b, x),
            from_s3=direction(p[1], p[0], b, a, x),
        )

    return dict(
        reference_phase_percent=57,
        angle_deg=round(angle, 4),
        max_reprojection_px=round(maximum, 7),
        model_steps_for_matrix_recovery=len(use),
        pairs=[summary(i, j) for i, j in PAIRS],
        self_projection=summary(10, 15, xy[14]),
        s2_sweep=[summary(i, 15) for i in accepted],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifacts",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    root = parser.parse_args().artifacts.resolve()
    output = root / "rca_g_step15_01" / "geometry.json"
    result = analyze(root)
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
