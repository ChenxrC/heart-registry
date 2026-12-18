"""Read-only signed-side audit for the exported, closed RCA fusion surfaces."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    reserve_output,
    sha256,
    write_json,
)

from . import _rca_inputs as local

BASE = local.stage("rca_fusion")
WEB = local.WEB / "rca_side"


def parity(x, v, f, direction=(1, 0.2731, 0.1539)):
    # Rotate into ray space then test positive column intersections.
    d = np.array(direction, dtype=float)
    d /= np.linalg.norm(d)
    u = np.cross(d, np.eye(3)[np.argmin(np.abs(d))])
    u /= np.linalg.norm(u)
    M = np.stack((u, np.cross(d, u), d), axis=1)
    t = (v @ M)[f]
    o = x @ M
    low = t[:, :, :2].min(1)
    high = t[:, :, :2].max(1)
    p, b, c = t.transpose(1, 0, 2)
    b = b - p
    c = c - p
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    ok = abs(det) > 1e-12
    res = []
    for start in range(0, len(o), 128):
        q = o[start : start + 128]
        i, j = np.where(
            (q[:, None, 0] >= low[:, 0])
            & (q[:, None, 0] <= high[:, 0])
            & (q[:, None, 1] >= low[:, 1])
            & (q[:, None, 1] <= high[:, 1])
            & ok
        )
        rel = q[i] - p[j]
        s = (rel[:, 0] * c[j, 1] - rel[:, 1] * c[j, 0]) / det[j]
        w = (b[j, 0] * rel[:, 1] - b[j, 1] * rel[:, 0]) / det[j]
        inside = (s >= 0) & (w >= 0) & (s + w <= 1) & (s * b[j, 2] + w * c[j, 2] > rel[:, 2])
        res.append(np.bincount(i[inside], minlength=len(q)) % 2)
    return np.concatenate(res).astype(bool)


def evaluator(v, f):
    import pyvista as pv
    import vtk

    p, b, c = v.astype(float)[f].transpose(1, 0, 2)
    if np.einsum("ij,ij->", p, np.cross(b, c)) >= 0:
        raise ValueError("Unexpected winding in this CT export")
    mesh = pv.PolyData(v.astype(float), np.c_[np.full(len(f), 3), f[:, ::-1]].ravel())
    if mesh.n_open_edges:
        raise ValueError("Open mesh")
    obj = vtk.vtkImplicitPolyDataDistance()
    obj.SetInput(mesh)
    return lambda x: np.array([obj.EvaluateFunction(q) for q in x])


def intersection_arcs(x, v, f):
    """Intersect every segment against the triangular surface, with box pruning."""
    tri = v.astype(float)[f]
    lo, hi = tri.min(1), tri.max(1)
    ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
    if not np.all(ds > 0):
        raise ValueError("Zero centreline segment")
    arc = np.r_[0.0, ds.cumsum()]
    hits = []
    for k, (p, q) in enumerate(zip(x, x[1:])):
        lower, upper = np.minimum(p, q), np.maximum(p, q)
        mask = (
            (lo[:, 0] <= upper[0])
            & (hi[:, 0] >= lower[0])
            & (lo[:, 1] <= upper[1])
            & (hi[:, 1] >= lower[1])
            & (lo[:, 2] <= upper[2])
            & (hi[:, 2] >= lower[2])
        )
        if not mask.any():
            continue
        a, b, c = tri[mask].transpose(1, 0, 2)
        u = b - a
        w = c - a
        perp = np.cross(q - p, w)
        det = np.einsum("ij,ij->i", u, perp)
        valid = abs(det) > 1e-12
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
        s = p - a
        t = np.cross(s, u)
        alpha = np.einsum("ij,ij->i", s, perp) * inv
        beta = (t @ (q - p)) * inv
        r = np.einsum("ij,ij->i", w, t) * inv
        ok = valid & (alpha >= 0) & (beta >= 0) & (alpha + beta <= 1) & (r >= 0) & (r <= 1)
        hits.extend(arc[k] + r[ok] * ds[k])
    boundaries = np.sort(hits)
    if len(boundaries):
        boundaries = boundaries[np.r_[True, np.diff(boundaries) > 1e-7]]
    return arc, boundaries


def ring_samples(x, radii, sides):
    # Same transported tangent frame and angular sample count as the WebGL tube.
    axis = np.gradient(x, axis=0)
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    normal = np.cross(axis[0], [0.0, 0.0, 1.0] if abs(axis[0, 2]) < 0.99 else [1.0, 0.0, 0.0])
    angles = np.arange(sides)[:, None] * (2.0 * np.pi / sides)
    rings = []
    for i, d in enumerate(axis):
        if i:
            prev = axis[i - 1]
            normal = Rotation.from_quat(np.r_[np.cross(prev, d), 1.0 + prev @ d]).apply(normal)
        normal /= np.linalg.norm(normal)
        other = np.cross(d, normal)
        other /= np.linalg.norm(other)
        rings.append(x[i] + radii[i] * (np.cos(angles) * normal + np.sin(angles) * other))
    return np.array(rings)


def inspect_path(x, v, f, fn, radii, sides):
    signed = fn(x)
    inside = signed < 0
    if not np.array_equal(parity(x, v, f), inside):
        raise ValueError("Independent ray signs disagree")
    arc, hits = intersection_arcs(x, v, f)
    boundaries = np.r_[0.0, hits, arc[-1]]
    mid = (boundaries[1:] + boundaries[:-1]) / 2
    probes = np.column_stack([np.interp(mid, arc, a) for a in x.T])
    regions = fn(probes) < 0
    if not np.array_equal(inside, regions[np.searchsorted(hits, arc)]):
        raise ValueError("Centreline crossings and signs disagree")
    rings = ring_samples(x, radii, sides)
    wall = fn(rings.reshape(-1, 3)).reshape(len(x), sides)
    counts = (wall < 0).sum(1)
    length_inside = np.diff(boundaries)[regions].sum()
    stats = dict(
        n=len(x),
        inside=int(inside.sum()),
        min_mm=float(signed.min()),
        max_mm=float(signed.max()),
        length_mm=float(arc[-1]),
        inside_mm=float(length_inside),
        inside_fraction=float(length_inside / arc[-1]),
        crossings_mm=hits.tolist(),
        intervals=[
            dict(start_mm=float(start), end_mm=float(end), inside=bool(side))
            for start, end, side in zip(boundaries, boundaries[1:], regions)
        ],
        ring_samples=sides,
        ring_inside=int((counts == sides).sum()),
        ring_mixed=int(((counts > 0) & (counts < sides)).sum()),
        ring_outside=int((counts == 0).sum()),
    )
    return dict(
        path=x.tolist(),
        distance=signed.tolist(),
        arc=arc.tolist(),
        count=counts.tolist(),
        stats=stats,
        radii=radii.tolist(),
    )


def generate(out):
    local.require_profile()
    sources = {}

    def read(p, expected=None):
        raw, sources[p] = read_bytes_snapshot(p, expected_sha256=expected)
        return raw

    cp = json.loads(read(BASE / "checkpoint.json", local.pin("fusion_checkpoint")))
    data = json.loads(read(BASE / "fusion.js", cp["fusion.js"])[len(b"window.FUSION=") : -1])
    pack = read(BASE / "heart_motion_lps.npz", local.pin("motion_npz"))
    assets = {k: read(BASE / k, cp[k]) for k in ["three-local.js", "THREE_LICENSE.txt"]}
    with np.load(BytesIO(pack), allow_pickle=False) as a:
        f = a["faces"]
        frames = []
        for i, (v, x) in enumerate(zip(a["joint_vertices"], a["rca"])):
            fn = evaluator(v, f)
            paths = {"RCA": inspect_path(x, v, f, fn, np.asarray(data["radii"]), 20)}
            np.testing.assert_allclose(
                np.abs(paths["RCA"]["distance"]), a["joint_distance"][i], atol=1e-7
            )
            for k in ["A", "B"]:
                for j, t in enumerate(a[k + "_s1_frame"]):
                    if t == i + 18:
                        side = a[k + "_xyz"][j]
                        paths[k] = inspect_path(side, v, f, fn, np.full(len(side), 0.68), 14)
            mesh = data["motion"]["joint"][i]["vertices"]
            if base64.b64decode(mesh) != v.astype("<f4").tobytes():
                raise ValueError("Mismatch between viewer and exported vertices")
            frames.append(dict(s1=i + 18, s2=i + 14, vertices=mesh, paths=paths))
    stats = [{k: p["stats"] for k, p in fr["paths"].items()} for fr in frames]
    all_stats = {}
    for key in ["RCA", "A", "B"]:
        records = [x[key] for x in stats if key in x]
        total = {
            m: sum(r[m] for r in records)
            for m in [
                "n",
                "inside",
                "length_mm",
                "inside_mm",
                "ring_inside",
                "ring_mixed",
                "ring_outside",
            ]
        }
        total.update(
            min_mm=min(r["min_mm"] for r in records),
            max_mm=max(r["max_mm"] for r in records),
            fraction=total["inside_mm"] / total["length_mm"],
        )
        all_stats[key] = total
    print(all_stats)
    for row in stats:
        r = row["RCA"]
        print(
            round(100 * r["inside_fraction"], 2),
            r["crossings_mm"],
            r["ring_inside"],
            r["ring_mixed"],
            r["ring_outside"],
        )
    assets.update({name: read(WEB / name) for name in ["app.js", "index.html", "style.css"]})
    obj = dict(faces=data["heart"]["faces"], frames=frames)
    assets["side.js"] = (
        "window.SIDE=" + json.dumps(obj, separators=(",", ":"), allow_nan=False) + ";"
    ).encode()
    read(Path(__file__))
    report = dict(
        source=BASE.name,
        mode="joint",
        units="model mm",
        index_base=0,
        method="VTK implicit polydata with outward winding checked against independent oblique ray parity. Length from polyline-triangle intersections. Centreline and display ring samples only.",
        sign="negative inside, positive outside",
        clinical_use=False,
        limits="Whole-heart surface, not a segmented myocardium or cavity. Sampled display tube radii are not wall measurements. No refitting.",
        total=all_stats,
        frames=[dict(s1=t + 18, s2=t + 14, paths=r) for t, r in enumerate(stats)],
        source_sha256={str(k): v for k, v in sources.items()},
    )
    assert_unchanged(sources)
    folder = reserve_output([BASE, WEB], out)
    for name, raw in assets.items():
        (folder / name).write_bytes(raw)
    write_json(folder / "report.json", report)
    write_json(folder / "checkpoint.json", {p.name: sha256(p) for p in folder.iterdir()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    generate(parser.parse_args().folder)
