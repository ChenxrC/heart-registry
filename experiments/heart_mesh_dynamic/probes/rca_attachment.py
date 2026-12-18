"""Reproducible constrained RCA comparison on the frozen DR/XA demonstration."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ctdr_pipeline.heart_mesh_motion import attachment as at
from ctdr_pipeline.heart_mesh_motion import fused_motion as fm
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    reserve_output,
    sha256,
    write_json,
)

from . import _rca_inputs as local
from . import rca_side as side
from .rca_fusion import contour
from .rca_surface import BRANCH, XA
from .rca_wire import verify_tube

BASE = local.stage("rca_fusion")
WEB = local.WEB / "rca_attachment"


def observations(read, data):
    previous = json.loads(read(local.stage("rca_surface") / "report.json", local.pin("surface_report")))
    cine = json.loads(read(local.stage("rca_joint") / "cine.js", local.pin("joint_cine"))[12:-1])

    def mask(k, name):
        file = XA / f"series_0{k}/temporal/temporal_{name}_u8.raw"
        return np.frombuffer(read(file, previous["input_sha256"][str(file)]), np.uint8).reshape(
            cine[k - 1]["count"], 512, 512
        )

    masks = [(mask(k, "centerlines"), mask(k, "masks")) for k in [1, 2]]
    traces = []
    for t in range(18, 25):
        obs = {"RCA": [np.array(v["frames"][str(t - 4 * k)]["trace"]) for k, v in enumerate(cine)]}
        for name in data["frames"][str(t)]["branches"]:
            seeds = BRANCH[name][t]
            obs[name] = [
                pv.trace_trunk(sk[t - 4 * k], ms[t - 4 * k], seeds[k])["xy"]
                for k, (sk, ms) in enumerate(masks)
            ]
        traces.append(obs)
    return traces


def spline(x):
    return fm.smooth_spline(x)[0]


def camera_record(cam):
    fields = (
        "source_lps_mm",
        "detector_center_lps_mm",
        "u_lps",
        "v_lps",
        "n_lps",
        "principal_xy_px",
        "spacing_row_col_mm",
        "image_hw",
    )
    return dict(geometry_accepted=False, **{k: np.asarray(getattr(cam, k)).tolist() for k in fields})


def reprojection(path, cams, offset, traces):
    proj = [project_lps(path - offset, c)[0] for c in cams]
    forward = [cKDTree(tr).query(uv)[0] for uv, tr in zip(proj, traces)]
    reverse = [cKDTree(uv).query(tr)[0] for uv, tr in zip(proj, traces)]
    return dict(
        mean=[float(d.mean()) for d in forward],
        p95=[float(np.percentile(d, 95)) for d in forward],
        reverse=[float(d.mean()) for d in reverse],
    ), [p.tolist() for p in proj]


def aggregate(rows):
    total = {
        k: sum(row[k] for row in rows)
        for k in [
            "n",
            "inside",
            "length_mm",
            "inside_mm",
            "ring_inside",
            "ring_mixed",
            "ring_outside",
            "gap_over_3",
        ]
    }
    total.update(
        fraction=total["inside_mm"] / total["length_mm"],
        min_mm=min(row["min_mm"] for row in rows),
        max_mm=max(row["max_mm"] for row in rows),
        max_gap_mm=max(row["max_gap_mm"] for row in rows),
        min_gap_mm=min(row["min_gap_mm"] for row in rows),
        max_length_change=max(abs(row["length_change"]) for row in rows),
        max_curvature_radius=max(row["max_curvature_radius"] for row in rows),
    )
    for key in ["mean", "reverse", "ordered_shift_px", "old_cameras_px"]:
        total[key] = np.mean([r[key] for r in rows], axis=0).tolist()
    return total


def inspect_interpolation(curves, branches, roots, radii, mesh, faces):
    trunk = spline(curves)
    paths = {"RCA": (0, 6, trunk, radii)}
    for name, times in BRANCH.items():
        start = min(times) - 18
        fn = at.branch_interpolator(trunk, roots[name], start, branches[name])
        paths[name] = (start, max(times) - 18, fn, np.full(81, 0.68))
    records = {k: [] for k in paths}
    for time in np.arange(97) / 16:
        surface = at.Surface(mesh(time), faces)
        for key, (lo, hi, fn, r) in paths.items():
            if not lo <= time <= hi:
                continue
            x = fn(time - lo)
            q = verify_tube(x, r)
            d = surface.query(x)[0]
            bounds = at.segment_bounds(x, r, surface, trunk(time) if key != "RCA" else None, radii)
            if min(bounds.values()) <= 0:
                raise ValueError(f"Unresolved display tube clearance at {time} for {key}: {bounds}")
            records[key].append(
                dict(
                    **bounds,
                    s1=float(18 + time),
                    min_mm=float(d.min()),
                    min_gap_mm=float((d - r).min()),
                    max_gap_mm=float((d - r).max()),
                    curvature_radius=q["max_curvature_radius_product"],
                )
            )
    return {
        k: dict(
            samples=len(rows),
            shell_lower_mm=min(v["shell_lower_mm"] for v in rows),
            trunk_lower_mm=min(v["trunk_lower_mm"] for v in rows) if k != "RCA" else None,
            min_mm=min(v["min_mm"] for v in rows),
            min_gap_mm=min(v["min_gap_mm"] for v in rows),
            max_gap_mm=max(v["max_gap_mm"] for v in rows),
            max_curvature_radius=max(v["curvature_radius"] for v in rows),
            detail=rows,
        )
        for k, rows in records.items()
    }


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
    with np.load(BytesIO(pack), allow_pickle=False) as src:
        a = {k: src[k] for k in src.files}
    traces = observations(read, data)
    cams = [CameraData(**record, provenance={}) for record in data["cameras"]]
    r = np.array(data["radii"])
    mean, v, f = a["mean_vertices"].astype(float), a["joint_vertices"], a["faces"]
    raw, offset = a["rca"], a["camera_offset"]
    surf = at.Surface(mean, f)
    mesh = fm.CubicHermiteSpline(np.arange(7), v, a["joint_tangent"], axis=0)
    np.testing.assert_allclose(mesh(np.arange(7), 1), a["joint_tangent"], atol=1e-6)
    queries = [(u, at.Surface(mesh(u), f)) for u in np.arange(49) / 8.0]
    surfaces = [s for u, s in queries if u == int(u)]
    T, parameters, costs = at.static_pose(
        surf,
        raw.mean(0),
        r,
        cams[0],
        sum(data["edge"], []),
        corridor=np.asarray(local.hint("corridor")),
    )
    new_cams = [at.transform_camera(c, T) for c in cams]
    rotated = offset @ T[:3, :3].T
    rigid = at.move(raw, T)
    for x, y, o, p in zip(raw, rigid, offset, rotated):
        for c, b in zip(cams, new_cams):
            np.testing.assert_allclose(project_lps(x - o, c)[0], project_lps(y - p, b)[0], atol=1e-7)
    roots = {name: a[name + "_root"].tolist() for name in BRANCH}

    def optimize(series, views, shifts, refine_static=False):
        static = at.optimize_path(series.mean(0), r, surf, views, shifts.mean(0), 6.0)
        if refine_static:
            static = at.refine_clearance(static[None], r, [(0, surf)], lambda x: lambda _: x[0])[0]
        target, ids, weights = at.follow(surf, v, static)
        path = []
        for i, x in enumerate(series):
            branches = data["frames"][str(18 + i)]["branches"]
            path.append(
                at.optimize_path(
                    x,
                    r,
                    surfaces[i],
                    views,
                    shifts[i],
                    7.0,
                    traces=traces[i]["RCA"],
                    target=target[i],
                    anchors=[z["root"] for z in branches.values()],
                )
            )
        return np.asarray(path), static, target, ids, weights

    fixed = optimize(raw, cams, offset)[0]
    initial, static, target, ids, weights = optimize(rigid, new_cams, rotated, refine_static=True)
    fit = at.refine_clearance(initial, r, queries, spline)
    trunk = spline(fit)
    curves = dict(raw=raw, rigid=rigid, fit=fit)
    branches = {key: {} for key in curves}
    for key, times in BRANCH.items():
        start = min(times) - 18
        branches["raw"][key] = a[key + "_xyz"]
        branches["rigid"][key] = at.move(a[key + "_xyz"], T)
        side_curves = []
        radius = np.full(81, 0.68)
        for j, t in enumerate(sorted(times)):
            i = t - 18
            side_curves.append(
                at.branch_pose(
                    branches["rigid"][key][j],
                    radius,
                    surfaces[i],
                    new_cams,
                    rotated[i],
                    fit[i, roots[key][j]],
                    traces[i][key],
                    fit[i],
                    r,
                )
            )

        def interp(x):
            return at.branch_interpolator(trunk, roots[key], start, x)

        subset = [(u - start, s) for u, s in queries if start <= u <= max(times) - 18]
        branches["fit"][key] = at.refine_clearance(
            np.asarray(side_curves), radius, subset, interp, branch=True
        )
    print("Shared pose", parameters, flush=True)
    control = []
    for i, x in enumerate(fixed):
        arc, cross = side.intersection_arcs(x, v[i], f)
        breaks = np.r_[0, cross, arc[-1]]
        probes = np.column_stack([np.interp((breaks[:-1] + breaks[1:]) / 2, arc, z) for z in x.T])
        inside = surfaces[i].query(probes)[0] < 0
        control.append(
            dict(
                length_mm=float(arc[-1]),
                inside_mm=float(np.diff(breaks)[inside].sum()),
                mean=reprojection(x, cams, offset[i], traces[i]["RCA"])[0]["mean"],
                length_change=float(arc[-1] / pv.arclength(raw[i])[-1] - 1),
            )
        )
    fixed_summary = dict(
        fraction=sum(c["inside_mm"] for c in control) / sum(c["length_mm"] for c in control),
        mean=np.mean([c["mean"] for c in control], axis=0).tolist(),
        max_length_change=max(abs(c["length_change"]) for c in control),
        frames=control,
    )
    print("Fixed-camera trial", fixed_summary["fraction"], fixed_summary["mean"], flush=True)
    runs, metrics = {}, {}
    arrays = dict(
        faces=f,
        mean_vertices=mean,
        joint_vertices=v,
        joint_tangent=a["joint_tangent"],
        s1_frame=a["s1_frame"],
        s2_frame=a["s2_frame"],
        xa_seconds=a["xa_seconds"],
        radii=r,
        geometry_accepted=False,
        clinical_use=False,
        s7_synchronized=False,
        shared_transform=T,
        static_path=static,
        material_triangles=ids,
        material_weights=weights,
        material_target=target,
        original_offset=offset,
        shared_offset=rotated,
        fixed_trial=fixed,
    )
    for key in BRANCH:
        for suffix in ("_s1_frame", "_root"):
            arrays[key + suffix] = a[key + suffix]
    for mode, series in curves.items():
        views, shifts = (cams, offset) if mode == "raw" else (new_cams, rotated)
        vel = fm.smooth_spline(series)[1]
        arrays[mode + "_rca"] = series
        arrays[mode + "_tangent"] = vel
        for key in BRANCH:
            arrays[mode + "_" + key] = branches[mode][key]
        rows, frames = [], {}
        for i, (x, vertices, shift) in enumerate(zip(series, v, shifts)):
            fr = data["frames"][str(18 + i)]
            fn = side.evaluator(vertices, f)
            error = at.edge_residual(vertices - shift, f, views[0], data["edge"][i])
            row = dict(s1=18 + i, s2=14 + i, edge_mae_px=float(np.abs(error).mean()), paths={})

            def entry(name, points, radius, base):
                check = verify_tube(points, radius)
                geo = side.inspect_path(points, vertices, f, fn, radius, 20 if name == "RCA" else 14)
                obs = traces[i][name]
                proj, xy = reprojection(points, views, shift, obs)
                old = reprojection(points, cams, offset[i], obs)[0]["mean"]
                baseline = np.asarray((fr if name == "RCA" else fr["branches"][name])["projection"])
                order = np.linalg.norm(np.asarray(xy) - baseline, axis=-1).mean(1)
                gap = np.asarray(geo["distance"]) - radius
                stats = geo["stats"]
                stats.update(
                    proj,
                    old_cameras_px=old,
                    ordered_shift_px=order.tolist(),
                    min_gap_mm=float(gap.min()),
                    max_gap_mm=float(gap.max()),
                    gap_over_3=int((gap > 3.0).sum()),
                    max_curvature_radius=check["max_curvature_radius_product"],
                    length_change=float(stats["length_mm"] / pv.arclength(base)[-1] - 1),
                )
                row["paths"][name] = stats
                return dict(
                    path=points.tolist(),
                    projection=xy,
                    distance=geo["distance"],
                    mean=proj["mean"],
                    inside=stats["inside_fraction"],
                    gap=stats["max_gap_mm"],
                )

            item = entry("RCA", x, r, raw[i])
            item.update(
                tangent=vel[i].tolist(),
                offset=shift.tolist(),
                review=fr["review"],
                branches={},
                outline=[contour(vertices, f, c, shift) for c in views],
            )
            for key, b in fr["branches"].items():
                j = i + 18 - min(BRANCH[key])
                side_path = branches[mode][key][j]
                np.testing.assert_allclose(side_path[0], x[b["root"]], atol=1e-8)
                item["branches"][key] = dict(
                    root=b["root"], **entry(key, side_path, np.full(81, 0.68), branches["raw"][key][j])
                )
            frames[18 + i] = item
            rows.append(row)
        arrays[mode + "_signed"] = np.array([fr["distance"] for fr in frames.values()])
        totals = {
            name: aggregate([row["paths"][name] for row in rows if name in row["paths"]])
            for name in ["RCA", "A", "B"]
        }
        # Compare motion against the same material traces in the shared pose.
        points = rigid if mode == "raw" else series
        slip = np.linalg.norm(np.diff(points - target, axis=0), axis=2)
        metrics[mode] = dict(
            total=totals,
            frames=rows,
            edge_mae_px=float(np.mean([x["edge_mae_px"] for x in rows])),
            relative_step_mm=float(slip.mean()) if mode != "raw" else None,
        )
        runs[mode] = dict(frames=frames, cameras=[camera_record(c) for c in views], total=totals["RCA"])
        print(mode, totals["RCA"], flush=True)
    times = inspect_interpolation(fit, branches["fit"], roots, r, mesh, f)
    for name, q in times.items():
        print("Interpolation", name, q["min_gap_mm"], q["max_curvature_radius"], flush=True)
        if (
            q["min_gap_mm"] <= 0
            or metrics["fit"]["total"][name]["ring_outside"] != metrics["fit"]["total"][name]["n"]
        ):
            raise ValueError("Clearance or ring audit failed")
    blob = BytesIO()
    np.savez_compressed(blob, **arrays)
    assets["attachment_lps.npz"] = blob.getvalue()
    obj = dict(
        runs=runs,
        heart=data["heart"],
        dt=data["dt"],
        radii=data["radii"],
        edge=data["edge"],
        motion=data["motion"]["joint"],
        shots=data["shots"][:2],
    )
    assets["attachment.js"] = (
        "window.ATTACHMENT=" + json.dumps(obj, separators=(",", ":"), allow_nan=False) + ";"
    ).encode()
    for name in ["app.js", "index.html", "style.css"]:
        assets[name] = read(WEB / name)
    for path in [__file__, at.__file__, side.__file__, fm.__file__]:
        read(Path(path))
    report = dict(
        source=BASE.name,
        units="LPS model mm and native pixels",
        geometry_accepted=False,
        clinical_use=False,
        s7_synchronized=False,
        index_base=0,
        limits="Whole-heart proxy. Heuristic corridor and edge candidates. No independent measurements. No wire mechanics.",
        static=dict(
            shared_transform=T.tolist(),
            pivot=raw.mean((0, 1)).tolist(),
            translation_and_rotvec_degrees=parameters.tolist(),
            costs=costs,
            corridor=np.asarray(local.hint("corridor")).tolist(),
            stations=at.STATIONS,
            min_gap_mm=float((surf.query(static)[0] - r).min()),
            mean_corridor_distance_mm=float(
                np.linalg.norm(static[at.STATIONS] - np.asarray(local.hint("corridor")), axis=1).mean()
            ),
        ),
        cameras={k: run["cameras"] for k, run in runs.items()},
        fixed_pose_trial=fixed_summary,
        runs=metrics,
        interpolation=times,
        source_sha256={str(k): digest for k, digest in sources.items()},
    )
    assert_unchanged(sources)
    folder = reserve_output([BASE, WEB], out)
    for name, raw_bytes in assets.items():
        (folder / name).write_bytes(raw_bytes)
    write_json(folder / "report.json", report)
    write_json(folder / "checkpoint.json", {p.name: sha256(p) for p in folder.iterdir()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    generate(parser.parse_args().folder)
