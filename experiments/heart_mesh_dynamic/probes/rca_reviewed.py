"""Refit only the reviewed RCA paths and XA-to-CT pose. Keep the prior heart motion frozen."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion import attachment as at
from ctdr_pipeline.heart_mesh_motion import fused_motion as fm
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion import reviewed_rca as rr
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    reserve_output,
    sha256,
    write_json,
)

from . import _rca_inputs as local
from . import rca_attachment as prev
from .rca_bifurcation import DIGEST, SOURCE
from .rca_surface import BRANCH
from .rca_wire import verify_tube

WEB = local.WEB / "rca_reviewed"
# Bind any supplemental confirmations to the exact input file digest.
REVIEW_SHA = local.pin("review") if local.PROFILE else "unconfigured"
EXTRA_SAME = local.decisions("same")
UPSTREAM = local.decisions("upstream")


def solve(a, data, traces, cameras, marks, surfaces, queries):
    T, parameters = rr.shared_update(a, cameras, data["edge"], surfaces, marks)
    views = [at.transform_camera(c, T) for c in cameras]
    offsets = a["shared_offset"] @ T[:3, :3].T
    r, f, mean = a["radii"], a["faces"], a["mean_vertices"]
    base = at.move(a["rigid_rca"], T)
    surface = at.Surface(mean, f)
    static = at.optimize_path(base.mean(0), r, surface, views, offsets.mean(0), 6.0)
    target, ids, weights = at.follow(surface, a["joint_vertices"], static)
    paths = []
    for i, x in enumerate(base):
        old = rr.project(a["rigid_rca"][i], cameras, a["shared_offset"][i])
        np.testing.assert_allclose(rr.project(x, views, offsets[i]), old, atol=1e-7)
        anchors = [b["root"] for b in data["runs"]["fit"]["frames"][str(i + 18)]["branches"].values()]
        manual = [
            (m.index, m.xy, m.weight, m.direction if m.upstream else None)
            for m in marks
            if m.frame == 18 + i
        ]
        paths.append(
            at.optimize_path(
                x,
                r,
                surfaces[i],
                views,
                offsets[i],
                7.6,
                traces=traces[i]["RCA"],
                target=target[i],
                anchors=anchors,
                manual=manual,
                steps=28,
            )
        )
    trunk = at.refine_clearance(np.array(paths), r, queries, prev.spline)
    return dict(
        T=T,
        parameters=parameters,
        views=views,
        offsets=offsets,
        trunk=trunk,
        target=target,
        ids=ids,
        weights=weights,
        static=static,
    )


def branches(a, sol, marks, surfaces, queries, traces, roots):
    output = {}
    trunk = prev.spline(sol["trunk"])
    for name, times in BRANCH.items():
        start = min(times) - 18
        curves = []
        R = np.full(81, 0.68)
        for j, t in enumerate(sorted(times)):
            i = t - 18
            x = at.move(a["rigid_" + name][j], sol["T"])
            directions = next(
                (m.direction for m in marks if m.frame == t and m.key == name and not m.upstream), None
            )
            origin = sol["trunk"][i, roots[name][j]]
            curves.append(
                rr.flex(
                    x,
                    R,
                    surfaces[i],
                    sol["views"],
                    sol["offsets"][i],
                    origin,
                    traces[i][name],
                    sol["trunk"][i],
                    a["radii"],
                    directions,
                )
            )

        def interp(x):
            return at.branch_interpolator(trunk, roots[name], start, x)

        sub = [(u - start, s) for u, s in queries if start <= u <= max(times) - 18]
        output[name] = at.refine_clearance(np.array(curves), R, sub, interp, branch=True)
    return output


def generate(file, out):
    local.require_profile()
    sources = {}

    def read(p, expected=None):
        raw, sources[p] = read_bytes_snapshot(p, expected_sha256=expected)
        return raw

    raw_review = read(file, REVIEW_SHA)
    data = json.loads(read(SOURCE / "attachment.js", DIGEST)[len("window.ATTACHMENT=") : -1])
    src = read(SOURCE / "attachment_lps.npz", local.pin("attachment_npz"))
    with np.load(BytesIO(src), allow_pickle=False) as fp:
        a = {k: fp[k] for k in fp.files}
    earlier = json.loads(read(SOURCE / "report.json", local.pin("attachment_report")))
    prior = data["runs"]["fit"]
    cams = [CameraData(**c, provenance={}) for c in prior["cameras"]]
    marks = rr.read_marks(
        json.loads(raw_review), DIGEST, prior["frames"], cams, a["shared_offset"], EXTRA_SAME, UPSTREAM
    )
    confirmed = {(m.key, m.frame) for m in marks}
    if confirmed != {("A", 22), ("B", 22), ("A", 23)}:
        raise ValueError("Incomplete review")
    traces = prev.observations(read, dict(frames=data["runs"]["raw"]["frames"]))
    v, f, r = a["joint_vertices"], a["faces"], a["radii"]
    roots = {name: a[name + "_root"].tolist() for name in BRANCH}
    mesh = fm.CubicHermiteSpline(np.arange(7), v, a["joint_tangent"], axis=0)
    queries = [(u, at.Surface(mesh(u), f)) for u in np.arange(49) / 8.0]
    surfaces = [at.Surface(x, f) for x in v]
    sol = solve(a, data, traces, cams, marks, surfaces, queries)
    new = branches(a, sol, marks, surfaces, queries, traces, roots)
    path, views, offsets = sol["trunk"], sol["views"], sol["offsets"]
    print("Pose", sol["parameters"], flush=True)
    records = []
    for m in marks:
        i = m.frame - 18
        j = m.frame - min(BRANCH[m.key])
        before = rr.measure(m, a["fit_rca"][i], a["fit_" + m.key][j], cams, a["shared_offset"][i])
        after = rr.measure(m, path[i], new[m.key][j], views, offsets[i])
        # This is an internal sensitivity check. The upstream skeleton and root indices remain shared.
        hold = solve(
            a, data, traces, cams, [other for other in marks if other is not m], surfaces, queries
        )
        held = rr.project(hold["trunk"][i, m.index : m.index + 1], hold["views"], hold["offsets"][i])[
            :, 0
        ]
        item = dict(
            branch=m.key,
            s1=m.frame,
            s2=m.frame - 4,
            index=m.index,
            xy=m.xy.tolist(),
            direction_xy=(m.xy + m.direction).tolist(),
            direction_role="upstream" if m.upstream else "side_hint",
            confirmation=m.confirmation,
            weight=m.weight,
            triangulation_error_px=m.error.tolist(),
            before=before,
            after=after,
            withheld_error_px=np.linalg.norm(held - m.xy, axis=1).tolist(),
        )
        records.append(item)
        print(m.key, m.frame, after, item["withheld_error_px"], flush=True)
    audit = prev.inspect_interpolation(path, new, roots, r, mesh, f)
    print(
        "Bounds", [(k, q["shell_lower_mm"], q["trunk_lower_mm"]) for k, q in audit.items()], flush=True
    )
    rows, frames = [], {}
    tangent = fm.smooth_spline(path)[1]
    for i, (x, vert, o) in enumerate(zip(path, v, offsets)):
        row = dict(s1=18 + i, s2=14 + i, paths={})
        fn = prev.side.evaluator(vert, f)

        def entry(name, points, radius, base):
            q = verify_tube(points, radius)
            geo = prev.side.inspect_path(points, vert, f, fn, radius, 20 if name == "RCA" else 14)
            stats = geo["stats"]
            if stats["inside"] or stats["ring_outside"] != len(points):
                raise ValueError("Path or wall inside shell")
            proj, xy = prev.reprojection(points, views, o, traces[i][name])
            gap = np.asarray(geo["distance"]) - radius
            old = prev.reprojection(points, cams, a["shared_offset"][i], traces[i][name])[0]["mean"]
            fr = prior["frames"][str(i + 18)]
            uv = np.asarray((fr if name == "RCA" else fr["branches"][name])["projection"])
            stats.update(
                proj,
                min_gap_mm=float(gap.min()),
                max_gap_mm=float(gap.max()),
                max_curvature_radius=q["max_curvature_radius_product"],
                gap_over_3=int((gap > 3.0).sum()),
                length_change=float(stats["length_mm"] / pv.arclength(base)[-1] - 1),
                ordered_shift_px=np.linalg.norm(np.array(xy) - uv, axis=2).mean(1).tolist(),
                old_cameras_px=old,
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

        fr = entry("RCA", x, r, a["raw_rca"][i])
        fr.update(
            tangent=tangent[i].tolist(),
            offset=o.tolist(),
            review=prior["frames"][str(i + 18)]["review"],
            branches={},
            outline=[prev.contour(vert, f, c, o) for c in views],
        )
        for name, times in BRANCH.items():
            if i + 18 not in times:
                continue
            j = i + 18 - min(times)
            points = new[name][j]
            root = roots[name][j]
            np.testing.assert_allclose(points[0], x[root], atol=1e-8)
            fr["branches"][name] = dict(
                root=root, **entry(name, points, np.full(81, 0.68), a["raw_" + name][j])
            )
        row["edge_mae_px"] = float(
            np.abs(at.edge_residual(vert - o, f, views[0], data["edge"][i])).mean()
        )
        frames[18 + i] = fr
        rows.append(row)
    total = {
        key: prev.aggregate([r["paths"][key] for r in rows if key in r["paths"]])
        for key in ("RCA", "A", "B")
    }
    print("Trunk", total["RCA"], flush=True)
    current = dict(frames=frames, total=total["RCA"], cameras=[prev.camera_record(c) for c in views])
    data.update(marks=records, runs=dict(raw=data["runs"]["raw"], previous=prior, fit=current))
    arrays = dict(
        previous_rca=a["fit_rca"],
        previous_A=a["fit_A"],
        previous_B=a["fit_B"],
        fit_rca=path,
        fit_A=new["A"],
        fit_B=new["B"],
        fit_tangent=tangent,
        shared_offset=offsets,
        previous_offset=a["shared_offset"],
        shared_transform=sol["T"] @ a["shared_transform"],
        static_path=sol["static"],
        material_triangles=sol["ids"],
        material_weights=sol["weights"],
        material_target=sol["target"],
        fit_signed=np.array([fr["distance"] for fr in frames.values()]),
    )
    for key in [
        "faces",
        "mean_vertices",
        "joint_vertices",
        "joint_tangent",
        "s1_frame",
        "s2_frame",
        "xa_seconds",
        "radii",
        "A_s1_frame",
        "B_s1_frame",
        "A_root",
        "B_root",
        "clinical_use",
        "geometry_accepted",
        "s7_synchronized",
    ]:
        arrays[key] = a[key]
    blob = BytesIO()
    np.savez_compressed(blob, **arrays)
    assets = {
        "review_original.json": raw_review,
        "reviewed_lps.npz": blob.getvalue(),
        "attachment.js": (
            "window.ATTACHMENT=" + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";"
        ).encode(),
    }
    for name, expected in [
        ("three-local.js", local.pin("three")),
        ("THREE_LICENSE.txt", local.pin("license")),
    ]:
        assets[name] = read(SOURCE / name, expected)
    for name in ("index.html", "app.js", "style.css"):
        assets[name] = read(WEB / name)
    for filename in [__file__, rr.__file__, at.__file__, prev.__file__]:
        read(Path(filename))
    report = dict(
        geometry_accepted=False,
        clinical_use=False,
        phase_confirmed=False,
        source=SOURCE.name,
        marks=records,
        review_sha256=REVIEW_SHA,
        frame_base=0,
        correction=sol["T"].tolist(),
        correction_parameters=sol["parameters"].tolist(),
        pivot=a["rigid_rca"].mean((0, 1)).tolist(),
        metrics=total,
        frames=rows,
        interpolation=audit,
        previous=earlier["runs"]["fit"]["total"],
        previous_cameras=prior["cameras"],
        cameras=current["cameras"],
        edge_mae_px=float(np.mean([row["edge_mae_px"] for row in rows])),
        relative_step_mm=float(np.linalg.norm(np.diff(path - sol["target"], axis=0), axis=2).mean()),
        limitations="In-sample data, provisional geometry and pairing. Withheld marks share previous skeletons. No ECG or clinical validation.",
        sources={str(k): digest for k, digest in sources.items()},
    )
    assert_unchanged(sources)
    folder = reserve_output([SOURCE, WEB], out)
    for name, raw in assets.items():
        (folder / name).write_bytes(raw)
    write_json(folder / "report.json", report)
    write_json(folder / "checkpoint.json", {p.name: sha256(p) for p in folder.iterdir()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    generate(args.review, args.folder)
