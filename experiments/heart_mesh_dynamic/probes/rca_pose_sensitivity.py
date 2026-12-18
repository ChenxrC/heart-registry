"""Check the sensitivity of the shared pose to inclusion of both candidate branches."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from ctdr_pipeline.heart_mesh_motion import attachment as at
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    write_json,
)

from . import _rca_inputs as local
from . import rca_attachment as demo


def evaluate(folder):
    local.require_profile()
    sources = {}

    def read(file, expected=None):
        raw, sources[file] = read_bytes_snapshot(file, expected_sha256=expected)
        return raw

    cp = json.loads(read(folder / "checkpoint.json"))
    report = json.loads(read(folder / "report.json", cp["report.json"]))
    data = json.loads(
        read(folder / "attachment.js", cp["attachment.js"])[len("window.ATTACHMENT=") : -1]
    )
    data["frames"] = data["runs"]["raw"]["frames"]
    traces = demo.observations(read, data)
    with np.load(
        BytesIO(read(folder / "attachment_lps.npz", cp["attachment_lps.npz"])), allow_pickle=False
    ) as pack:
        a = {k: pack[k] for k in pack.files}
    cams = [CameraData(**item, provenance={}) for item in report["cameras"]["raw"]]
    mean, v, f = a["mean_vertices"], a["joint_vertices"], a["faces"]
    r, rca, p = a["radii"], a["raw_rca"], a["raw_rca"].mean(0)
    surf = at.Surface(mean, f)
    mesh = demo.fm.CubicHermiteSpline(np.arange(7), v, a["joint_tangent"], axis=0)
    queries = [(u, at.Surface(mesh(u), f)) for u in np.arange(49) / 8.0]
    ss = [s for u, s in queries if u == int(u)]
    parts = [(rca[i, ::10], r[::10], ss[i], 1.0) for i in range(7)]
    for name in demo.BRANCH:
        for t, x in zip(a[name + "_s1_frame"], a["raw_" + name]):
            parts.append((x[::4], 0.68, ss[t - 18], 0.6))

    def obj(t):
        U = at.matrix(t, p.mean(0))
        q = at.move(p, U)
        terms = [
            t,
            1.15 * (q[at.STATIONS] - np.asarray(local.hint("corridor"))).ravel(),
            0.53 * at.edge_residual(mean, f, at.transform_camera(cams[0], U), sum(data["edge"], [])),
        ]
        for x, rad, s, w in parts:
            gap = s.query(at.move(x, U))[0] - rad - 0.55
            terms.append(w * gap * (1 + 0.45 * (gap < 0)))
        return np.concatenate(terms)

    seed = report["static"]["translation_and_rotvec_degrees"]
    fit = least_squares(
        obj,
        seed,
        bounds=([-35, -46, -34, -32, -32, -32], [35, 15, 20, 32, 32, 32]),
        loss="soft_l1",
        f_scale=4.0,
        max_nfev=45,
        ftol=1e-4,
    )
    U = at.matrix(fit.x, p.mean(0))
    cs = [at.transform_camera(c, U) for c in cams]
    off = a["original_offset"] @ U[:3, :3].T
    rigid = at.move(rca, U)
    static = at.optimize_path(rigid.mean(0), r, surf, cs, off.mean(0), 6.0)
    static = at.refine_clearance(static[None], r, [(0, surf)], lambda x: lambda _: x[0])[0]
    target = at.follow(surf, v, static)[0]
    trunk = np.array(
        [
            at.optimize_path(
                x,
                r,
                ss[i],
                cs,
                off[i],
                7.0,
                traces=traces[i]["RCA"],
                target=target[i],
                anchors=[b["root"] for b in data["frames"][str(18 + i)]["branches"].values()],
            )
            for i, x in enumerate(rigid)
        ]
    )
    trunk = at.refine_clearance(trunk, r, queries, demo.spline)
    paths = {"RCA": (0, trunk)}
    for name, times in demo.BRANCH.items():
        points, roots = [], a[name + "_root"]
        start = min(times) - 18
        R = np.full(81, 0.68)
        for j, t in enumerate(sorted(times)):
            i = t - 18
            orig = at.move(a["raw_" + name][j], U)
            points.append(
                at.branch_pose(
                    orig, R, ss[i], cs, off[i], trunk[i, roots[j]], traces[i][name], trunk[i], r
                )
            )

        def interp(x):
            return at.branch_interpolator(demo.spline(trunk), roots, start, x)

        sub = [(u - start, s) for u, s in queries if start <= u <= max(times) - 18]
        paths[name] = (start, at.refine_clearance(np.array(points), R, sub, interp, branch=True))

    result = dict(
        trial="exploratory, not adopted",
        parameters=fit.x.tolist(),
        edge_mae_px=float(
            np.mean(
                [
                    np.abs(at.edge_residual(x - o, f, cs[0], ed)).mean()
                    for x, o, ed in zip(v, off, data["edge"])
                ]
            )
        ),
        relative_step_mm=float(np.linalg.norm(np.diff(trunk - target, axis=0), axis=2).mean()),
    )
    for name, (start, points) in paths.items():
        radius = r if name == "RCA" else 0.68
        errors = [
            demo.reprojection(x, cs, off[i], traces[i][name])[0]["mean"]
            for i, x in enumerate(points, start)
        ]
        gaps = np.array([ss[i].query(x)[0] - radius for i, x in enumerate(points, start)])
        result[name] = dict(
            mean=np.mean(errors, axis=0).tolist(),
            per_key=errors,
            gap_min_mm=float(gaps.min()),
            gap_max_mm=float(gaps.max()),
        )
    assert_unchanged(sources)
    print(result)
    dest = folder / "pose_sensitivity.json"
    if dest.exists():
        raise FileExistsError(dest)
    write_json(dest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    evaluate(parser.parse_args().folder)
