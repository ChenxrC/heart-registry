"""Regenerate a local, unvalidated RCA and silhouette review from a frozen cine run."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ctdr_pipeline.heart_mesh_motion import joint_cine as jc
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion import surface_motion as sm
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
from . import rca_joint as j
from .rca_wire import verify_tube
from .s2_reanchor import XA

BASE = local.stage("rca_joint")
FROZEN = local.pin("joint_checkpoint") if local.PROFILE else "unconfigured"
WEB = local.WEB / "rca_surface"
REF_XY = np.asarray(local.hint("edge")) if local.PROFILE else None
PATCHES = local.hint("patches_s1") if local.PROFILE else []

# Ordered XY hints in native pixels. Never bridge the gap at A in S1 frame 21.
BRANCH = {k: local.integer_keys(v) for k, v in local.hint("branches").items()} if local.PROFILE else {}


def branch_fit(cams, main, traces):
    sampled = [
        np.column_stack(
            [np.interp(np.linspace(0, tr["s"][-1], 81), tr["s"], v) for v in tr["smoothed"].T]
        )
        for tr in traces
    ]
    xyz, gap = pv.midpoint(*cams, *sampled)
    err = sum(np.sum((project_lps(main, cam)[0] - p[0]) ** 2, axis=1) for cam, p in zip(cams, sampled))
    root = int(np.argmin(err))
    # Smooth ordered midpoints and anchor the first sample exactly to the trunk.
    xyz = gaussian_filter1d(xyz, 5.0, axis=0, mode="nearest")
    xyz += np.exp(-np.arange(len(xyz))[:, None] / 12) * (main[root] - xyz[0])
    xyz[0] = main[root]
    means = [
        float(cKDTree(tr["xy"]).query(project_lps(xyz, cam)[0])[0].mean())
        for cam, tr in zip(cams, traces)
    ]
    return (
        xyz,
        root,
        dict(
            root=root,
            mean_px=means,
            length_model_mm=float(pv.arclength(xyz)[-1]),
            mean_gap_mm=float(gap.mean()),
            max_gap_mm=float(gap.max()),
        ),
    )


def packed(arr):
    return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode()


def trial(cams, observed, reference, marks, native, weight):
    paths = jc.solve_window(cams, observed, reference, marks, length_weight=weight)
    lengths = np.array([pv.arclength(p)[-1] for p in paths])
    metrics = j.distances(paths, cams, native)
    return paths, dict(
        length_weight=weight,
        lengths_model_mm=lengths.tolist(),
        length_sd_model_mm=float(lengths.std()),
        errors=j.summary(metrics),
        per_frame=metrics,
    )


def reconstruction(base, cine, phase, masks):
    cams = [CameraData(**view["camera"]) for view in base["views"]]
    ref = np.asarray(base["path"])
    radii = np.asarray(base["radii"])
    for k in range(2):
        for v, key in [(cine[k], "frames"), (phase["observations"], k)]:
            v[key] = {int(i): x for i, x in v[key].items()}
    times, xy, _ = j.prepare(phase, cine, "best")
    if times[0].tolist() != list(range(18, 25)) or not np.array_equal(times[0] - 4, times[1]):
        raise ValueError("Unexpected frame pairing")
    obs, marks = j.observations_at(phase, cams, times, xy, times[1])
    native = [[np.asarray(v["frames"][i]["trace"]) for i in times[k]] for k, v in enumerate(cine)]
    refined, pose = sm.fit_pose(cams, ref.mean(0), marks)
    trials = {}
    for key, pair, w in [
        ("nominal", cams, 0),
        ("pose", refined, 0),
        ("light", refined, 300),
        ("strong", refined, 5000),
        ("selected", refined, 1200),
    ]:
        paths, stats = trial(pair, obs, ref, marks, native, w)
        trials[key] = stats
        print(key, stats["errors"]["mean_px"], stats["length_sd_model_mm"])
    if pose["held_frame_mm"] >= pose["nominal_mm"] or np.any(
        np.array(stats["errors"]["mean_px"]) >= trials["nominal"]["errors"]["mean_px"]
    ):
        raise ValueError("Review held-frame and native residuals before using this trial")
    payload, main = j.export_fit(times, times[1], refined, paths, obs, marks, radii, native, ref)
    branches = {}
    for t, frame in payload["frames"].items():
        frame["branches"] = {}
        frame["review"] = any(v["frames"][t - 4 * k]["review"] for k, v in enumerate(cine))
        for name, windows in BRANCH.items():
            if t not in windows:
                continue
            if not marks[t - 18][name.lower()]["used"]:
                raise ValueError("Unsupported takeoff")
            seeds = windows[t]
            traces = [
                pv.trace_trunk(sk[t - 4 * k], mask[t - 4 * k], seeds[k])
                for k, (sk, mask) in enumerate(masks)
            ]
            xyz, root, row = branch_fit(refined, paths[t - 18], traces)
            row.update(seeds=seeds, check=verify_tube(xyz, np.full(len(xyz), 0.68)))
            branches.setdefault(name, {})[t] = row
            frame["branches"][name] = dict(
                root=root,
                path=xyz.tolist(),
                projection=[project_lps(xyz, cam)[0].tolist() for cam in refined],
            )
    check_intervals(payload["frames"])
    return payload["frames"], refined, dict(pose=pose, trials=trials, selected=main, branches=branches)


def check_intervals(frames):
    # Browser interpolates branch shape relative to the moving takeoff.
    for name, times in BRANCH.items():
        for t in list(times)[:-1]:
            a, b = [frames[i]["branches"][name] for i in (t, t + 1)]
            for u in np.linspace(0, 1, 33):
                p = (1 - u) * np.array(a["path"]) + u * np.array(b["path"])
                verify_tube(p, np.full(len(p), 0.68))


def run(dest):
    local.require_profile()
    sources = {}

    def read(path, expected=None):
        content, sources[path] = read_bytes_snapshot(path, expected_sha256=expected)
        return content

    cp = json.loads(read(BASE / "checkpoint.json", FROZEN))

    def asset(name):
        return read(BASE / name, cp[name])

    previous = json.loads(asset("report.json"))

    def unpack(filename, name):
        raw = asset(filename).decode("utf8")
        prefix = "window." + name + "="
        if not raw.startswith(prefix) or not raw.endswith(";"):
            raise ValueError("Unexpected input JS format")
        return json.loads(raw[len(prefix) : -1])

    base, cine = unpack("data.js", "RCA"), unpack("cine.js", "CINE")
    phase = json.loads(asset("phase.json"))

    def mask(k, name):
        file = XA / f"series_0{k}/temporal/temporal_{name}_u8.raw"
        return np.frombuffer(read(file, previous["input_sha256"][str(file)]), np.uint8).reshape(
            cine[k - 1]["count"], 512, 512
        )

    masks = [(mask(k, "centerlines"), mask(k, "masks")) for k in [1, 2]]
    frames, cams, fit = reconstruction(base, cine, phase, masks)
    heart = base["heart"]
    v = np.frombuffer(base64.b64decode(heart["vertices"]), "<f4").reshape(-1, 3).astype(float)
    faces = np.frombuffer(base64.b64decode(heart["faces"]), "<u4").reshape(-1, 3)
    raw = [
        np.frombuffer(base64.b64decode(view["raw"]), np.uint8).reshape(view["count"], 512, 512)
        for view in cine
    ]
    edge, rows, geo = sm.drive_surface(v, faces, cams[0], REF_XY, dict(enumerate(raw[0])), 22, PATCHES)
    samples = np.array([r["median_relative_dx_px"] for r in rows])
    lag_r = {k: float(np.corrcoef(samples[:-k], samples[k:])[0, 1]) for k in range(1, 16)}
    # Per-vertex scalar displacement along the S1 horizontal axis. Use the
    # same spline in both displays. Mesh-only playback has no synthetic RCA.
    u = cams[0].u_lps
    x = np.arange(len(edge))
    delta = np.stack([item["delta"] @ u for item in edge.values()])
    tangent = PchipInterpolator(x, delta, axis=0)(x, 1)
    tangent[[0, -1]] = 0.0
    motion = CubicHermiteSpline(x, delta, tangent, axis=0)
    ratios = []
    for t in np.arange(0, len(edge) - 1 + 1 / 16, 1 / 16):
        ratios.append(sm.mesh_quality(v, v + motion(t)[:, None] * u, faces))
    for t, item in edge.items():
        item["delta"] = packed(delta[t])
        item["tangent"] = packed(tangent[t])
    geo["weight"] = packed(geo["weight"])
    shots = [
        {i - 4 * k: base64.b64encode(x[i - 4 * k].tobytes()).decode() for i in frames}
        for k, x in enumerate(raw)
    ]
    shots[0] = {i: base64.b64encode(im.tobytes()).decode() for i, im in enumerate(raw[0])}
    data = dict(
        heart=heart,
        radii=base["radii"],
        frames=frames,
        arc=edge,
        outline=geo,
        shots=shots,
        dt=cine[0]["dt"],
        roi=[20, 76, 70, 203],
        cameras=[{key: v for key, v in cam.to_dict().items() if key != "provenance"} for cam in cams],
    )
    page = {name: asset(name) for name in ["three-local.js", "THREE_LICENSE.txt"]}
    page.update({name: read(WEB / name) for name in ["app.js", "style.css", "index.html"]})
    for module in (
        __file__,
        sm.__file__,
        jc.__file__,
        pv.__file__,
        j.__file__,
        Path(j.__file__).with_name("rca_wire.py"),
        Path(sm.__file__).with_name("geometry.py"),
    ):
        read(Path(module))
    report = dict(
        research_only=True,
        clinical_use=False,
        geometry_accepted=False,
        phase_sync_verified=False,
        independent_accuracy=False,
        patient_true_3d_tre_mm=None,
        edge_identity_verified=False,
        reference=BASE.name,
        frame_index_base=0,
        s1=list(frames),
        s2=[i - 4 for i in frames],
        review_s2=[20],
        reconstruction=fit,
        surface=dict(
            reference_frame=22,
            roi=data["roi"],
            seed_xy=REF_XY.tolist(),
            patches=PATCHES,
            checks=len(ratios),
            min_area_ratio=float(np.min(ratios)),
            max_area_ratio=float(np.max(ratios)),
            lag_correlation=lag_r,
            rows=rows,
            static_left_xy=np.column_stack((geo["base"], geo["y"])).tolist(),
        ),
        limits="Candidate contours and branch identities only. Same-case selection and fitting. No ECG or true camera pose. Background shift is an estimate. XY residuals are in-sample. S1 displacement moves the CT locally along detector u only. No wire mechanics.",
        input_sha256={str(p): s for p, s in sources.items()},
    )
    page["surface.js"] = (
        "window.SURFACE=" + json.dumps(data, allow_nan=False, separators=(",", ":")) + ";"
    ).encode()
    assert_unchanged(sources)
    out = reserve_output([BASE, XA, WEB], dest)
    for name, body in page.items():
        (out / name).write_bytes(body)
    write_json(out / "report.json", report)
    assert_unchanged(sources)
    write_json(out / "checkpoint.json", {p.name: sha256(p) for p in out.iterdir()})
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
