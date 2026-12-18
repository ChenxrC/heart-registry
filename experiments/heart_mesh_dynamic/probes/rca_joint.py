"""Case-specific motion alignment and dual-view provisional reconstruction."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial import cKDTree

from ctdr_pipeline.heart_mesh_motion import branch_phase as bp
from ctdr_pipeline.heart_mesh_motion import joint_cine as jc
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps

# Manual suggestions on the proximal arc and below A, in native XY.
# Do not use the later crossing of A's side branch as an extra takeoff.
# C proximal and D mid trunk. Sequence-specific graph hints, frames ordered from S1 18 or S2 14.
from . import _rca_inputs as local
from .rca_wire import verify_tube

extra = [local.integer_keys(v) for v in local.hint("contacts")] if local.PROFILE else []


def add_side_contacts(phase, payload, centers):
    for k, view in enumerate(payload):
        for i, hints in extra[k].items():
            trace = np.asarray(view["frames"][i]["trace"])
            contacts = list(bp.side_contacts(trace, centers[k][i]))
            for tag, hint in zip(["c", "d"], hints):
                hit = None
                if hint is not None and contacts:
                    error, index = cKDTree(trace[contacts]).query(hint)
                    if error <= 5:
                        hit = trace[contacts[index]].tolist()
                phase["observations"][k][i][tag] = hit


def prepare(phase, payload, name):
    candidate = phase[name]
    t1 = np.arange(candidate["first"], candidate["last"] + 1)
    t2 = t1 + candidate["lag"]
    times = [t1, t2]
    features = phase["observations"]
    signals = [
        np.asarray([features[k][i][tag] for i in times[k]])
        for tag in ("span_px", "bend_height_px")
        for k in (0, 1)
    ]
    warped, metrics = jc.time_map(*signals)
    xy = np.array(
        [
            [jc.ordered_xy(v["frames"][i]["trace"], v["frames"][i]["projection"]) for i in times[k]]
            for k, v in enumerate(payload)
        ]
    )
    metrics.update(s1=t1.tolist(), s2=t2.tolist(), s2_mapped=(warped + t2[0]).tolist())
    return times, xy, metrics


def observations_at(phase, cams, times, xy, mapping):
    first, second = times
    if np.any(np.abs(mapping - second) > 0.5):
        raise ValueError("Closest native frame would differ from displayed pair")
    observed = np.array([xy[0], PchipInterpolator(second, xy[1], extrapolate=False)(mapping)])
    anchors = []
    for j, (source, target) in enumerate(zip(first, mapping)):
        lo, hi = int(np.floor(target)), int(np.ceil(target))
        left, right = phase["observations"]
        current = {}
        for tag in ("c", "a", "d", "b"):
            pts = [left[source].get(tag), right[lo].get(tag), right[hi].get(tag)]
            ok = all(item is not None for item in pts)
            if tag == "a":
                ok &= all(
                    item["proximal_side_support"] for item in [left[source], right[lo], right[hi]]
                )
            two = None if not ok else np.asarray(pts[1]) + (target - lo) * (np.subtract(pts[2], pts[1]))
            current[tag] = jc.screen_contact(cams, observed[:, j], [pts[0], two], ok)
        anchors.append(current)
    return observed, anchors


def distances(paths, cams, native):
    errors = []
    for j, path in enumerate(paths):
        row = []
        for k, cam in enumerate(cams):
            uv, _ = project_lps(path, cam)
            trace = native[k][j]
            distance, idx = cKDTree(trace).query(uv)
            reverse = cKDTree(uv).query(trace)[0]
            row.append(
                dict(
                    mean_px=float(distance.mean()),
                    p95_px=float(np.percentile(distance, 95)),
                    reverse_mean_px=float(reverse.mean()),
                    max_index_reversal=int(np.max(np.maximum.accumulate(idx) - idx)),
                )
            )
        errors.append(row)
    return errors


def summary(rows):
    return {
        key: np.mean([[v[key] for v in row] for row in rows], axis=0).tolist()
        for key in ("mean_px", "reverse_mean_px", "p95_px")
    }


def export_fit(times, mapping, cams, paths, observed, marks, radii, native, reference):
    vel = np.gradient(paths, axis=0)
    vel[[0, -1]] = 0
    spline = CubicHermiteSpline(times[0], paths, vel, extrapolate=False)
    count = 16 * (len(paths) - 1) + 1
    worst = 0.0
    for curve in spline(np.linspace(times[0][0], times[0][-1], count)):
        quality = verify_tube(curve, radii)
        worst = max(worst, quality["max_curvature_radius_product"])
        for cam in cams:
            uv, _ = project_lps(curve, cam)
            if np.any(uv < 0) or np.any(uv > np.asarray(cam.image_hw[::-1]) - 1):
                raise ValueError("Joint display outside image")
    metrics = distances(paths, cams, native)
    frames, rows = {}, []
    for j, (i, path) in enumerate(zip(times[0], paths)):
        if any(view["max_index_reversal"] > 5 for view in metrics[j]):
            raise ValueError("Non-monotone projected path")
        _, gap = pv.midpoint(*cams, observed[0, j], observed[1, j])
        arc = pv.arclength(path)
        used = [tag for tag, mark in marks[j].items() if mark["used"]]
        row = dict(
            s1=int(i),
            s2=int(times[1][j]),
            s2_fit=float(mapping[j]),
            contacts=marks[j],
            metrics=metrics[j],
            length_model_mm=float(arc[-1]),
            ray_gap_mean_mm=float(np.mean(gap)),
            ray_gap_p95_mm=float(np.percentile(gap, 95)),
        )
        frames[int(i)] = dict(
            path=path.tolist(),
            arc=arc.tolist(),
            tangent=vel[j].tolist(),
            s2=row["s2_fit"],
            used=used,
            mean=[v["mean_px"] for v in metrics[j]],
            gap=row["ray_gap_mean_mm"],
            projection=[project_lps(path, cam)[0].tolist() for cam in cams],
        )
        rows.append(row)
    ab_marks = [{tag: contact for tag, contact in m.items() if tag in ("a", "b")} for m in marks]
    ab_paths = jc.solve_window(cams, observed, reference, ab_marks)
    # A change in the depth prior exposes sensitivity, not independent accuracy.
    stronger = jc.solve_window(cams, observed, reference, marks, prior=0.02)

    def sensitivity(other):
        d = np.linalg.norm(paths - other, axis=2)
        return dict(
            mean_model_mm=float(d.mean()),
            max_model_mm=float(d.max()),
            native_errors=summary(distances(other, cams, native)),
        )

    report = dict(
        frames=rows,
        errors=summary(metrics),
        checked_states=count,
        maximum_curvature_radius=worst,
        accepted={tag: sum(m[tag]["used"] for m in marks) for tag in "abcd"},
        depth_range_median_model_mm=[
            float(np.median(np.ptp(paths @ cam.n_lps, axis=0))) for cam in cams
        ],
        without_cd=sensitivity(ab_paths),
        stronger_reference_prior=sensitivity(stronger),
    )
    return dict(frames=frames), report


def reconstruct(phase, payload, base, centers):
    cams = [CameraData(**v["camera"]) for v in base["views"]]
    reference = np.asarray(base["centreline_lps_mm"])
    radii = np.asarray(base["radius_display_mm"])
    add_side_contacts(phase, payload, centers)
    data, results = {}, {}
    for name in ("best", "alternative"):
        times, xy, metrics = prepare(phase, payload, name)
        native = [
            [np.asarray(v["frames"][i]["trace"]) for i in times[k]] for k, v in enumerate(payload)
        ]
        results[name] = dict(time=metrics)
        data[name] = dict(time=metrics)
        for k, v in enumerate(payload):
            old = [np.asarray(v["frames"][i]["path"]) for i in times[k]]
            results[name]["single_s" + str(k + 1)] = summary(distances(old, cams, native))
        for mode in ("fixed", "warp"):
            mapping = np.asarray(metrics["s2_mapped"] if mode == "warp" else metrics["s2"])
            observed, marks = observations_at(phase, cams, times, xy, mapping)
            paths = jc.solve_window(cams, observed, reference, marks)
            export, stats = export_fit(
                times, mapping, cams, paths, observed, marks, radii, native, reference
            )
            data[name][mode] = export
            results[name][mode] = stats
            print(name, mode, stats["errors"]["mean_px"], stats["accepted"])
    metadata = dict(
        method="Frozen cameras. Two-view point-to-ray least squares with spatial and temporal second differences, prior to static path, 501 samples. Conditional model coordinates only.",
        temporal="S1 native clock, monotone S2 frame correction from A-B distance. Fixed endpoints. Source frames unchanged. Omitted-term diagnostic shares normalization and input traces.",
        contacts="Analyst-selected side contacts. Require support in both views, including interpolation brackets, <=4 model mm ray gap and <=5% sample order difference. These exploratory thresholds were selected on this case.",
        limits="No ECG, no verified branch identities, no clinical geometry. Residuals use fitting observations. Depth motion may include calibration error, breathing and global drift.",
        clinical_use=False,
        phase_sync_verified=False,
        geometry_accepted=False,
        independent_accuracy=False,
    )
    return data, dict(**metadata, windows=results)
