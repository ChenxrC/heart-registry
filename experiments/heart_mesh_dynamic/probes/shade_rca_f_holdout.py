"""Three-view distal-fork hypothesis check using existing approved previews.

No XA or CT files are fetched. Supply camera scalars verified independently
on the source system, in the order of increasing series number. No 3-D model
or click coordinates are saved. Only three cropped comparison PNGs and an
aggregate error summary are emitted to a new local research directory.
"""
import argparse
import io
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_bytes_snapshot, read_json_snapshot, reserve_output, sha256, write_json,
)
from ctdr_pipeline.heart_mesh_motion.xa_curve_fit import _curve_samples
from ctdr_pipeline.heart_mesh_motion.xa_fork_probe import assess, choose, fork_candidates, nearest_audit
from .shade_rca_curves import SCALE, native, preview, segment
from .shade_rca_geometry import geometry_report


def _camera(angles, sid, sod, spacing):
    a, b = np.radians(angles)
    if not np.isfinite([a, b, sid, sod, spacing]).all() or not sid > sod > 0 or spacing <= 0:
        raise ValueError("Bad camera")
    sa, ca, sb, cb = np.sin(a), np.cos(a), np.sin(b), np.cos(b)
    n = np.array([sa, -ca*cb, ca*sb])
    return dict(source=-sod*n, n=n, u=[ca, sa*cb, -sa*sb],
                v=[0., -sb, -cb], sid=sid, f=np.repeat(sid/spacing, 2))


def _load(root, ordinal, label, sid, sod, spacing):
    inventory = root/"rca_server_screen_02"
    source = inventory/"inventory.json"
    index, identity = read_json_snapshot(source)
    frozen = {source: identity}
    keys = sorted(index["available"])
    if len(keys) != len(set(keys)) or not 1 <= ordinal <= len(keys):
        raise ValueError("Invalid inventory selection")
    cases = []
    for path in inventory.glob("headers_*.json"):
        data, frozen[path] = read_json_snapshot(path)
        cases.extend(c for c in data["cases"] if c["case_key"] == keys[ordinal-1])
    case, = cases
    study, = case["xa_studies"]
    rows = {}
    for path in (root/"rca_cta_views_03").glob(label+"_*.png"):
        hit = re.fullmatch(label+r"_S([0-9]+)_F([0-9]+)\.png", path.name)
        if not hit:
            raise ValueError("Unknown image name")
        series, frame = map(int, hit.groups())
        run, = [r for r in study["runs"] if r["series"] == series]
        if (run["flags"] or series in rows or
                frame != 1 + round(.6*(run["frames"]-1))):
            raise ValueError("Unexpected frame or duplicate series")
        raw, frozen[path] = read_bytes_snapshot(path)
        with Image.open(io.BytesIO(raw)) as img:
            if img.size != (240, 240) or img.info or img.format != "PNG" or img.mode != "L":
                raise ValueError("Expected cropped 240 square grayscale PNG")
            rows[series] = dict(series=series, frame=frame, image=np.array(img), run=run)
    if len(rows) != len(sid) or len(rows) != 3:
        raise ValueError("Expected three known series")
    for s, distance in zip(sorted(rows), sid):
        row = rows[s]
        row["camera"] = _camera(row["run"]["angles_deg"], distance, sod, spacing)
    geometry = geometry_report([v["run"] for v in rows.values()])
    best = geometry["best"]
    if not best:
        raise ValueError("Poor angular separation")
    order = sorted(best["baseline"]["series"]) + [best["holdout_series"]]
    assert_unchanged(frozen)
    return [rows[k] for k in order], frozen, best


def _paint(item, hypotheses, held_prediction):
    canvas = cv2.cvtColor(item["image"], cv2.COLOR_GRAY2BGR)
    def trace(line, color):
        for size, shade in [(3, (30, 30, 30)), (1, color)]:
            cv2.polylines(canvas, [np.rint(line).astype(np.int32)], False, shade, size, cv2.LINE_AA)

    primary = hypotheses[0]
    trace(primary["trunk"], (113, 232, 104))
    for leg in primary["arms"]:
        trace(leg, (247, 219, 63))
    for option in hypotheses[1:]:
        pt = tuple(np.int32(np.rint(option["trunk"][0])))
        cv2.circle(canvas, pt, 3, (180, 92, 255), 1, cv2.LINE_AA)
    point = tuple(np.int32(np.rint(primary["trunk"][0])))
    cv2.circle(canvas, point, 5, (20, 40, 56), 3, cv2.LINE_AA)
    cv2.circle(canvas, point, 5, (40, 193, 255), 1, cv2.LINE_AA)
    if held_prediction is not None:
        points = _curve_samples(preview(held_prediction), 37)
        for i in range(0, len(points)-1, 4):
            trace(points[i:i+3], (248, 248, 248))
        cv2.drawMarker(canvas, tuple(np.int32(np.rint(points[0]))),
                       (255, 255, 255), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def measure(items):
    cams = [v["camera"] for v in items]
    order = [v["series"] for v in items]
    candidates = {threshold: [fork_candidates(v["score"], threshold) for v in items]
                  for threshold in (.30, .24, .38)}
    base = candidates[.30]
    if not all(base):
        raise ValueError("No base hypothesis in at least one view")
    picks = [choose(options, "first") for options in base]
    report, fitted = assess(cams, picks, native, branches=True)
    rotations = []
    for indices in ((0, 2, 1), (1, 2, 0)):
        trial_cams = [cams[i] for i in indices]
        selected = [picks[i] for i in indices]
        result, _ = assess(trial_cams, selected, native)
        rotations.append(dict(order=[order[i] for i in indices], stats=result))
    sensitivity = []
    for threshold, variant in candidates.items():
        for rule in ("first", "widest"):
            if threshold == .30 and rule == "first":
                continue
            entry = dict(rule=rule, threshold=threshold, counts=[len(h) for h in variant])
            if all(variant):
                trial = [choose(h, rule) for h in variant]
                entry["root_change_px"] = [
                    float(SCALE*np.linalg.norm(v["trunk"][0]-u["trunk"][0]))
                    for v, u in zip(picks, trial)]
                try:
                    entry["stats"], _ = assess(cams, trial, native)
                except ValueError:
                    entry["status"] = "invalid_geometry"
            else:
                entry["status"] = "unmatched"
            sensitivity.append(entry)
    results = dict(order=order, primary=report, rotations=rotations, sensitivity=sensitivity,
                   nearest_audit=nearest_audit(fitted, items[2]["score"], picks[2], native),
                   observations=[dict(series=v["series"], frame=v["frame"], candidates=len(h),
                                      endpoint_is_anatomical=False)
                                 for v, h in zip(items, base)])
    plots = [_paint(v, h, fitted["projected_after"][2] if i == 2 else None)
             for i, (v, h) in enumerate(zip(items, base))]
    return results, plots


def run(root, model_dir, dest, *, ordinal, label, sid, sod, spacing, frame_ms):
    if not re.fullmatch("[A-Z]", label) or not 0 < frame_ms < 1000:
        raise ValueError("Bad label or clock")
    if dest.resolve().parent != root.resolve():
        raise ValueError("Use the approved research root")
    items, frozen, best = _load(root, ordinal, label, sid, sod, spacing)
    check = root/"rca_curves_01/checkpoint.json"
    model_hash, frozen[check] = read_json_snapshot(check)
    for p in (model_dir/"models.py", model_dir/"ckpt/xcad_4afe3.ckpt", model_dir/"ckpt/fscad_36249.ckpt"):
        frozen[p] = sha256(p)
        if frozen[p] != model_hash["inputs"][p.name]:
            raise ValueError("Unexpected model")
    segment({label: items}, model_dir)
    result, plots = measure(items)
    result.update(schema="xa-fork-hypothesis-v1", label=label, status="exploratory",
                  geometry_updated=False, phase_updated=False, verified_correspondence=False,
                  patient_tre_mm=None, units="512_native_px", model="nominal_patient_x",
                  trunk_sample_preview_px=65, arm_sample_preview_px=24, primary_threshold=.30,
                  physical_ends_matched=False, sid_series_order_mm=sid, sod_mm=sod,
                  pixel_spacing_mm=spacing, frame_time_ms=frame_ms,
                  baseline_min_angle_deg=best["baseline"]["min_angle_deg"],
                  weakest_pair_angle_deg=best["min_angle_deg"])
    assert_unchanged(frozen)
    out = reserve_output(list(frozen), dest)
    for v, plot in zip(items, plots):
        Image.fromarray(plot).save(out/f"S{v['series']}.png")
    assert_unchanged(frozen)
    write_json(out/"summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--ordinal", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--sid", type=float, nargs=3, required=True)
    parser.add_argument("--sod", type=float, required=True)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--frame-ms", type=float, required=True)
    run(**vars(parser.parse_args()))
