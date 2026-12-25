"""Build the read-only E XA comparison. No CT phase or manual landmark enters DTW."""
import ast
import json
import math
from pathlib import Path


def _plan(artifacts, ranks):
    # Same inventory order, frame counts and series as run_rca_cardiac_window.
    if list(ranks) != [40]:
        raise ValueError("Expected the E inventory rank only")
    source = Path(artifacts) / "rca_server_screen_02"
    available = sorted(json.loads((source / "inventory.json").read_bytes())["available"])
    case = available[39]
    study, = [study for path in source.glob("headers_*.json")
              for row in json.loads(path.read_bytes())["cases"] if row["case_key"] == case
              for study in row["xa_studies"]]
    runs = {}
    for series, count in ((4, 27), (5, 32)):
        run, = [v for v in study["runs"] if v["series"] == series
                and not v["flags"] and v["frames"] == count]
        angles = list(map(float, run["angles_deg"]))
        if len(angles) != 2 or not all(map(math.isfinite, angles)):
            raise ValueError("Invalid E view")
        runs[str(series)] = dict(key=run["run_key"], n=count, angles=angles)
    return dict(case=case, study=study["study_key"], runs=runs)


def _summary(motions, intervals, describe, match, include_pairs=False):
    """Score anchors only after aligning the complete contrast-visible sequences."""
    descriptors = [describe(m) for m in motions]
    views = {}
    for i, (view, anchor) in enumerate((("S4", 17), ("S5", 20))):
        idx, _, period = descriptors[i]
        m = motions[i]
        views[view] = dict(frames=len(m["power"]), anchor=anchor,
                           frame_ms=round(float(intervals[i]), 4), eligible=len(idx),
                           anchor_eligible=anchor - 1 in idx, stabilized=bool(m["stabilized"]),
                           background_valid=sum(bool(d["ok"]) for d in m["drift"]),
                           recurrence_frames=None if period is None else int(period))

    def compare(skip):
        (ia, a, _), (ib, b, _) = descriptors
        # DTW indexes filtered features, not the source cine. Return 1-based frames.
        pairs = [(int(ia[j]) + 1, int(ib[k]) + 1)
                 for j, k in match(a, b, skip)] if len(ia) and len(ib) else []
        row = dict(skip=skip, count=len(pairs), anchors_paired=(17, 20) in pairs,
                    s4_17_to_s5=dict(pairs).get(17),
                    s5_20_to_s4={y: x for x, y in pairs}.get(20))
        if include_pairs:
            row["pairs"] = pairs
        return row

    return dict(schema="rca-e-dtw-v1", frame_base=1, views=views, baseline=compare(.34),
                sensitivity=[compare(p) for p in (.25, .45)])


def _definitions(path, *names):
    src = path.read_text(encoding="utf8")
    defs = {f.name: f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef)}
    return "\n\n".join(ast.get_source_segment(src, defs[n]) for n in names)


_IMPORTS = """
import hashlib, json, logging, os, re, traceback, warnings
from pathlib import Path
import numpy as np
import pydicom
from scipy.ndimage import affine_transform, gaussian_filter, shift as nd_shift
from scipy.signal import fftconvolve
"""

_ENTRY = """
def compare_e(root, plan):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    def selected(folder):
        prefix = re.match(r"^[0-9]+", folder.name)
        return prefix and _key("registry-research-v1:" + prefix[0]) == plan["case"]
    folder, = [p for p in Path(root).iterdir()
               if not p.is_symlink() and p.is_dir() and selected(p)]
    paths = _locate(folder, plan)
    motions, intervals = [], []
    for s in ("4", "5"):
        frames, _, dt = _load(paths[s], plan["runs"][s])
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid XA frame interval")
        motion, _ = motion_summary(frames, [], [])
        del frames
        motions.append(motion)
        intervals.append(dt)
    return _summary(motions, intervals, visible_motion, partial_dtw, include_pairs)

try:
    print(json.dumps(compare_e(root, plan), allow_nan=False))
except Exception as exc:
    print(json.dumps(dict(error=type(exc).__name__, location=[
        (f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)])))
"""


def build_code(artifacts, remote_root, ranks, *, include_pairs=False):
    """Return stdin code for collect_rca_cine_signals.execute_known_host."""
    plan = _plan(artifacts, ranks)
    repo = Path(__file__).resolve().parents[1]
    motion = repo / "ctdr_pipeline/heart_mesh_motion"
    probes = repo / "experiments/heart_mesh_dynamic/probes"
    code = "\n\n".join([
        _IMPORTS,
        _definitions(probes / "shade_rca_cine_server.py", "_key", "_locate", "_load"),
        _definitions(motion / "xa_background_control.py", "_bg_surface", "_bg_vote"),
        _definitions(motion / "xa_landmark_tracker.py", "_xa_dark_motion"),
        _definitions(motion / "xa_cine_signals.py", "_drift", "motion_summary"),
        _definitions(motion / "xa_phase_compare.py", "visible_motion"),
        _definitions(repo / "tools/xa_cardiac_phase.py", "partial_dtw"),
        _definitions(Path(__file__), "_summary"),
        f"root={str(remote_root)!r}\nplan={plan!r}\ninclude_pairs={bool(include_pairs)!r}",
        _ENTRY,
    ])
    compile(code, "<e-xa>", "exec")
    return code
