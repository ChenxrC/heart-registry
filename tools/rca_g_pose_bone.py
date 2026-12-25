"""Blind G background check. Only the first return value of evaluate may be saved."""

import ast
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:  # These definitions are bundled in the server's single stdin job.
    from tools.rca_g_source import locate, meta, pixels, view_header, _load
    from tools.rca_e_bone_cloud import bone_cloud
    from tools.rca_e_bone_fit import eb_reference, eb_map, eb_metrics, eb_solve
    from ctdr_pipeline.heart_mesh_motion.xa_ct_project import _ct_band, _ct_render
    from experiments.heart_mesh_dynamic.probes.shade_rca_ct_server import _ct_camera


def _binding(info, cameras):
    # Match the previously validated crop and both projection models without
    # returning camera geometry or any DICOM identifier from this second job.
    fields = [info[k] for k in ("crop", "levels", "pitch", "phases")]
    for k in (2, 3):
        c = cameras[k]
        fields.append(
            [float(x) for x in (*c["angles"], c["sid"], c["sod"], *c["pitch"])]
        )
        fields.append(int(info["xa"][str(k)]["n"]))
    return hashlib.sha256(json.dumps(fields, allow_nan=False).encode()).hexdigest()


def _summary():
    return dict(
        schema="rca-g-background-v1",
        modalities=["CTA57", "XA"],
        status="unavailable",
        reason=None,
        bone=None,
        views={
            f"S{k}": dict(role="holdout" if k == 4 else "pair", status="not_checked")
            for k in (2, 3, 4)
        },
        pair_passed=False,
        holdout_passed=None,
        passed=False,
        split_shift_mm=None,
        patient_tre_mm=None,
        limitations=[
            "heuristic_mineral_support",
            "shared_rigid_pose",
            "table_motion_unknown",
            "split_repeatability_only",
            "no_vessel_or_phase_fit",
        ],
    )


def _render(v, samples, shift, size=128):
    # _ct_render's nominal depth is 810 - tz + z. Substitute D - tz + z
    # and correct its area weighting from (810/depth)^2 to (D/depth)^2.
    t = np.asarray(shift, dtype=float).copy()
    t[2] += 810.0 - v["sod"]
    return (
        _ct_render(samples, v["detector_focal"], t, size=size) * (v["sod"] / 810.0) ** 2
    )


def eb_image(v, shift, cloud, w, rotation=None, offset=None):
    moved = v["basis"] @ shift
    if offset is not None:
        moved[:2] += offset
    samples = v["samples"]
    if rotation is not None:
        basis = v["basis"] @ Rotation.from_rotvec(rotation).as_matrix()
        samples = (*(cloud @ basis.astype("f").T).T, w)
    return _ct_band(_render(v, samples, moved))


def _background(source, k, cloud, w):
    path, header = source
    h = view_header(header, {}, 8)
    n = int(header.NumberOfFrames)
    if (
        h["flags"]
        or h["series"] != k
        or not 8 <= n <= 150
        or (header.Rows, header.Columns) != (512, 512)
    ):
        raise ValueError("Unsupported cine")
    cam = _ct_camera(path)
    basis = np.array([cam["u"], cam["v"], cam["n"]])
    d = float(header.DistanceSourceToPatient)
    sid = float(header.DistanceSourceToDetector)
    spacing = np.asarray(header.ImagerPixelSpacing, float)
    focal = np.asarray(cam["f"]) / 4.0
    # z is along source-to-detector n. Detector y increases inferiorly.
    if (
        not np.isfinite([sid, d, *spacing, *focal]).all()
        or not sid > d > np.linalg.norm(cloud, axis=1).max() + 105
        or np.any(spacing <= 0)
        or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-6)
        or not np.allclose(np.asarray(cam["source"]) @ basis.T, [0, 0, -d], atol=0.001)
        or not np.allclose(focal * 4, sid / spacing[::-1])
        or cam["series"] != k
    ):
        raise ValueError("Unsupported geometry")
    frames, _, _ = _load(path, dict(n=n, angles=h["angles_deg"]))
    ref = eb_reference(frames)
    del frames
    if any(
        not np.isfinite(r).all() or not m.any() or np.std(r[m]) < 1e-6 for r, m in ref
    ):
        raise ValueError("No background")
    samples = tuple(
        np.ascontiguousarray(x) for x in (*(cloud @ basis.astype("f").T).T, w)
    )
    # Only eb_seeds uses focal/810 to convert candidate mm into detector bins.
    v = dict(
        sod=d,
        basis=basis,
        focal=focal * (810.0 / d),
        detector_focal=focal,
        samples=samples,
        ref=ref,
    )
    wide = _ct_band(_render(v, samples, np.zeros(3), 336))
    v["maps"] = [eb_map(r, m, wide) for r, m in ref]
    return v


def _cloud(stack, pitch):
    hu = np.empty((len(stack), 512, 512), dtype=np.int16)
    for i, (path, h) in enumerate(stack):
        d = pixels(path, h)
        slope, intercept = float(d.RescaleSlope), float(d.RescaleIntercept)
        if (
            d.PhotometricInterpretation != "MONOCHROME2"
            or str(d.get("RescaleType", "HU")).upper() != "HU"
            or not np.isfinite([slope, intercept]).all()
            or slope <= 0
            or d.pixel_array.shape != (512, 512)
        ):
            raise ValueError("Invalid CT encoding")
        hu[i] = np.rint(
            np.clip(d.pixel_array.astype("f") * slope + intercept, -1024, 3500)
        )
    return bone_cloud(hu, pitch)


def _fit(summary, cine, cloud, w):
    views = summary["views"]
    if len(cloud) < 100:
        summary["reason"] = "insufficient_mineral_support"
        return summary, None
    work = {}
    for k in (2, 3, 4):
        row = views[f"S{k}"]
        if k not in cine:
            row["status"] = "missing"
            continue
        try:
            work[k] = _background(cine[k], k, cloud, w)
            row["status"] = "available"
        except Exception:
            row["status"] = "unsupported"
    if not {2, 3}.issubset(work):
        summary["reason"] = "missing_or_unsupported_pair"
        return summary, None
    training = [work[2], work[3]]
    # S4 never contributes a seed, a cost, or a local correction.
    poses = np.stack([eb_solve(training, cloud, w, fold)[1] for fold in (0, 1)])
    if poses.shape != (2, 6) or not np.isfinite(poses).all():
        raise ValueError("Nonfinite fit")
    for k, v in work.items():
        row = views[f"S{k}"]
        try:
            result = eb_metrics(v, cloud, w, *poses)
            if not np.isfinite(list(result.values())).all():
                raise ValueError("Bad metric")
            if k == 4:
                # Early tiles also remain unseen. Never call this training on S4.
                for suffix in ("before", "after"):
                    result["early_" + suffix] = result.pop("train_" + suffix)
            row.update(status="scored", **result)
        except Exception:
            row["status"] = "unscorable"
    pair = summary["bone"]["status"] == "ok" and all(
        views[k].get("passed", False) for k in ("S2", "S3")
    )
    extra = views["S4"].get("passed")
    summary.update(
        status="evaluated",
        pair_passed=pair,
        holdout_passed=extra,
        passed=pair and extra is True,
        split_shift_mm=float(np.linalg.norm(poses[0, :3] - poses[1, :3])),
    )
    if extra is None:
        summary["limitations"].append("no_independent_view")
    return summary, poses


def _remote(root, allowed, extended, binding):
    report = _summary()
    if not extended:
        report["reason"] = "extended_required"
        return report, None
    ct, cine, pitch, hints = locate(root, allowed)
    if not {2, 3}.issubset(cine):
        report["reason"] = "missing_pair"
        return report, None
    cams = {}
    for k in (2, 3):
        h = cine[k][1]
        cams[k] = dict(
            angles=view_header(h, {}, 8)["angles_deg"],
            sid=h.DistanceSourceToDetector,
            sod=h.DistanceSourceToPatient,
            pitch=h.ImagerPixelSpacing,
        )
    info = meta(ct, cine, pitch, hints)
    info["xa"] = {str(k): v for k, v in info["xa"].items()}
    if _binding(info, cams) != binding:
        report["reason"] = "different_source"
        return report, None
    cloud, w, report["bone"] = _cloud(ct[57], pitch)
    return _fit(report, cine, cloud, w)


def _program(args, binding):
    from run_rca_g import program
    from rca_e_dtw import _definitions

    tools = Path(__file__).resolve().parent
    probes = tools.parent / "experiments/heart_mesh_dynamic/probes"
    motion = tools.parent / "ctdr_pipeline/heart_mesh_motion"
    head, marker, tail = program(args).decode().rpartition("try:\n    run_cli(")
    if not marker or not args.extended:
        raise ValueError("Unsupported source")
    call = ast.parse("run_cli(" + tail.splitlines()[0]).body[0].value
    if len(call.args) != 3 or call.keywords:
        raise ValueError("Unsupported arguments")
    params = tuple(ast.literal_eval(a) for a in call.args)
    text = "\n".join(
        [
            head,
            "from scipy.spatial.transform import Rotation",
            _definitions(probes / "shade_rca_ct_server.py", "_ct_camera"),
            _definitions(
                motion / "xa_ct_project.py",
                "_ct_render",
                "_ct_band",
                "_ct_mask",
                "_ct_score",
            ),
            (tools / "rca_e_bone_cloud.py").read_text(encoding="utf8"),
            _definitions(
                tools / "rca_e_bone_fit.py",
                "eb_reference",
                "eb_map",
                "eb_seeds",
                "eb_solve",
                "eb_metrics",
            ),
            _definitions(
                Path(__file__),
                "_binding",
                "_summary",
                "_render",
                "eb_image",
                "_background",
                "_cloud",
                "_fit",
                "_remote",
            ),
            f"""
logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
try:
    report,poses=_remote(*{params!r},binding={binding!r})
    raw=json.dumps(report,separators=(',',':'),allow_nan=False).encode('utf8')
    block=b'' if poses is None else poses.astype('<f8').tobytes()
except Exception:
    raw=b'{{"error":"background_unavailable"}}'
    block=b''
sys.stdout.buffer.write(raw+b'\\n'+block)
sys.stdout.buffer.flush()
""",
        ]
    )
    compile(text, "<background>", "exec")
    return text.encode()


def _check(poses):
    p = np.asarray(poses, dtype=float)
    if (
        p.shape != (2, 6)
        or not np.isfinite(p).all()
        or np.max(abs(p[:, :3])) > 60.0
        or np.max(abs(p[:, 3:])) > np.deg2rad(6.01)
    ):
        raise ValueError("Invalid background pose")
    return p


def evaluate(s):
    """Run separately without changing the original stream. Return QC, ephemeral poses."""
    failure = _summary()
    try:
        args = s["bone_args"]
        if not args.extended:
            failure["reason"] = "extended_required"
            return failure, None
        code = _program(args, _binding(s["meta"], s["cams"]))
        with s["inp"].channel.get_transport().open_session(timeout=30) as chan:
            chan.settimeout(900)
            chan.exec_command(
                "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -u -"
            )
            chan.sendall(code)
            chan.shutdown_write()
            with chan.makefile("rb") as stream:
                raw = stream.read(65536)
            if len(raw) >= 65536 or chan.recv_exit_status() != 0:
                raise ValueError("Unsupported response")
        payload, sep, block = raw.partition(b"\n")
        report = json.loads(payload)
        if (
            not sep
            or set(report) != set(failure)
            or report["schema"] != failure["schema"]
        ):
            raise ValueError("Invalid report")
        if report["status"] == "unavailable" and not block:
            return report, None
        if report["status"] != "evaluated" or len(block) != 96:
            raise ValueError("Invalid fit")
        return report, _check(np.frombuffer(block, "<f8").reshape(2, 6))
    except Exception:
        failure["reason"] = "background_unavailable"
        return failure, None


def projectors(s, private):
    """One frozen projector per complementary split. Input centred XYZ mm."""
    if private is None:
        return []
    import rca_e_projection as proj

    pitch = np.asarray(s["pitch"], float)
    origin = np.asarray(s["private"]["origin_zyx_mm"], float)
    depth, side, width = s["meta"]["crop"]
    levels = s["meta"]["levels"]
    if (
        pitch.shape != (3,)
        or origin.shape != (3,)
        or not np.isfinite([pitch, origin]).all()
        or min(pitch) <= 0
        or side != width
        or levels < depth
        or not np.allclose(pitch, s["meta"]["pitch"])
    ):
        raise ValueError("Invalid cardiac window")
    # Exact inverse of rca_g_source.cardiac and rca_validation_ct._grid.
    start = np.array(
        [
            round((levels - depth) / 2),
            round(256 - side / 2 - 8 / pitch[1]),
            round(256 - side / 2 - 13 / pitch[2]),
        ]
    )
    center = (np.array([levels, 512, 512]) - 1) / 2
    offset = (origin + (start - center) * pitch)[::-1]
    cams = [s["cams"][k] for k in (2, 3)]

    def make(p):
        rotation = Rotation.from_rotvec(p[3:].copy())

        def project(line):
            world = rotation.apply(np.asarray(line, float) + offset) - p[:3]
            return [proj.project(world, c) for c in cams]

        return project

    return [make(p) for p in _check(private)]
