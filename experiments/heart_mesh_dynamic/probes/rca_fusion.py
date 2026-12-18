"""Local research demo. Combine S7 contour dynamics with an XA clock, without gating."""

import argparse
import base64
import hashlib
import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pydicom
from scipy.spatial import cKDTree

from ctdr_pipeline.heart_mesh_motion import fused_motion as fm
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
from .rca_wire import verify_tube
from .s2_reanchor import XA

BASE = local.stage("rca_surface")
DR = local.stage("s7_provisional_motion")
WEB = local.WEB / "rca_fusion"
XA_CP = local.pin("surface_checkpoint") if local.PROFILE else "unconfigured"
DR_CP = local.pin("s7_checkpoint") if local.PROFILE else "unconfigured"
MANIFEST = (
    {1: local.pin("s1_manifest"), 2: local.pin("s2_manifest"), 7: local.pin("s7_manifest")}
    if local.PROFILE
    else {}
)
PATCHES = local.integer_keys(local.hint("patches")) if local.PROFILE else {}


def load(read):
    cp = json.loads(read(BASE / "checkpoint.json", XA_CP))
    check = json.loads(read(DR / "checkpoint.json", DR_CP))

    def prior(p, kind="input_sha256"):
        return read(p, check[kind][str(p)])

    def js(blob, prefix):
        if not blob.startswith(prefix) or not blob.endswith(b";"):
            raise ValueError("Expected a frozen JS assignment")
        return json.loads(blob[len(prefix) : -1])

    D = js(read(BASE / "surface.js", cp["surface.js"]), b"window.SURFACE=")
    report = json.loads(read(BASE / "report.json", cp["report.json"]))
    old = local.stage("rca_joint") / "cine.js"
    cine = js(read(old, report["input_sha256"][str(old)]), b"window.CINE=")
    cams = [CameraData(**c, provenance={"source": BASE.name}) for c in D["cameras"]]
    cams.append(
        CameraData(
            **json.loads(
                prior(local.stage("selected_heart_edges_s7") / "selected_camera_unaccepted.json")
            )
        )
    )
    old_dr = local.path("calibration")
    link = json.loads(read(old_dr, local.pin("calibration")))["xa_linkage"]
    with np.load(BytesIO(prior(DR / "reference_mesh.npz", "output_sha256"))) as ct:
        faces = ct["faces"]
        for name, array, dtype in [("vertices", ct["vertices_lps_mm"], "<f4"), ("faces", faces, "<u4")]:
            if not np.array_equal(
                np.frombuffer(base64.b64decode(D["heart"][name]), dtype), array.astype(dtype).ravel()
            ):
                raise ValueError("S7 and RCA surface point order or topology differs")
    with np.load(BytesIO(prior(DR / "ffd_inplane_radial_motion.npz", "output_sha256"))) as mesh:
        samples = mesh["vertices_lps_mm"].astype(float)
        if not np.array_equal(faces, mesh["faces"]) or len(samples) != 7:
            raise ValueError("S7 sequence differs")
        times = mesh["times_seconds"]
    observations = sorted(
        json.loads(prior(local.stage("selected_heart_evidence") / "review_original.json"))[
            "observations"
        ],
        key=lambda o: o["frame_index"],
    )
    if [o["frame_index"] for o in observations] != list(range(7)):
        raise ValueError("Missing S7 observation")
    raw, meta, ids = {}, {}, []
    for k, digest in MANIFEST.items():
        folder = XA / f"series_{k:02d}"
        manifest = json.loads(read(folder / "series_manifest.json", digest))
        src = manifest["source_record"]
        dicom = Path(src["path"])
        if not dicom.is_relative_to(local.path("dicom_dir")) or (
            k == 7 and (Path(link["path"]) != dicom or int(link["series_number"]) != 7)
        ):
            raise ValueError("DR linkage or case differs")
        ds = pydicom.dcmread(BytesIO(read(dicom, src["sha256"])), stop_before_pixels=True)
        ids.append(ds.StudyInstanceUID)
        if (
            ds.SOPInstanceUID != src["sop_instance_uid"]
            or int(ds.SeriesNumber) != k
            or ds.Modality != "XA"
            or not np.isclose(float(ds.FrameTime), D["dt"])
            or src["has_ecg"]
            or ds.get("TriggerTime") is not None
        ):
            raise ValueError("Revisit sequence type or timing")
        meta[k] = dict(
            frames=int(ds.NumberOfFrames),
            dt_ms=float(ds.FrameTime),
            has_ecg=False,
            modality="XA",
            primary=float(ds.PositionerPrimaryAngle),
            secondary=float(ds.PositionerSecondaryAngle),
        )
        if k == 7:
            buf = prior(folder / "cine_u8.raw")
        else:
            buf = base64.b64decode(cine[k - 1]["raw"], validate=True)
            if buf != read(folder / "cine_u8.raw"):
                raise ValueError("XA source differs from selected input")
        raw[k] = np.frombuffer(buf, np.uint8).reshape(meta[k]["frames"], 512, 512)
    if len(set(ids)) != 1 or not np.allclose(times, np.arange(7) * D["dt"] / 1000):
        raise ValueError("Unexpected study or timing")
    for i, o in enumerate(observations):
        if (
            not o["visible_heart_edge_confirmed"]
            or len(o["arcs"]) != 1
            or hashlib.sha256(raw[7][i].tobytes()).hexdigest() != o["frame_sha256"]
        ):
            raise ValueError("Missing or changed S7 frames")
    return D, cine, cams, faces, samples, observations, raw, meta


def prepare(D, cine, cams, raw):
    shifts = [np.array([D["arc"][str(i)]["shift"] for i in range(18, 25)])]
    bg = {}
    for k, r, reference in [(2, range(14, 21), 18), (7, range(7), 3)]:
        records = [sm.background_offset(raw[k][i], raw[k][reference], PATCHES[k]) for i in r]
        offset = np.stack([rec[0] for rec in records])
        bg[k] = dict(shifts=offset.tolist(), patches=PATCHES[k], votes=[rec[1] for rec in records])
        if k == 2:
            shifts.append(offset)
        elif np.any(offset):
            raise ValueError("S7 background not stationary")
    bg[1] = dict(shifts=shifts[0].tolist(), source=BASE.name)
    shifts = np.array(shifts)
    ys = np.arange(110, 201, 10)
    edge = np.full((7, len(ys)), np.nan)
    for t in range(7):
        row = D["arc"][str(t + 18)]
        for x, y in np.array(row["points"]) - row["shift"]:
            edge[t, (y - 110) // 10] = x

    def ordered(k, t):
        fr = cine[k]["frames"][str(t + 18 - 4 * k)]
        return jc.ordered_xy(fr["trace"], fr["projection"]) - shifts[k, t]

    xy = np.array([[ordered(k, t) for t in range(7)] for k in (0, 1)])
    # Estimate a single model-space translation from the two image shifts.
    # Move the artery and its display cameras together to preserve native overlays.
    # Residual disparity stays explicit and is not absorbed by vessel deformation.
    frames, paths, means = {}, [], []
    for i, fr in enumerate(D["frames"].values()):

        def corrected(obj):
            uv = np.array(obj["projection"]) - shifts[:, i, None, :]
            return pv.midpoint(*cams[:2], *uv)[0]

        shift = np.median(corrected(fr) - fr["path"], axis=0)
        path = np.array(fr["path"]) + shift
        moved = [
            replace(
                c,
                source_lps_mm=c.source_lps_mm + shift,
                detector_center_lps_mm=c.detector_center_lps_mm + shift,
            )
            for c in cams[:2]
        ]

        def export(curve):
            return dict(
                path=curve.tolist(), projection=[project_lps(curve, c)[0].tolist() for c in moved]
            )

        new = export(path)
        new.update(
            branches={},
            review=fr["review"],
            shift=shifts[:, i].tolist(),
            offset=shift.tolist(),
            unexplained_px=[
                float(
                    np.linalg.norm(
                        project_lps(path, c)[0] + shifts[k, i] - fr["projection"][k], axis=1
                    ).mean()
                )
                for k, c in enumerate(cams[:2])
            ],
        )
        for key, side in fr["branches"].items():
            branch = np.array(side["path"]) + shift
            root = side["root"]
            if not np.allclose(branch[0], path[root]):
                raise ValueError("Detached branch")
            new["branches"][key] = dict(root=root, **export(branch))
        distances = [
            cKDTree(cine[k]["frames"][str(i + 18 - 4 * k)]["trace"])
            .query(new["projection"][k])[0]
            .mean()
            for k in (0, 1)
        ]
        new["mean"] = [float(q) for q in distances]
        means.append(new["mean"])
        paths.append(path)
        frames[i + 18] = new
    paths = np.stack(paths)
    spline, vel = fm.smooth_spline(paths)
    for i, tangent in enumerate(vel):
        frames[i + 18]["tangent"] = tangent.tolist()
    for t in np.arange(97) / 16:
        verify_tube(spline(t), np.array(D["radii"]))
        a, b = frames[18 + int(np.floor(t))], frames[18 + int(np.ceil(t))]
        for key in set(a["branches"]) & set(b["branches"]):
            u = t % 1
            branch = (1 - u) * np.array(a["branches"][key]["path"]) + u * np.array(
                b["branches"][key]["path"]
            )
            verify_tube(branch, np.full(len(branch), 0.68))
    return frames, paths, xy, edge, ys, bg, means


def encode(array, dtype="<f4"):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode()


def contour(vertices, faces, cam, offset=None):
    # Native-scale overlay only. Avoid treating the edge of the detector as a contour.
    xy = project_lps(vertices if offset is None else vertices - offset, cam)[0]
    lo = np.floor(xy.min(0)).astype(int) - 2
    dims = np.ceil(xy.max(0)).astype(int) - lo + 3
    mask = np.zeros(tuple(dims[::-1]), np.uint8)
    triangles = np.rint(xy - lo).astype(np.int32)[faces]
    for tri in triangles:
        cv2.fillConvexPoly(mask, tri, 1)
    edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge = cv2.approxPolyDP(max(edges, key=cv2.contourArea), 0.85, True)
    return (edge[:, 0, :] + lo).tolist()


def package(ref, series, faces, cams, frames):
    public, quality = {}, {}
    for name, points in series.items():
        spline, velocity = fm.smooth_spline(points)
        ratios = [sm.mesh_quality(ref, spline(t), faces) for t in np.arange(97) / 16]
        payload = []
        for t, (v, slope) in enumerate(zip(points, velocity)):
            offset = np.array(frames[18 + t]["offset"])
            strokes = [contour(v, faces, c, offset if k < 2 else None) for k, c in enumerate(cams)]
            rms = float(np.sqrt(np.mean(np.sum((v - ref) ** 2, axis=-1))))
            payload.append(dict(vertices=encode(v), tangent=encode(slope), outline=strokes, rms=rms))
        quality[name] = dict(
            tested=97,
            area_ratio=[float(np.min(ratios)), float(np.max(ratios))],
            model_rms_mm=[x["rms"] for x in payload],
            peak_mm=float(np.linalg.norm(points - ref, axis=2).max()),
            max_step_mm=float(np.linalg.norm(np.diff(points, axis=0), axis=2).max()),
        )
        public[name] = payload
    return public, quality


def run(dest):
    local.require_profile()
    sources = {}

    def read(p, expected=None):
        raw, sources[p] = read_bytes_snapshot(p, expected_sha256=expected)
        return raw

    D, cine, cams, faces, samples, obs, raw, meta = load(read)
    frames, paths, xy, edge, ys, bg, means = prepare(D, cine, cams, raw)
    ref, series, fit = fm.fit_series(samples, faces, cams[:2], paths, xy, edge, ys)
    series["s7"] = samples
    public, quality = package(ref, series, faces, cams, frames)
    print("held", fit["internal_frame_means"])
    print("quality", quality["joint"])
    print("prior", fit["prior_component_rms_mm"], fit["xa_joint_rms_difference_mm"])
    shots = [
        [encode(raw[k][i], np.uint8) for i in range(start, start + 7)]
        for k, start in [(1, 18), (2, 14), (7, 0)]
    ]
    data = dict(
        heart=dict(vertices=encode(ref), faces=D["heart"]["faces"]),
        dt=D["dt"],
        frames=frames,
        radii=D["radii"],
        shots=shots,
        mean7=encode(np.rint(raw[7].mean(0)), np.uint8),
        motion=public,
        manual=[o["arcs"][0]["xy_px"] for o in obs],
        edge=[D["arc"][str(i)]["points"] for i in range(18, 25)],
        cameras=D["cameras"],
        modes=fit["count"],
        explained=fit["explained"],
        comparison=fit["internal_frame_means"],
    )
    cp = json.loads(read(BASE / "checkpoint.json", XA_CP))
    page = {name: read(BASE / name, cp[name]) for name in ["three-local.js", "THREE_LICENSE.txt"]}
    page.update({name: read(WEB / name) for name in ["index.html", "style.css", "app.js"]})
    for mod in [
        __file__,
        fm.__file__,
        sm.__file__,
        pv.__file__,
        jc.__file__,
        Path(__file__).with_name("rca_wire.py"),
        Path(jc.__file__).with_name("geometry.py"),
    ]:
        read(Path(mod))
    report = dict(
        case=local.CASE,
        research_only=True,
        clinical_use=False,
        phase_sync_verified=False,
        geometry_accepted=False,
        independent_accuracy=False,
        patient_true_3d_tre_mm=None,
        s7_shared_clock=False,
        frame_index_base=0,
        series=meta,
        background=bg,
        source_dr=DR.name,
        source_xa=BASE.name,
        frames=[[i, i - 4] for i in frames],
        vessel_mean_px=np.mean(means, axis=0).tolist(),
        per_frame_vessel_px=means,
        common_shift_model_mm=[fr["offset"] for fr in frames.values()],
        shift_discrepancy_px=[fr["unexplained_px"] for fr in frames.values()],
        motion=fit,
        quality=quality,
        limitations=[
            "Asynchronous S7 shape modes, with unaccepted geometry and bound hits in all seven training frames.",
            "S1/2 pairing remains provisional. The left arc and near-vessel links are proxies, not anatomical correspondences.",
            "Omitted-frame checks exclude those targets from motion fitting. Upstream path estimates share the original window.",
            "Only a local soft constraint, no physical attachment, patient strain, or clinical navigation.",
        ],
        input_sha256={str(k): v for k, v in sources.items()},
    )
    page["fusion.js"] = (
        "window.FUSION=" + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";"
    ).encode()
    assert_unchanged(sources)
    output = reserve_output([DR, BASE, XA, WEB], dest)
    for name, blob in page.items():
        (output / name).write_bytes(blob)
    write_json(output / "report.json", report)
    assert_unchanged(sources)
    write_json(output / "checkpoint.json", {p.name: sha256(p) for p in output.iterdir()})
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
