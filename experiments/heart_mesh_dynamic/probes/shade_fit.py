"""Render segmented x-ray contributions and estimate local CT motion from S7 alone."""

import argparse
from functools import partial
from pathlib import Path
import cv2
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf, shadow_drr as sd
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from ctdr_pipeline.heart_mesh_motion.ray_drr import RayDRR, affine
from .fixed_inputs import Inputs, local
from .fixed_motion import observations, read_stage
from .next_calibrate import get_labels
from .shade_evidence import evaluate


def gradients(render):
    # Blur at the registration scale before FD, since tri-linear interpolation is piecewise linear.
    q = np.array([1.21, -2.73, 0.55, -0.25])
    val = render(q, n=160, step=1.6)
    errors = []
    for axis, delta in enumerate(0.02 * np.eye(4)):
        fd = (
            render(q + delta, n=160, step=1.6)[0]
            - render(q - delta, n=160, step=1.6)[0]
        ) / 0.04
        a = bf.blur(val[axis + 1], 1.5)
        b = bf.blur(fd, 1.5)
        errors.append(float(np.linalg.norm(a - b) / np.linalg.norm(b)))
    if max(errors) > 0.08:
        raise ValueError(f"Bad gradients {errors}")
    return errors


def spatial(raw, mask, images):
    met = [bf.make_metric(x, mask, 512, (2.8, 16.0)) for x in raw]
    return {
        k: [
            m.value_grad(f)[0]
            for m, f in zip(met, np.broadcast_to(im, raw.shape), strict=True)
        ]
        for k, im in images.items()
    }


def estimate(render, raw, train, hold, full):
    independent = np.stack([sd.independent(render, f, train) for f in raw])
    base = independent.mean(0)
    common = render(base)[0]
    scale = sd.gain(raw.mean(0), common, train)
    delta = np.stack(
        [sd.relative(render, base, f - raw.mean(0), train, scale) for f in raw]
    )
    q = base + sd.smooth(delta - delta.mean(0))
    adj = np.stack([render(x)[0] for x in q])
    original = dict(original=full, common=common, adjusted=adj)
    pred = -scale * (adj - adj.mean(0))
    signal = raw - raw.mean(0)
    spatial_scores = {}
    temporal = {}
    for name, mask in [("train", train), ("held", hold)]:
        spatial_scores[name] = spatial(raw, mask, original)
        temporal[name] = sd.motion_scores(signal, pred, mask)
    temporal["shifted_held"] = [
        sd.motion_scores(signal, np.roll(pred, k, axis=0), hold)
        for k in range(1, len(q))
    ]
    print("Common", base, "Motion", temporal["held"], flush=True)
    # Fixed, previously estimated camera. Refitting excludes the target from all soft tissue variables.
    rows = []
    target = []
    predictions = []
    for i in range(1, len(raw) - 1):
        mean_q, _ = sd.omit(independent, i)
        ref = render(mean_q)[0]
        avg = np.delete(raw, i, axis=0).mean(0)
        gain = sd.gain(avg, ref, train)
        dx = [
            sd.relative(render, mean_q, raw[j] - avg, train, gain)
            for j in (i - 1, i + 1)
        ]
        proposal = mean_q + np.mean(dx, axis=0)
        sim = render(proposal)[0]
        target.append(raw[i] - avg)
        predictions.append(-gain * (sim - ref))
        scores = sd.motion_scores(target[-1:], predictions[-1:], hold)
        rows.append(
            dict(
                index=i,
                base=mean_q.tolist(),
                predicted=proposal.tolist(),
                gain=gain,
                **scores,
            )
        )
    temporal["omit"] = dict(rows=rows, **sd.motion_scores(target, predictions, hold))
    print(
        "Omit",
        temporal["omit"]["static_rmse"],
        temporal["omit"]["motion_rmse"],
        flush=True,
    )
    # Report sensitivity to the active vertical bound. Never select an offset on held pixels.
    sweep = []
    for dy in (-15.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0):
        offset = base.copy()
        offset[1] = dy
        img = render(offset)[0]
        sweep.append(
            dict(
                down_mm=dy,
                **{
                    name: float(np.mean(spatial(raw, mask, dict(probe=img))["probe"]))
                    for name, mask in [("train", train), ("held", hold)]
                },
            )
        )
    return (
        dict(
            independent=independent.tolist(),
            base=base.tolist(),
            scale=scale,
            deltas=delta.tolist(),
            q=q.tolist(),
            limits=[8, 15, 3, 3],
            bounds_hit=np.isclose(abs(independent), [8, 15, 3, 3], atol=0.001)
            .sum(0)
            .tolist(),
            spatial=spatial_scores,
            temporal=temporal,
            vertical_sensitivity=sweep,
        ),
        q,
        common,
        adj,
        pred,
    )


def layers(rho, labels, w, af, cam, p, sod, q):
    for mask in [((labels > 0) & (labels <= 5)), (labels > 5)]:
        with sd.LocalDRR(rho * mask, w, *af) as renderer:
            project = partial(renderer.render, cam, p, center=sod)
            yield project(np.zeros(4))[0], np.stack([project(qi)[0] for qi in q])


def export_ct(ct, hu, w, af, p, B, q, out):
    """Export actual resampled HU subvolumes and exact CT-space field specification."""
    m, b = af
    box = ndi.find_objects((w > 0).astype("u1"))[0]
    box = tuple(slice(s.start - 2, s.stop + 2) for s in box)
    origin = np.array([s.start for s in box][::-1])
    block = w[box].copy()

    def save(a, name):
        image = sitk.GetImageFromArray(a)
        image.SetDirection(ct.GetDirection())
        image.SetSpacing(ct.GetSpacing())
        image.SetOrigin(ct.TransformIndexToPhysicalPoint(origin.tolist()))
        sitk.WriteImage(image, str(out / name), True, 1)

    save(block, "support.nii.gz")
    save(hu[box], "ct_ref.nii.gz")
    # Store only active indices, splitting into small groups to bound memory.
    pts = np.column_stack(np.nonzero(block))
    cut = int(round((m @ p + b)[2] - origin[2]))

    def section(a):
        return np.clip((a[cut].astype("f4") + 260.0) * 0.425, 0, 255).astype("u1")

    slices = [section(hu[box])]
    for index, params in enumerate(q):
        moved = hu[box].copy()
        for start in range(0, len(pts), 300000):
            sub = pts[start : start + 300000]
            idx = sub[:, ::-1] + origin
            xyz = (idx - b) @ np.linalg.inv(m).T
            shift = sd.factors(xyz, block[tuple(sub.T)], p, B, params)
            src = idx - shift @ m.T
            moved[tuple(sub.T)] = ndi.map_coordinates(
                hu, src[:, ::-1].T, order=1, cval=-1024
            )
        save(moved, f"ct_f{index:02d}.nii.gz")
        slices.append(section(moved))
    return np.stack(slices), dict(
        crop_origin_xyz_index=origin.tolist(),
        crop_size_xyz=list(block.shape[::-1]),
        slice_z_index=int(cut + origin[2]),
        spacing_mm=list(ct.GetSpacing()),
        basis=B.tolist(),
        pivot_lps_mm=p.tolist(),
        lps_to_ijk=[m.tolist(), b.tolist()],
    )


def run(joint, seg, out):
    cv2.setNumThreads(1)
    d = Inputs()
    s, cp = read_stage(d, joint)
    cam = CameraData(**s["views"]["7"]["camera"])
    ct = d.ct()
    ct_path = local.path("depth") / "ct_series4_native_geometry.nii.gz"
    record = d.load(seg / "report.json")
    im, labels = get_labels(seg, ct_path)
    d.sources[seg / "labels.nii.gz"] = record["output_sha256"]
    if (
        not im.IsSameImageGeometryAs(ct)
        or set(np.unique(labels)) != set(range(8))
        or record["input_sha256"] != d.pins[ct_path]
    ):
        raise ValueError("Changed label mapping / geometry")
    if (
        not s["reflect_x"]
        or len(d.raw[7]) != 7
        or any(np.any(d.offset[7][i]) for i in range(7))
    ):
        raise ValueError("Expected mirrored S7 with fixed background")
    raw = d.raw[7].astype("f4")
    meta = d.meta[7]
    if meta["photometric_interpretation"] != "MONOCHROME2" or not np.isclose(
        meta["frame_time_ms"], 133.333
    ):
        raise ValueError("Incompatible S7 intensity / frame timing")
    p = d.template["vertices_lps_mm"].mean(0)
    sod = meta["source_to_patient_mm"]
    hu = sitk.GetArrayFromImage(ct)
    rho = np.clip(1 + hu.astype("f4") * 0.001, 0, 2.5)
    af = affine(ct)
    B = sd.basis(cam)
    w = sd.support(hu, labels, ct.GetSpacing())
    with RayDRR(rho, *af) as ref:
        full = ref.render(cam, p, 512, 0.8, sod)[0][:, ::-1].copy()
    with sd.LocalDRR(rho, w, *af) as renderer:
        render = partial(renderer.render, cam, p, center=sod)
        diff = float(np.max(np.abs(full - render(np.zeros(4))[0])))
        if diff > 0.001:
            raise ValueError("Zero warp inconsistent")
        fd = gradients(render)
        print("Identity", diff, "FD", fd, flush=True)
    with sd.LocalDRR(rho * ((labels > 0) & (labels <= 5)), w, *af) as ref:
        card = ref.render(cam, p, np.zeros(4), center=sod)[0]
    train, hold = sd.split(card)
    with sd.LocalDRR(rho, w, *af) as renderer:
        render = partial(renderer.render, cam, p, center=sod)
        result, q, common, adj, pred = estimate(render, raw, train, hold, full)
        known = np.array([2.0, -5.0, 0.8, -0.4])
        test = sd.independent(render, 255.0 - 0.7 * render(known)[0], train)
        result["self_check"] = dict(known=known.tolist(), estimated=test.tolist())
    (card, ac), (vs, av) = layers(rho, labels, w, af, cam, p, sod, q)
    check = sd.full_checks(w, af, p, B, q)
    if min(row["sampled_det_min"] for row in check) <= 0:
        raise ValueError("Warp folding")
    arcs, _, _ = observations(d, [(22, 18)])
    evidence = evaluate(arcs, raw, full, card, vs, adj, ac, av)
    if evidence["n_valid"] != len(raw):
        raise ValueError("Bad shadow trace")
    d.verify()
    out = reserve_output(list(d.sources), out)
    slices, geometry = export_ct(ct, hu, w, af, p, B, q, out)
    np.savez_compressed(
        out / "images.npz",
        raw=d.raw[7],
        full=full,
        card=card,
        vessels=vs,
        common=common,
        adjusted=adj,
        adjusted_card=ac,
        adjusted_vessels=av,
        train=train,
        held=hold,
        pred=pred,
        slices=slices,
    )
    report = dict(
        camera_sha=cp["report.json"],
        ct_sha=record["input_sha256"],
        labels_sha=record["output_sha256"],
        manual_sha=local.pin("s7_review"),
        frame_ms=meta["frame_time_ms"],
        ecg=meta["has_ecg"],
        source_counts=[int(train.sum()), int(hold.sum())],
        max_zero_difference=diff,
        gradient_relative_l2=fd,
        jacobian=check,
        sample_size=int(np.count_nonzero(w)),
        geometry=geometry,
        fit=result,
        arcs=[a.tolist() for a in arcs],
        evidence=evidence,
    )
    d.verify()
    write_json(out / "report.json", report)
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})
    print("Complete", out.name, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for label in ("joint", "seg", "out"):
        a.add_argument(label, type=Path)
    run(**vars(a.parse_args()))
