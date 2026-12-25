"""Add time-resolved ray integrals of the seven registered G surfaces to the orbit page."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_heart_motion as heart, rca_g_orbit_drr as drr
else:
    import rca_g_heart_motion as heart
    import rca_g_orbit_drr as drr

orbit = heart.orbit
r = orbit.r


def encode(shade):
    ok, img = cv2.imencode(
        ".webp",
        np.clip(np.rint(shade), 0, 255).astype(np.uint8),
        [cv2.IMWRITE_WEBP_QUALITY, 94],
    )
    if not ok:
        raise ValueError("WebP export failed")
    return "data:image/webp;base64," + base64.b64encode(img).decode("ascii")


def contours(h):
    """Silhouettes of each projected structure, including out-of-frame vertices."""
    mask = (cv2.GaussianBlur(h, (7, 7), 1.05) > 1.0).astype("uint8")
    lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for path in lines:
        if abs(cv2.contourArea(path)) < 24:
            continue
        pts = cv2.approxPolyDP(path, 0.85, True).reshape(-1, 2)
        if len(pts) >= 3:
            result.append((pts - [drr.LEFT, drr.TOP]).ravel().tolist())
    return result


def project(meshes, P):
    paths = []
    total = np.zeros((drr.WIDTH, drr.WIDTH), np.float32)
    for v, f in meshes:
        h = heart.raster.thickness(v, f, drr.detector(P), width=drr.WIDTH)
        if np.min(h) < 0 or not np.isfinite(h).all():
            raise ValueError("Invalid ray integral")
        total += h
        paths.append(contours(h))
    # Match the smoothing and visual transfer function of the 57% voxel DRR.
    # All seven solids are projected afresh, without moving any image pixels.
    total = drr.blur(total, 2.0)
    contrast = total * 0.84 + (total - drr.blur(total, 18)) * 2.15
    shade = drr.crop(171.0 - contrast)
    return dict(shade=encode(shade), paths=paths), shade


def build(root):
    folder = root / "rca_g_orbit_01"
    page = orbit.read_page(folder)
    if (
        page["angles"] != orbit.ANGLES
        or page["times"] != r.STEPS.tolist()
        or page.get("anatomy", {}).get("phase") != 57
    ):
        raise ValueError("Expected same-case 57% anatomy on the existing orbit")
    data = r.Data(root)
    cam = orbit.Orbit(data.cams)
    curves = {k: f(r.STEPS) for k, f in data.curves.items()}
    cam.frame(curves, orbit.ANGLES)
    ref, _ = r.p.forest.reference(root)
    for j, a in enumerate(orbit.ANGLES):
        if orbit.segments(ref["M"], curves["M"], cam.camera(a)[0]) != page["paths"][j]:
            raise ValueError("Incompatible pulse motion or camera")
    motion, stats = heart.load(root, curves)
    result = dict(
        labels=[s.name for s in motion.parts],
        views=[],
        mix=motion.mix.round(6).tolist(),
        shift=np.linalg.norm(motion.shift, axis=1).round(3).tolist(),
        gain=0.38,
    )
    qc = {}
    for angle in orbit.ANGLES:
        p = cam.camera(angle)[0]
        first, base = project(motion.at(None), p)
        clips = []
        shifts = []
        previous = None
        changes = []
        for i in range(len(r.STEPS)):
            frame, shade = project(motion.at(i), p)
            clips.append(frame)
            shifts.append(float(np.mean(np.abs(shade - base))))
            if previous is not None:
                changes.append(float(np.mean(np.abs(shade - previous))))
            previous = shade
        if not np.isfinite(changes).all() or min(changes) <= 0.0:
            raise ValueError("Frozen or invalid moving heart")
        qc[angle] = dict(
            reference_change_gray=float(np.mean(shifts)),
            min_temporal_gray=min(changes),
            max_temporal_gray=max(changes),
        )
        result["views"].append(dict(ref=first, frames=clips))
        print(
            "Integrated",
            angle,
            len(clips),
            "steps, reference MAE",
            round(np.mean(shifts), 3),
            flush=True,
        )
    stats.update(
        angles=qc,
        n_frames=len(r.STEPS),
        n_views=len(orbit.ANGLES),
        layers=len(result["labels"]),
        note="CTA shape fit and robust shared displacement from the corresponding 3D RCA. No ECG or independent organ motion ground truth.",
    )
    page["heart"] = result
    orbit.write_page(folder, page)
    (folder / "heart-motion.json").write_text(
        json.dumps(stats, allow_nan=False, indent=2, ensure_ascii=False),
        encoding="utf8",
    )
    print("Ready", stats["gap_after_mm"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=r.p.ROOT)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        build(p.parse_args().root.resolve())
