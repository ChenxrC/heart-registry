"""Project G's verified cardiac CT into the same detectors as the moving tree.

All 3-D data stay in RAM. The detector is a larger window on the original
image plane, with no changes of pose, scale or per-frame translation.
"""

import base64
import json
import cv2
import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_orbit as orbit
else:
    import rca_g_orbit as orbit

WIDTH = 520
LEFT = 75
TOP = 97


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def decompose(ct, labels, spacing):
    """Water-equivalent proxy, extra skeletal contrast and heart occupancy.

    Average 2x2 within each 57% axial plane, keeping the voxel centre shift.
    Discard iodine-specific bright signal in favour of a weak blood-pool
    contrast. The posterior mineral estimate is a display aid, not a label.
    """
    if (
        labels.shape != ct.shape
        or ct.shape != (224, 512, 512)
        or not np.array_equal(np.unique(labels), np.arange(8))
    ):
        raise ValueError("Require full G57 grid and all seven organ labels")
    step = np.array([1, 2, 2])
    pitch = spacing * step
    shape = np.array(ct.shape) // step
    a = np.empty(shape, dtype="f")
    for i, im in enumerate(ct):
        a[i] = cv2.resize(
            im.astype("f"), (shape[2], shape[1]), interpolation=cv2.INTER_AREA
        )
    z, y, x = [
        (np.arange(n, dtype="f") - (n - 1) / 2) * float(h)
        for n, h in zip(shape, pitch, strict=True)
    ]
    radial = np.hypot(y[:, None], x[None, :])
    taper = smoothstep((min(shape[1:] * pitch[1:]) / 2 - 0.65 - radial) / 8)
    window = (
        smoothstep((shape[0] * pitch[0] * 0.5 - np.abs(z) - 0.35) / 8)[:, None, None]
        * taper
    ).astype("f")
    # Erode the outer truncation boundary smoothly in all tissue channels.
    heart = np.empty_like(a)
    pool = np.empty_like(a)
    for i, label in enumerate(labels):
        for target, limit in ((heart, 0), (pool, 1)):
            target[i] = cv2.resize(
                (label > limit).astype("f"),
                (shape[2], shape[1]),
                interpolation=cv2.INTER_AREA,
            )
    avoid = ndi.maximum_filter(heart, size=7) > 0
    heart = ndi.gaussian_filter(heart, 1.0)
    # Conservatively select the dominant posterior column outside heart and aorta.
    hu = ndi.gaussian_filter(a, 0.7)
    posterior = (y[:, None] > 30) & (np.abs(x[None, :]) < 45)
    components, count = ndi.label((hu > 235) & (~avoid) & posterior)
    sizes = np.bincount(components.ravel())
    if not count:
        raise ValueError("Missing posterior mineral signal")
    core = components == (1 + np.argmax(sizes[1:]))
    axial = np.count_nonzero(core.any(axis=(1, 2)))
    if axial < 0.60 * len(ct):
        raise ValueError("Insufficient posterior column")
    near = ndi.maximum_filter(core, size=11)
    # Other bright structures may contain contrast; do not assign them to bone.
    vicinity = ndi.gaussian_filter(near.astype("f"), 0.9)
    mineral = vicinity * (~avoid) * np.clip((a - 120.0) * 0.001, 0, 1.6)
    # Suppress the contrast bolus in vessels and chambers. Smooth the small
    # unlabelled high-HU structures to avoid a second static enhanced RCA.
    soft = np.clip(1.0 + a * 0.001, 0, 1.08)
    high = (hu > 175) & (~near) & (heart < 0.45)
    broad = ndi.gaussian_filter(soft, 4.0)
    blend = ndi.gaussian_filter(ndi.maximum_filter(high, size=5).astype("f"), 1.2)
    soft += blend * (broad - soft)
    pool = ndi.gaussian_filter(pool, 1.2)
    soft += 0.065 * pool
    result = np.stack([window, soft * window, mineral * window, heart * window]).astype(
        "f"
    )
    return (
        result,
        pitch,
        spacing * (step - 1) / 2,
        dict(posterior_span_slices=int(axial)),
    )


def detector(P):
    return np.array([[1, 0, LEFT], [0, 1, TOP], [0, 0, 1.0]]) @ P


def rays(P, width):
    """Unit rays through integer pixel centres in the orbit LPS frame."""
    pinv = np.linalg.inv(P[:, :3])
    source = -pinv @ P[:, 3]
    y, x = np.indices((width, width))
    dirs = np.stack([x, y, np.ones_like(x)], -1) @ pinv.T
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    if not (np.isfinite(dirs).all() and np.all(dirs @ P[2, :3] > 0)):
        raise ValueError("Invalid pinhole")
    return source, dirs


def integrate(volume, origin, pitch, P, width=WIDTH, step=0.48):
    """Perspective ray integrals, in mm. origin and pitch are full-grid ZYX."""
    import torch
    import torch.nn.functional as F

    source, dirs = rays(P, width)
    extent = (np.array(volume.shape[-3:]) - 1) * pitch
    center = (extent * 0.5 - origin)[::-1]
    half = np.linalg.norm(extent) * 0.5 + 2 * step
    middle = np.linalg.norm(center - source)
    if middle <= half or step <= 0:
        raise ValueError("Invalid distance range")
    scale = 2.0 / extent[::-1]
    offset = ((source - center) * scale).astype("f")
    rate = (dirs * scale).astype("f")
    start = torch.as_tensor(offset, device=volume.device)
    slope = torch.as_tensor(rate, device=volume.device)
    dist = torch.arange(
        middle - half, middle + half, step, device=volume.device, dtype=torch.float32
    )
    total = torch.zeros((volume.shape[1], width, width), device=volume.device)
    for d in dist.split(24):
        grid = torch.addcmul(start, slope, d[:, None, None, None])
        total += F.grid_sample(
            volume,
            grid[None],
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0].sum(1)
    return total.cpu().numpy() * step


def project(state):
    import torch

    r = orbit.r
    data = r.Data(state["root"])
    curves = {k: f(r.STEPS) for k, f in data.curves.items()}
    cam = orbit.Orbit(data.cams)
    cam.frame(curves, orbit.ANGLES)
    array, pitch, shift, stats = decompose(state["ct"], state["mask"], state["pitch"])
    print("Volume layers", array.shape, stats, flush=True)
    volume = torch.from_numpy(array).unsqueeze(0).to("cuda")
    del array
    beams = []
    for angle in orbit.ANGLES:
        p = cam.camera(angle)[0]
        beams.append(integrate(volume, state["origin"] - shift, pitch, detector(p)))
        print("Integrated", angle, np.round(beams[-1].max(axis=(1, 2)), 1), flush=True)
    return dict(beams=beams, stats=stats, span=cam.span, curves=curves, cam=cam)


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def display(q):
    support, soft, bone, heart = q
    roll = smoothstep(support / 55)
    mass = soft - 0.79 * support
    tonal = mass * 0.87 + (mass - blur(mass, 28)) * 2.5 + (mass - blur(mass, 4)) * 5.0
    b = bone * 2.1 + (bone - blur(bone, 16)) * 2.85 + (bone - blur(bone, 3)) * 4.3
    h = heart * 0.84 + (heart - blur(heart, 18)) * 2.15
    # Local contrast display, not calibrated x-ray exposure. Use the same
    # transfer throughout the sweep. Overscan only supports the spatial filters.
    full = 145 - tonal * roll - b
    full = np.where(full > 210, 210 + 40 * np.tanh((full - 210) / 40), full)
    return {"full": np.maximum(full, 34.0), "bone": 164.0 - 2.1 * b, "organ": 171.0 - h}


def crop(layer):
    return layer[TOP : TOP + orbit.SIZE, LEFT : LEFT + orbit.SIZE]


def encode(im):
    """Lossless background; recompositing does not re-encode the cached vessels."""
    ok, encoded = cv2.imencode(".png", np.round(im).clip(0, 255).astype("uint8"))
    if not ok:
        raise RuntimeError("Failed to encode projection")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def attach(state, source):
    folder = state["root"] / "rca_g_orbit_01"
    body = orbit.read_page(folder)
    if (
        body["angles"] != orbit.ANGLES
        or body["times"] != orbit.r.STEPS.tolist()
        or abs(source["span"] - body["span"]) > 1e-6
    ):
        raise ValueError("Mismatch with existing study")
    ref, _ = orbit.r.p.forest.reference(state["root"])
    layers = []
    per_angle = {}
    maxerr = 0.0
    for j, (angle, q) in enumerate(zip(orbit.ANGLES, source["beams"], strict=True)):
        p = source["cam"].camera(angle)[0]
        trunk = source["curves"]["M"]
        if orbit.segments(ref["M"], trunk, p) != body["paths"][j]:
            raise ValueError("Vessel pixel coordinates changed")
        xy = orbit.r.p.graph.project(detector(p), trunk) - [LEFT, TOP]
        err = np.abs(xy - orbit.r.p.graph.project(p, trunk)).max()
        maxerr = max(float(err), maxerr)
        if err > 1e-6 or not np.isfinite(q).all():
            raise ValueError("Inconsistent detector mapping")
        frames = {k: crop(im) for k, im in display(q).items()}
        layers.append({k: encode(im) for k, im in frames.items()})
        per_angle[angle] = dict(
            support_fraction=float(np.mean(crop(q[0]) > 1.0)),
            posterior_fraction=float(np.mean(crop(q[2]) > 0.75)),
            organ_fraction=float(np.mean(crop(q[3]) > 1.0)),
            full_std=float(np.std(frames["full"])),
        )
    stats = dict(
        phase=57,
        dimensions_mm=(state["pitch"] * state["ct"].shape).round(2).tolist(),
        grid=state["grid"],
        **source["stats"],
        max_detector_error_px=maxerr,
        by_angle=per_angle,
        motion="static background, dynamic vessel",
        validation="same-grid consistency, not measured XA registration",
    )
    body["anatomy"] = dict(
        images=layers,
        phase=57,
        neutral=round(orbit.BG * 255),
        angles=body["angles"],
        span=body["span"],
    )
    orbit.write_page(folder, body)
    (folder / "anatomy.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False), encoding="utf8"
    )
    print(
        "Anatomy added", len(layers), "directions. Detector check:", maxerr, flush=True
    )


def build(state):
    with threadpool_limits(limits=1):
        attach(state, project(state))
