"""Recover a new, reproducible E centreline from the authorized review outlines.

Only the visible segment is constrained by the raster. Extend on native CTA
signal alone, before comparing to XA. No patient geometry is persisted.
"""

import json

import numpy as np
import rca_e_cine as cine
import rca_e_phase as phase
import rca_tube_probe as tube
import scipy.ndimage as nd
from PIL import Image
from rca_e_bone_review import projector
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric


def raster(base, ph):
    grids = [[], []]
    for j in range(61):
        inside = 26 <= j <= 34
        f = (
            base
            / ("rca_e_cine_01" if inside else "rca_e_cine_61")
            / f"mark_p{ph}_{j - 26 if inside else j}.png"
        )
        with Image.open(f) as im:
            g = np.asarray(im)[48:416, 34:402, :3]
        for i, c in enumerate(([32, 221, 198], [255, 165, 34])):
            a = np.all(g == c, axis=2)
            grids[i].append(nd.binary_fill_holes(a))
    return [np.stack(v) for v in grids]


def axes(mask, pitch):
    box = nd.find_objects(mask.astype("B"))[0]
    mask = mask[box]
    origin = np.array([k.start for k in box])
    d = nd.distance_transform_edt(mask, sampling=pitch)
    s = tuple(np.unravel_index(d.argmax(), d.shape))
    solver = MCP_Geometric(
        np.where(mask, 1 + 0.12 / (0.1 + d) ** 2, np.inf), sampling=tuple(pitch)
    )
    for _ in range(3):
        dist, _ = solver.find_costs([s])
        s = tuple(
            np.unravel_index(np.where(np.isfinite(dist), dist, -1).argmax(), dist.shape)
        )
    line = (np.array(solver.traceback(s)) + origin) * pitch
    return tube.arc(nd.gaussian_filter1d(line, 2.0, axis=0), 0.72)


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def locate(s):
    """Register reviewed slice raster to the native cardiac crop without storing its index."""
    folder = s["artifacts"] / "rca_e_cine_01"
    vol = s["vol"][74]
    with Image.open(folder / "p74_4.png") as im:
        image = np.asarray(im)[48:416, 34:402]
    r = np.arange(100, 271, 6)
    stamp = vol[:, r[:, None], r]
    code = np.clip((stamp.astype("f") + 120) * (255.0 / 850.0), 0, 255).astype(np.uint8)
    (k,) = np.flatnonzero(np.all(code == image[r[:, None], r], axis=(1, 2)))
    for ph in (67, 74, 81):
        images = []
        for j in range(9):
            with Image.open(folder / f"p{ph}_{j}.png") as im:
                images.append(np.array(im))
        cine.compare_crop(np.stack(images), s["vol"][ph][k - 4 : k + 5])
    return int(k - 30)


def templates(s):
    start = locate(s)
    masks = raster(s["artifacts"], 74)
    pitch = s["pitch"]
    main, side = [axes(m, pitch) for m in masks]
    # Orient by the one clipped end, then point the side arm away from its root.
    if main[0, 0] < main[-1, 0]:
        main = main[::-1]
    if (
        main[-1, 0] > 1.0
        or main[0, 0] < 5.0
        or not masks[0][0].any()
        or masks[0][-1].any()
    ):
        raise ValueError("Ambiguous boundary")
    if cKDTree(main).query(side[[0, -1]])[0].argmin():
        side = side[::-1]
    shift = np.array([start * pitch[0], 0.0, 0.0])
    return main + shift, side + shift, start


def extend(vol, pitch, main, start, threshold):
    """Find the longest enhanced tubular continuation from the distal crop exit."""
    # Search beyond the lower boundary only; never return along the observed trunk.
    lo = np.maximum(0, np.floor((main[-1] - 50) / pitch).astype(int))
    hi = np.minimum(vol.shape, np.ceil((main[-1] + 50) / pitch).astype(int) + 1)
    hi[0] = start + 6
    box = tuple(map(slice, lo, hi))
    hu = nd.gaussian_filter(vol[box].astype("f"), 0.25 / pitch)
    depth = nd.distance_transform_edt(hu >= threshold, sampling=pitch)
    seeds = np.rint(main[-1] / pitch).astype(int) - lo
    labels, _ = nd.label((depth > 0) & (depth <= 3.2), np.ones((3, 3, 3)))
    # Restrict to a connected, high-signal component next to the review cut.
    at = np.argwhere(labels > 0)
    begin = tuple(at[np.linalg.norm((at - seeds) * pitch, axis=1).argmin()])
    if np.linalg.norm((np.array(begin) - seeds) * pitch) > 1.8:
        raise ValueError("Unsupported cut")
    ok = labels == labels[begin]
    local = nd.find_objects(ok.astype(np.uint8))[0]
    origin = np.array([b.start for b in local])
    mask = ok[local]
    values = hu[local]
    d = depth[local]
    weight = 1.0 + 0.65 / (d + 0.16) + (0.004 * np.maximum(0, 265 - values)) ** 2
    cost = np.where(mask, weight, np.inf)
    solver = MCP_Geometric(cost, sampling=tuple(pitch))
    first = tuple(np.asarray(begin) - origin)
    distances, _ = solver.find_costs([first])
    # Prefer long tubular continuations. Disallow single-voxel spikes as endpoints.
    reach = np.where((d >= 0.6) & mask & np.isfinite(distances), distances, -1.0)
    end = tuple(np.unravel_index(reach.argmax(), reach.shape))
    extra = (np.array(solver.traceback(end)) + lo + origin) * pitch
    if len(extra) < 5:
        raise ValueError("No continuation")
    return tube.arc(
        nd.gaussian_filter1d(
            np.vstack((main[:-1], extra)), 1.35, axis=0, mode="nearest"
        )
    )


def prepare(s):
    main, arm, start = templates(s)
    v = s["vol"][74]
    pitch = s["pitch"]
    print(
        "Raster supported lengths",
        round(length(main), 2),
        round(length(arm), 2),
        flush=True,
    )
    variants = {}
    for cut in (135, 150, 165, 180):
        try:
            aa = extend(v, pitch, main, start, cut)
            variants[cut] = aa
            print(
                "Threshold / mm / root fraction",
                cut,
                round(length(aa), 2),
                round(
                    float(np.linalg.norm(aa - arm[0], axis=1).argmin() / (len(aa) - 1)),
                    3,
                ),
                flush=True,
            )
        except ValueError:
            print("No extension at", cut, flush=True)
    s.update(proposals=variants, template=main, template_arm=arm, start=start)
    if 150 not in variants:
        raise ValueError("Missing threshold")
    finalize(s)


def finalize(s):
    pitch = s["pitch"]
    prior = json.loads((s["artifacts"] / "rca_e_study_01/summary.json").read_bytes())
    n = prior["projection"]["track_samples"]
    main = s["proposals"][150][:n]
    v = s["vol"][74]
    line = tube.recenter(v, pitch, main)
    arm = s["template_arm"]
    arm = tube.recenter(v, pitch, arm)
    j = int(np.linalg.norm(line - arm[0], axis=1).argmin())
    arm = tube.arc(np.vstack([line[j], arm]), 0.4)
    main_info = tube.diagnostics(v, line, pitch)
    print(
        "Reconstruction",
        round(length(line), 2),
        round(length(arm), 2),
        "signal",
        main_info["core_above_150"],
        len(line),
        flush=True,
    )
    origin = line.mean(0)
    s.update(line={74: line}, origin=origin, arms=[arm])
    phase.transport(s)
    s["xyz"] = {ph: (q - origin)[:, ::-1] for ph, q in s["line"].items()}
    s.pop("side", None)
    cine.series(s)
    s["bone"] = projector(s, s["transform"])
