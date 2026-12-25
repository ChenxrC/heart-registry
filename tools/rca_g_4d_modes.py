"""Reattach the reviewed display mesh to the in-memory G grid, export relative modes."""

import json
import numpy as np
from PIL import Image, ImageColor
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import rca_g_4d_warp as warp
import rca_g_cine_geometry as geometry
import rca_organ_viewer as organ
import rca_tube_probe as tube
from rca_g_refine import refine
from rca_g_model import reform


def align(s, g):
    mask = s["masks"][57].transpose(2, 1, 0)
    pitch = s["pitch"][::-1]
    source = []
    target = []
    for i, box in enumerate(ndi.find_objects(mask), 1):
        pts, _ = organ.surface(np.pad(mask[box] == i, 4), pitch)
        pts += (np.array([k.start for k in box]) - 4) * pitch
        source.append(g.physical_delta(np.asarray(g.parts[i - 1]["v"]).reshape(-1, 3)))
        target.append(pts)
    offset = np.median(
        [
            (b.max(0) + b.min(0) - a.max(0) - a.min(0)) / 2
            for a, b in zip(source, target)
        ],
        0,
    )
    trees = [cKDTree(t) for t in target]
    for _ in range(12):
        diff = np.vstack(
            [
                t[tree.query(a + offset)[1]] - a - offset
                for a, t, tree in zip(source, target, trees)
            ]
        )
        change = np.median(diff, 0)
        offset += change
        if np.linalg.norm(change) < 0.00002:
            break
    dist = np.linalg.norm(diff, axis=1)
    rca = (g.physical_delta(g.centers) + offset)[:, ::-1]
    old = np.asarray(
        Image.open(s["artifacts"] / "rca_route_01/g57_retrace.png").convert("L")
    )
    new = reform(dict(vol=s["ct"][57], pitch=s["pitch"]), rca)
    qc = dict(
        p95_vertex_mm=np.percentile(dist, 95),
        median_vertex_mm=np.median(dist),
        cpr_correlation=np.corrcoef(old.ravel(), new.ravel())[0, 1],
    )
    print("Grid", qc, flush=True)
    if qc["cpr_correlation"] < 0.98 or qc["p95_vertex_mm"] > 1.5:
        raise ValueError("Check reference alignment")
    return rca, [(a + offset)[:, ::-1] for a in source], qc


def preview(vol, mask, center, pitch, out):
    h, w = (np.array([79, 79]) / pitch[1:]).astype(int)
    z, y, x = np.rint(center).astype(int)
    y = int(np.clip(y, h, vol.shape[1] - h))
    x = int(np.clip(x, w, vol.shape[2] - w))
    box = (z, slice(y - h, y + h), slice(x - w, x + w))
    labels = mask[box]
    if not np.any(labels):
        raise ValueError("Empty phase preview")
    im = vol[box].astype(float)
    rgb = np.repeat(((im + 160) * 255 / 940).clip(0, 255)[:, :, None], 3, axis=2)
    for i, (_, _, color) in enumerate(organ.PARTS[:7], 1):
        m = labels == i
        edge = m & ~ndi.binary_erosion(m, iterations=2)
        rgb[edge] = ImageColor.getrgb(color)
    Image.fromarray(rgb.astype("u1")).resize((240, 240), Image.Resampling.LANCZOS).save(
        out
    )


def run(s, op):
    if op != "build":
        raise ValueError("Expected build")
    out = s["artifacts"] / "rca_g_4d_01"
    out.mkdir(exist_ok=True)
    g = geometry.load_geometry(s["artifacts"] / "rca_route_01")
    if "mesh" not in s:
        s["mesh"] = align(s, g)
    line, organs, check = s["mesh"]
    p = s["pitch"]
    regs = s.setdefault("reg", {})
    center = np.vstack(organs[:5]).mean(axis=0) / p
    info = dict(grid=check, phases={}, labels=[k[1] for k in organ.PARTS[:-1]])
    modes = {k: [] for k in ["rca", "wall"] + [f"organ{i + 1}" for i in range(7)]}
    for ph in (57, 45, 69):
        im = s["ct"][ph]
        mask = s["masks"][ph]
        preview(im, mask, center, p, out / f"mask{ph}.png")
        phase = dict(
            volumes_ml=(np.bincount(mask.ravel())[1:] * np.prod(p) / 1000)
            .round(2)
            .tolist()
        )
        info["phases"][ph] = phase
        y = line
        if ph != 57:
            if ph not in regs:
                regs[ph] = warp.register(s["ct"][57], im, s["masks"][57], mask, p)
            d, stat = regs[ph]
            print(
                "Warp",
                ph,
                stat["mean_dice_before"],
                stat["mean_dice_after"],
                stat["jacobian_min"],
                flush=True,
            )
            phase["warp"] = stat
            if stat["jacobian_min"] <= 0:
                raise ValueError("Fold detected")
            for i, pts in enumerate(organs):
                modes[f"organ{i + 1}"].append(g.display_delta(d(pts)[:, ::-1]))
            base = line + d(line)
            modes["wall"].append(g.display_delta((base - line)[:, ::-1]))
            phase["before"] = tube.diagnostics(im, base, p)
            y = refine(im, p, line, base)
            y = tube.recenter(im, p, y, steps=1)
            y = line + ndi.gaussian_filter1d(y - line, 1.75, axis=0, mode="nearest")

            def fraction(x):
                arc = np.r_[0.0, np.linalg.norm(np.diff(x, axis=0), axis=1).cumsum()]
                return arc / arc[-1]

            y = np.column_stack(
                [np.interp(fraction(line), fraction(y), c) for c in y.T]
            )
            phase["correction_p95_mm"] = np.percentile(
                np.linalg.norm(y - base, axis=1), 95
            )
            modes["rca"].append(g.display_delta((y - line)[:, ::-1]))
        phase["rca"] = tube.diagnostics(im, y, p)
        Image.fromarray(reform(dict(vol=im, pitch=p), y)).save(out / f"phase{ph}.png")
        print(
            ph, phase.get("before", {}).get("core_above_150"), phase["rca"], flush=True
        )
    if "cert" not in s:
        s["cert"] = warp.mixed_jacobians(regs[45][0], regs[69][0], s["masks"][57], p)
    info["mixture"] = s["cert"]
    print("Mixture", info["mixture"], flush=True)
    if not info["mixture"]["simplex_certified"]:
        raise ValueError("Mixture cannot be certified")
    (out / "anatomy.json").write_text(
        json.dumps(
            info,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: np.asarray(x).tolist(),
        ),
        encoding="utf8",
    )
    np.savez_compressed(
        out / "modes.npz", **{k: np.array(v, np.float32) for k, v in modes.items()}
    )
    print("Built", flush=True)
