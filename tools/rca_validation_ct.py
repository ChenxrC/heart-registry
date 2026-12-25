"""In-memory CTA candidates for the 45/57/69% validation set.

Only the third return value of build() is suitable for a statistics report.
All seed, path and crop coordinates stay in the caller's process. No XA
intensities, camera geometry or reprojection score enter path selection.
"""

import numpy as np
import rca_e_arms as arms
import rca_e_phase as phase
import rca_e_phase_paths as checks
import rca_tube_probe as tube
from PIL import Image
from scipy import ndimage as ndi

KNOTS = (45, 57, 69)
REF = KNOTS[1]
ENDS = (KNOTS[0], KNOTS[-1])
CUTS = (135, 160, 185)


def mip(vol57, z0, z1, yx_box=None):
    """Return a 240-pixel axial MIP of a de-identified cardiac crop.

    z0:z1 and (y0,y1,x0,x1) are half-open array intervals. The selected
    rectangle spans the output grid. Prefer square ROIs for visual review.
    """
    if vol57.ndim != 3:
        raise ValueError("Expected a cardiac crop")
    h, w = vol57.shape[1:]
    y0, y1, x0, x1 = (0, h, 0, w) if yx_box is None else yx_box
    if not (0 <= z0 < z1 <= len(vol57) and 0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        raise ValueError("Outside cardiac crop")
    hi = vol57[z0:z1, y0:y1, x0:x1].max(0)
    grey = np.clip((hi.astype(float) + 60.0) * (255.0 / 960.0), 0, 255).astype(np.uint8)
    return Image.fromarray(grey).resize((240, 240), Image.Resampling.LANCZOS)


def _check_input(vol, pitch, hints):
    if set(vol) != set(KNOTS):
        raise ValueError("Expected three measured phase volumes")
    ref = vol[REF]
    if (
        ref.ndim != 3
        or min(ref.shape) < 2
        or any(v.shape != ref.shape or v.dtype != np.int16 for v in vol.values())
    ):
        raise ValueError("Expected equal registered int16 ZYX grids")
    if pitch.shape != (3,) or not np.isfinite(pitch).all() or np.any(pitch <= 0):
        raise ValueError("Invalid ZYX voxel pitch")
    if (
        hints.ndim != 2
        or hints.shape[1] != 3
        or len(hints) < 2
        or not np.isfinite(hints).all()
        or np.any(hints < 0)
        or np.any(hints > np.subtract(ref.shape, 1))
    ):
        raise ValueError("Expected local ZYX voxel hints inside the crop")
    # The spline sampled by ridge_path must also stay in the crop. Negative
    # raster indices would otherwise wrap silently to its opposite boundary.
    rough = tube.arc(hints * pitch, step=0.45) / pitch
    if np.any(rough < 0) or np.any(rough > np.subtract(ref.shape, 1)):
        raise ValueError("Seed spline leaves the crop")


def _distance(a, b):
    return np.linalg.norm(a - b, axis=1)


def _arc(line):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


def _samples(img, path, pitch):
    return ndi.map_coordinates(img, (path / pitch).T, order=1, cval=-1024)


def _grid(lines, origin):
    """Interpolate corresponding XYZ points and reuse the E consistency tests."""
    xyz = {p: (lines[p] - origin)[:, ::-1] for p in KNOTS}
    # The legacy checks use the E knot numbers as lookup keys. They compare
    # the physical points and the continuous blend, independent of the time
    # scale. Relabel only for the checks. Neither input nor global state changes.
    legacy = dict(zip(checks.KNOTS, xyz.values(), strict=True))
    checks._validate(legacy)
    geometry = checks._geometry(legacy)
    geometry["max_relative_length_change_vs_57"] = geometry.pop(
        "max_relative_length_change_vs_74"
    )
    midpoint = checks._midpoint(legacy)
    for a, b in zip(checks.KNOTS[::2], ENDS, strict=True):
        midpoint[f"hold_{b}_mean_mm"] = midpoint.pop(f"hold_{a}_mean_mm")
    paths = {}
    for a, b in zip(KNOTS, KNOTS[1:]):
        paths[a] = xyz[a].copy()
        for p in range(a + 1, b):
            paths[p] = checks._blend(xyz[a], xyz[b], (p - a) / (b - a))
    paths[KNOTS[-1]] = xyz[KNOTS[-1]].copy()
    length = _arc(paths[REF])[-1]
    geometry["max_relative_length_change_vs_57"] = round(
        float(max(abs(_arc(p)[-1] / length - 1) for p in paths.values())), 5
    )
    return paths, midpoint, geometry


def _trunk(vol, pitch, hints):
    raw = tube.ridge_path(vol[REF], pitch, hints * pitch)
    ref = tube.recenter(vol[REF], pitch, raw)
    lines = {REF: ref}
    stats = {}
    for p in KNOTS:
        row = {}
        if p != REF:
            moved, cycle = phase.warp_probe(vol[REF], vol[p], ref, pitch)
            lines[p] = tube.recenter(vol[p], pitch, moved)
            row.update(
                cycle_p95_mm=round(float(np.percentile(cycle, 95)), 5),
                update_p95_mm=round(
                    float(np.percentile(_distance(moved, lines[p]), 95)), 5
                ),
                motion_p95_mm=round(
                    float(np.percentile(_distance(ref, lines[p]), 95)), 5
                ),
                motion_median_mm=round(float(np.median(_distance(ref, lines[p]))), 5),
            )
        line = lines[p]
        row.update(phase.metrics(vol[p], line, pitch))
        row.update(
            length_mm=round(float(_arc(line)[-1]), 4),
            samples=len(line),
            signal_fraction=round(float(row["core_above_150"] / len(line)), 5),
            inside_fraction=round(
                float(
                    np.mean(
                        np.all(
                            (line >= 0)
                            & (line <= np.subtract(vol[p].shape, 1) * pitch),
                            axis=1,
                        )
                    )
                ),
                5,
            ),
        )
        stats[p] = row
    return lines, stats


def _branch(vol, pitch, lines, root, seed, origin, trunk):
    """Transport the arm with the same attachment decay as E. No reattachment."""
    tracks = {REF: seed}
    phases = {}
    for p in KNOTS:
        row = {}
        if p != REF:
            raw, cycle = phase.warp_probe(vol[REF], vol[p], seed, pitch)
            delta = lines[p][root] - raw[0]
            tracks[p] = raw + np.exp(-_arc(seed)[:, None] / 4.0) * delta
            tracks[p][0] = lines[p][root]
            row.update(
                pre_join_cycle_p95_mm=round(float(np.percentile(cycle, 95)), 5),
                join_gap_mm=round(float(np.linalg.norm(delta)), 5),
            )
        row["signal_fraction"] = round(
            float(np.mean(_samples(vol[p], tracks[p], pitch) >= 150)), 5
        )
        phases[p] = row
    if not np.allclose(seed[0], lines[REF][root], atol=1.0e-6, rtol=0):
        raise ValueError("Detached reference arm")
    paths, midpoint, geometry = _grid(tracks, origin)
    for p in paths:
        paths[p][0] = trunk[p][root]
    midpoint["root_mm"] = round(
        float(np.linalg.norm(0.5 * (tracks[45][0] + tracks[69][0]) - seed[0])), 5
    )
    return (
        dict(root_index=int(root), line_zyx_mm=tracks, paths=paths),
        dict(
            length_mm=round(float(_arc(seed)[-1]), 4),
            phases=phases,
            geometry=geometry,
            midpoint=midpoint,
        ),
    )


def _branches(vol, pitch, lines, origin, trunk):
    # Match the reference study's 135/160/185 HU vote, root separation
    # and endpoint tests. Here the seed is a CTA trace, without a SAM stripe.
    ref = lines[REF]
    variants = {}
    failed = 0
    for cut in CUTS:
        try:
            variants[cut] = arms.propose(vol[REF], pitch, ref, cut)
        except (ValueError, RuntimeError, IndexError, FloatingPointError):
            failed += 1
            variants[cut] = []
    stats = dict(
        counts={c: len(v) for c, v in variants.items()},
        failed_thresholds=failed,
        repeated=0,
        unanimous=0,
        failed_transport=0,
        candidates={},
    )
    held = []
    support = _samples(vol[REF], ref, pitch) >= 150
    for root, seed in variants[160]:
        if not support[root] or root >= 0.84 * len(ref):
            continue
        votes = 1 + sum(
            any(
                abs(root - j) <= 6 and np.linalg.norm(seed[-1] - other[-1]) < 4
                for j, other in variants[cut]
            )
            for cut in (135, 185)
        )
        if votes < 2:
            continue
        stats["repeated"] += 1
        stats["unanimous"] += int(votes == 3)
        try:
            arm, row = _branch(vol, pitch, lines, root, seed, origin, trunk)
        except (ValueError, RuntimeError, IndexError, FloatingPointError):
            stats["failed_transport"] += 1
            continue
        row["threshold_votes"] = votes
        stats["candidates"][len(held)] = row
        held.append(arm)
    stats["transported"] = len(held)
    return held, stats


def build(vol, pitch, hints):
    """Return centred XYZ mm paths, ephemeral ZYX mm state, scalar-only QC.

    Require matched crops (same origin, orientation and shape, verified upstream).
    The middle acquisition seeds both endpoints, so midpoint error measures
    internal consistency. Neither that check nor branch voting establishes XA
    correspondence. Interpolation support flags describe the trunk only.
    """
    pitch = np.asarray(pitch, float)
    hints = np.asarray(hints, float)
    _check_input(vol, pitch, hints)
    lines, stats = _trunk(vol, pitch, hints)
    origin = lines[REF].mean(0)
    paths, midpoint, geometry = _grid(lines, origin)
    held, branches = _branches(vol, pitch, lines, origin, paths)
    private = dict(origin_zyx_mm=origin, line_zyx_mm=lines, branches=held)
    summary = dict(
        method="piecewise_linear_corresponding_points",
        reference_phase=REF,
        measured_count=3,
        interpolated_count=len(paths) - 3,
        step_pct=1,
        independent_midpoint=False,
        phases=stats,
        midpoint=dict(trunk=midpoint),
        geometry=dict(trunk=geometry, min_allowed_edge_ratio=checks.MIN_EDGE_RATIO),
        geometry_ok=geometry["edge_check_passed"],
        linear_supported=geometry["edge_check_passed"]
        and midpoint["no_worse_than_either"],
        branches=branches,
        sam_quality_available=False,
    )
    return paths, private, summary
