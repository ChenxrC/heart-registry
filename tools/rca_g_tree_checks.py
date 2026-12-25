"""Held phase controls and local CTA audit, no branch fitting or output geometry."""

import numpy as np
from scipy.spatial.distance import cdist
import rca_e_phase as phase
import rca_g_transfer as transfer
import rca_g_tree_support as support
import rca_e_frozen_eval as frozen


def signal_check(s):
    # Inspect all candidates the same way. A transported path is correlated
    # with the reference CTA and cannot replace independent re-detection.
    arms = s["tree_arms"]
    if not arms:
        return {}
    pitch = s["pitch"]
    lengths = [len(a["arm"]["line"]) for a in arms]
    joined = np.vstack([a["arm"]["line"] for a in arms])
    part = np.cumsum(lengths)[:-1]
    out = {a["name"]: {} for a in arms}
    transported = [dict(name=a["name"], paths={}) for a in arms]
    for p in (57, 45, 69):
        if p == 57:
            warped, cycle = joined, np.zeros(len(joined))
        else:
            warped, cycle = phase.warp_probe(s["vol"][57], s["vol"][p], joined, pitch)
        for a, track, q, c in zip(
            arms,
            transported,
            np.split(warped, part),
            np.split(cycle, part),
            strict=True,
        ):
            arm = a["arm"]
            gap = s["private"]["line_zyx_mm"][p][arm["root"]] - q[0]
            arc = support.tree._arc(arm["line"])
            moved = q + np.exp(-arc[:, None] / 4.0) * gap
            track["paths"][p] = (moved - s["private"]["origin_zyx_mm"])[:, ::-1]
            # Avoid support borrowed from the bright main near the root.
            use = (arc >= 3.0) & (arc <= 10.0)
            trimmed = moved[use]
            info = phase.metrics(s["vol"][p], trimmed, pitch)
            # A path can share its lumen with a longer or differently
            # attached candidate. Do not count this as independent support.
            overlap = []
            for other in arms:
                if other is a or p not in other["paths"]:
                    continue
                line = other["paths"][p][:, ::-1] + s["private"]["origin_zyx_mm"]
                d = cdist(trimmed, line).min(axis=1)
                overlap.append((np.mean(d), np.mean(d <= 1.5), other["name"]))
            closest = min(overlap) if overlap else None
            out[a["name"]][p] = dict(
                nearby=(
                    dict(
                        name=closest[2],
                        distance_mm=round(float(closest[0]), 3),
                        within_1_5_mm=round(float(closest[1]), 4),
                    )
                    if closest and closest[0] < 4.0
                    else None
                ),
                samples=len(trimmed),
                signal_fraction=round(info["core_above_150"] / len(trimmed), 4),
                median_core_hu=info["median_core_hu"],
                median_contrast_hu=info["median_contrast_hu"],
                cycle_p95_mm=round(float(np.percentile(c[use], 95)), 3),
                join_gap_mm=round(float(np.linalg.norm(gap)), 3),
            )
    s["diagnostic_warps"] = transported
    return out


def timing(s):
    profiles = []
    quality = []
    for row in s["joint_report"]["rows"]:
        k = tuple(row["frames"])
        fn, _ = s["joint_poses"][k]
        profiles.append(transfer.score_curve(s["paths"], fn, s["manual_obs"][k]))
        # A gain that only comes from a smaller projected field is misleading.
        for mode, model, phases in [
            ("pooled57", s["tree_models"][k], [57, 57]),
            ("joint57", fn, [57, 57]),
            ("joint25", fn, row["selected_by_source"][::-1]),
            ("joint3", fn, profiles[-1]["modes"]["real"]["selected"][::-1]),
        ]:
            for view, p in enumerate(phases):
                q = model(s["paths"][p])[view]
                result = frozen._scores(q, s["manual_obs"][k][view])[0]
                expected = row["controls_px" if mode == "joint3" else "errors_px"][
                    mode
                ][view]
                if result["mean_px"] != expected:
                    raise ValueError("Projected score changed")
                quality.append((mode, result["in_preview_fraction"], result["p95_px"]))
    check = transfer.controls(profiles, [2, 2])
    if (
        check["control"]["joint"]["matched"]
        != s["joint_report"]["summary"]["joint25"]["mean_px"]
    ):
        raise ValueError("Different temporal test")
    bounds = {
        k: dict(
            min_coverage=min(b for key, b, _ in quality if key == k),
            mean_p95_px=round(
                float(np.mean([e for key, _, e in quality if key == k])), 4
            ),
        )
        for k in sorted({a for a, _, _ in quality})
    }
    return dict(**check, summary=transfer.summarize(profiles), quality=bounds)
