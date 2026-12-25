"""Cross-fitted sensitivity to relative detector motion at fixed 57% CTA.

Inputs follow rca_g_result.paired: 512 detector pixel curves, first camera
as reference, second camera as the moving view. Joint also refits the common
rigid transform together with an S3 offset. Only the returned report may
be serialized. The accompanying projection functions stay in memory.
"""

import numpy as np
from scipy.optimize import least_squares

import rca_e_frozen_eval as frozen
import rca_e_projection as proj
from rca_g_transfer import folds, limit_threads


MODES = ("shared", "shift", "rotation", "joint")
# Fixed before looking at held frames. Match E's componentwise offset penalty.
MAX_SHIFT = 75.0
MAX_ROLL = 3.0
SHIFT_WEIGHT = 2.2
ROLL_WEIGHT = 8.0
METRICS = (
    "mean_px",
    "xa_to_ct_px",
    "ct_to_xa_px",
    "p95_px",
    "xa_to_ct_p95_px",
    "ct_to_xa_p95_px",
    "in_preview_fraction",
)


def _adjust(q, pitch_xy, z):
    """Roll about the detector centre in physical units, then shift in pixels."""
    if len(z) == 3:
        a = np.deg2rad(z[2])
        c, s = np.cos(a), np.sin(a)
        mm = (q - 255.5) * pitch_xy
        q = 255.5 + mm @ np.array([[c, s], [-s, c]]) / pitch_xy
    return q + z[:2]


def _relative(shared, curve, pooled, cam, roll):
    """Conditional fit. The first view and the common rigid transform stay fixed."""
    original = shared(curve)[1]
    targets = np.vstack([proj.dense(a, 3.0) for a in pooled])
    pitch_xy = np.asarray(cam["pitch"], float)[::-1]
    bounds = np.array([MAX_SHIFT, MAX_SHIFT] + ([MAX_ROLL] if roll else []))
    weights = np.array([SHIFT_WEIGHT, SHIFT_WEIGHT] + ([ROLL_WEIGHT] if roll else []))

    def cost(z):
        p = _adjust(original, pitch_xy, z)
        # Match E's soft assignments, crop falloff and two-way normalization.
        margin = np.minimum(p - 62, 449 - p).min(axis=1)
        w = 0.05 + 0.95 / (1.0 + np.exp(-np.clip((margin - 3) / 3, -25, 25)))
        return np.concatenate(
            [
                (proj.soft_nearest(p, targets) * w[:, None]).ravel(),
                (
                    proj.soft_nearest(targets, p) * np.sqrt(len(p) / len(targets))
                ).ravel(),
                z * weights,
            ]
        )

    result = least_squares(
        cost,
        np.zeros(len(bounds)),
        bounds=(-bounds, bounds),
        loss="soft_l1",
        f_scale=9.0,
        xtol=2e-6,
        ftol=2e-6,
        max_nfev=100,
    )
    z = result.x.copy()

    def apply(line):
        first, second = shared(line)
        return [first, _adjust(second, pitch_xy, z)]

    info = dict(
        converged=bool(result.success),
        at_bound=bool((abs(z) > 0.985 * bounds).any()),
        shift_norm_px=round(float(np.linalg.norm(z[:2])), 4),
        roll_abs_deg=round(abs(float(z[2])), 4) if roll else 0.0,
    )
    return apply, info, z[:2]


def _train(curve, cams, pooled):
    shared, base = proj.fit(curve, pooled, cams, [0, 1], False)
    models = {"shared": shared}
    info = {"shared": dict(**base, roll_abs_deg=0.0)}
    shifts = {"shared": np.zeros(2)}
    for mode in ("shift", "rotation"):
        fn, fit, shift = _relative(
            shared, curve, pooled[1], cams[1], mode == "rotation"
        )
        models[mode] = fn
        shifts[mode] = shift
        info[mode] = dict(
            **fit,
            relative_at_bound=fit["at_bound"],
            relative_converged=fit["converged"],
        )
        info[mode]["at_bound"] |= base["at_bound"]
        info[mode]["converged"] &= base["converged"]
    if "joint" in MODES:
        models["joint"], diag = proj.fit(curve, pooled, cams, [0, 1], True)
        info["joint"] = dict(**diag, roll_abs_deg=0.0)
        shifts["joint"] = None
    return models, info, shifts


def _summary(rows, diagnostics, shifts):
    def values(mode, metric):
        return np.array([[v[metric] for v in row["modes"][mode]] for row in rows])

    base = values("shared", "mean_px")
    out = {}
    for mode in MODES:
        score = values(mode, "mean_px")
        change = score - base
        metrics = {key: values(mode, key) for key in METRICS}
        by_view = []
        for v in (0, 1):
            view = {k: round(float(m[:, v].mean()), 4) for k, m in metrics.items()}
            view["delta"] = round(float(change[:, v].mean()), 4)
            by_view.append(view)
        info = [d["modes"][mode] for d in diagnostics]
        out[mode] = dict(
            # G fixed-phase transfer stored the opposite-view scores by source.
            mean=round(float(np.mean(score[:, ::-1].copy())), 4),
            delta=round(float(change.mean()), 4),
            improved=int((change < -0.0001).sum()),
            worse=int((change > 0.0001).sum()),
            by_view=by_view,
            at_bound=sum(int(i["at_bound"]) for i in info),
            unconverged=sum(int(not i["converged"]) for i in info),
            shift_disagreement_px=None
            if mode == "joint"
            else round(float(np.linalg.norm(shifts[0][mode] - shifts[1][mode])), 4),
        )
    return out


def evaluate(paths, cams, usable):
    """Return private models in chronological fold order and a scalar report.

    Each held pair contributes one observation per view. Per-view P95 summaries
    average frame P95s. Each frame uses the pooled bidirectional sample P95.
    """
    order = sorted(usable)
    if len(cams) != 2 or any(
        a >= c or b >= d for (a, b), (c, d) in zip(order, order[1:])
    ):
        raise ValueError("Expected two views and strictly ordered independent pairs")
    report = dict(
        status="unavailable",
        phase=57,
        frame_base=1,
        corrected_view_index=1,
        frozen_common_pose=["shift", "rotation"],
        max_axis_shift_px=MAX_SHIFT,
        max_roll_deg=MAX_ROLL,
        shift_penalty_per_px=SHIFT_WEIGHT,
        roll_penalty_per_deg=ROLL_WEIGHT,
        rows=[],
        folds=[],
        summary={},
        excluded=[],
    )
    if len(order) < 2:
        return [], dict(report, reason="insufficient_pairs")
    models, shifts = [], []
    curve = paths[57]
    with limit_threads():
        for index, (train, test) in enumerate(folds(order)):
            pooled = [[line for t in train for line in usable[t][v]] for v in (0, 1)]
            fitted, info, shift = _train(curve, cams, pooled)
            models.append(fitted)
            shifts.append(shift)
            report["folds"].append(dict(train=train, test=test, modes=info))
            predicted = {m: frozen._project(fn, curve) for m, fn in fitted.items()}
            for pair in test:
                modes = {
                    m: [
                        frozen._scores(q, lines)[0]
                        for q, lines in zip(points, usable[pair], strict=True)
                    ]
                    for m, points in predicted.items()
                }
                missing = [
                    m for m in MODES if any(r["mean_px"] is None for r in modes[m])
                ]
                if missing:
                    report["excluded"].append(
                        dict(frames=pair, outside_preview=missing)
                    )
                else:
                    report["rows"].append(dict(frames=pair, fold=index, modes=modes))
    if not report["rows"]:
        return models, dict(report, reason="outside_preview")
    report["summary"] = _summary(report["rows"], report["folds"], shifts)
    report["status"] = "partial" if report["excluded"] else "ok"
    return models, report
