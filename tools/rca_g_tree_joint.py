"""Two training XA pairs, one trunk pose and one measured CTA phase per pair.

The second return value of evaluate() is the public report. The first contains
private projectors for downstream checks. No projected branch enters the fit.
"""

from itertools import product
from pathlib import Path
import sys

import numpy as np

# The G research scripts import their neighbours as top-level modules.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import rca_e_frozen_eval as frozen
    import rca_e_projection as proj
    import rca_g_manual_projection as ref
    import rca_g_transfer as transfer
finally:
    if __package__:
        sys.path.pop(0)


MEASURED = (45, 57, 69)
MODES = ("pooled57", "paired57", "joint57", "joint25")


def _flags(info):
    return dict(converged=bool(info["converged"]), at_bound=bool(info["at_bound"]))


def _paired(paths, cameras, targets, phases):
    """Keep the two contour sets separate and share one rigid transform."""
    lines = [paths[p] for p in phases for _ in (2, 3)]
    project_four, info = proj.fit(
        paths[57],
        targets,
        cameras * 2,
        [0, 1, 2, 3],
        False,
        view_lines=lines,
        return_cost=True,
    )
    if not np.isfinite(info["training_cost"]):
        raise ValueError("Non-finite training objective")

    def project(line):
        # Both training pairs used identical corrected S2/S3 cameras.
        return project_four(line)[:2]

    return project, info


def _train(paths, cams, confirmed, observations, train):
    # ref.train estimates the detector shift solely on these training pairs.
    # Reuse its shift unchanged in all nine fits and its pooled pose as control.
    pooled, shift, baseline = ref.train(
        cams, confirmed, observations, paths, train, "ridge"
    )
    cameras = [cams[0], dict(cams[1], fixed_detector_xy=shift)]
    targets = [observations[key][v] for key in train for v in (0, 1)]
    fits = {
        phases: _paired(paths, cameras, targets, phases)
        for phases in product(MEASURED, repeat=2)
    }

    def rank(phases):
        return (
            fits[phases][1]["training_cost"],
            sum(abs(p - 57) for p in phases),
            phases,
        )

    chosen = min(fits, key=rank)
    joint, selected = fits[chosen]
    fixed, control = fits[57, 57]
    info = dict(
        train_phases=list(chosen),
        representative_phase=min(chosen, key=lambda p: (abs(p - 57), p)),
        fits=dict(
            pooled57=_flags(baseline),
            paired57=_flags(control),
            joint57=_flags(selected),
        ),
        grid_count=len(fits),
        grid_unconverged=sum(not q["converged"] for _, q in fits.values()),
        grid_at_bound=sum(bool(q["at_bound"]) for _, q in fits.values()),
    )
    return (pooled, fixed, joint), info


def _fixed(curve, fn, targets):
    projections = frozen._project(fn, curve)
    errors = [
        frozen._scores(q, lines)[0]["mean_px"]
        for q, lines in zip(projections, targets, strict=True)
    ]
    if None in errors:
        raise ValueError("No projected support for fixed phase")
    return errors


def _held(paths, models, targets):
    pooled, paired, joint = models
    modes = transfer.score_curve(paths, joint, targets)["modes"]
    paired_modes = transfer.score_curve(paths, paired, targets)["modes"]
    return dict(
        controls_px=dict(
            paired25=paired_modes["joint"]["held"][::-1],
            paired3=paired_modes["real"]["held"][::-1],
            joint3=modes["real"]["held"][::-1],
            restricted=modes["narrow"]["held"][::-1],
        ),
        restricted_by_source=modes["narrow"]["selected"],
        # Selections are indexed by source. All errors are indexed by TARGET.
        selected_by_source=modes["joint"]["selected"],
        errors_px=dict(
            pooled57=_fixed(paths[57], pooled, targets),
            paired57=_fixed(paths[57], paired, targets),
            joint57=modes["fixed"]["own"],
            joint25=modes["joint"]["held"][::-1],
        ),
    )


def _summary(rows):
    summary = {}
    for mode in MODES:
        error = np.array([row["errors_px"][mode] for row in rows])
        if mode == "pooled57":
            baseline = previous = error
        delta = error - baseline
        summary[mode] = dict(
            mean_px=round(float(error.mean()), 4),
            by_view_px=error.mean(axis=0).round(4).tolist(),
            delta_px=round(float(delta.mean()), 4),
            step_delta_px=round(float((error - previous).mean()), 4),
            improved=int((delta < -0.0001).sum()),
            worse=int((delta > 0.0001).sum()),
        )
        previous = error
    return summary


def evaluate(s):
    """Cross-fit the original four reviewed XA pairs in two chronological blocks.

    The private phase is a representative measured training phase. Neither this
    phase nor the fitted pose depends on either held observation. The joint25
    metric separately permits each held view to predict the other view's phase.
    """
    keys = [tuple(k) for k in s["manual_pairs"]]
    folds = ref.folds(keys, True)
    if any(a >= c or b >= d for (a, b), (c, d) in zip(keys, keys[1:])):
        raise ValueError("Expected chronological frame pairs")
    cams = [s["cams"][i] for i in (2, 3)]
    paths = s["paths"]
    # Robust costs are comparable only for the same number of curve samples.
    if any(p not in paths for p in transfer.DOMAINS["joint"]):
        raise ValueError("Expected the complete CTA phase grid")
    shape = np.shape(paths[57])
    if (
        len(shape) != 2
        or shape[0] < 2
        or shape[1] != 3
        or any(
            np.shape(paths[p]) != shape or not np.isfinite(paths[p]).all()
            for p in transfer.DOMAINS["joint"]
        )
    ):
        raise ValueError("Inconsistent CTA trunk sampling")

    private, diagnostics, rows = {}, [], []
    with transfer.limit_threads():
        for index, (train, test) in enumerate(folds):
            models, info = _train(paths, cams, s["confirmed"], s["manual_obs"], train)
            block = []
            for pair in test:
                private[pair] = models[2], info["representative_phase"]
                result = _held(paths, models, s["manual_obs"][pair])
                block.append(dict(frames=pair, fold=index, **result))
            rows.extend(block)
            diagnostics.append(
                dict(train=train, test=test, summary=_summary(block), **info)
            )
    return private, dict(summary=_summary(rows), folds=diagnostics, rows=rows)
