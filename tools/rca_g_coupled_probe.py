"""CTA-only consistency check for an independently constructed elastic transfer.

The supplied modes must be fixed from the 57% reference geometry, without fitting
to either target CT. The reference comparison fields and RCA both originate from
the same scans, so this is a consistency check, not independent ground truth.
"""

import numpy as np

if __package__:
    from .rca_g_4d_fit import shape_basis
else:
    from rca_g_4d_fit import shape_basis


RADIUS_MM = 12.0
_PHASES = ("45", "69")
_REGIONS = ("near", "far", "all")
_METHODS = ("zero", "shift", "elastic")


def _near(points, line, radius):
    """Measure distance to the continuous 57% polyline, not its isolated nodes."""
    edges = np.diff(line, axis=0)
    lengths2 = np.sum(edges**2, axis=1)
    if np.any(lengths2 <= 0):
        raise ValueError("Degenerate reference segment")
    inside = np.empty(len(points), dtype=bool)
    for start in range(0, len(points), 512):
        sl = slice(start, start + 512)
        d = points[sl, None, :] - line[:-1]
        t = np.einsum("nki,ki->nk", d, edges) / lengths2
        d -= np.clip(t, 0, 1)[..., None] * edges
        inside[sl] = np.min(np.einsum("nki,nki->nk", d, d), axis=1) <= radius**2
    return inside


def _drive(line, delta):
    """Fit each phase from RCA alone, in physical XYZ mm. Five centered contrasts."""
    basis = shape_basis(line)
    shifts = delta.mean(axis=1)
    coef = []
    errors = []
    for motion, shift in zip(delta, shifts, strict=True):
        coeff, _, rank, _ = np.linalg.lstsq(basis, motion - shift, rcond=None)
        if rank != 5:
            raise ValueError("Insufficient independent samples on reference RCA")
        coef.append(coeff.ravel(order="C"))
        errors.append(np.linalg.norm(shift + basis @ coeff - motion, axis=1).mean())
    return shifts, np.stack(coef), errors


def _stats(diff):
    dist = np.linalg.norm(diff, axis=1)
    # Centering is for scoring only. These offsets never alter the predictions.
    shape = np.linalg.norm(diff - diff.mean(axis=0), axis=1)
    return dict(
        mean_mm=float(dist.mean()),
        p95_mm=float(np.percentile(dist, 95)),
        shape_mean_mm=float(shape.mean()),
        shape_p95_mm=float(np.percentile(shape, 95)),
    )


def probe(e, modes):
    """Predict chamber and myocardium motion from RCA shifts and 15 spline DOF.

    modes[str(id)] has shape (15, vertices, 3) in display units per mm of
    spline coefficient. Only the first five reference structures are evaluated.
    All reported errors are vertex-weighted vector distances in mm. The 'mean'
    block averages two phase statistics, including for phase-specific P95s.
    """
    line = np.asarray(e.x, dtype=float)
    delta = np.asarray(e.modes, dtype=float)
    if (
        line.ndim != 2
        or line.shape[1] != 3
        or len(line) < 6
        or delta.shape != (2, *line.shape)
        or not np.isfinite(line).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expected the 57% reference and two finite RCA displacements")
    geo = e.geo
    center = geo.centers.mean(axis=0)
    if not np.allclose(line, geo.physical_delta(geo.centers - center), atol=1e-5):
        raise ValueError("Centerline and reference display frame disagree")
    shifts, coef, errors = _drive(line, delta)
    parts = geo.parts[:5]
    if [p["id"] for p in parts] != [1, 2, 3, 4, 5]:
        raise ValueError("Expected myocardium and all four cardiac chambers")
    near = []
    predictions = []
    counts = {}
    for p in parts:
        key = str(p["id"])
        vertices = np.asarray(p["v"], float).reshape(-1, 3)
        field = np.asarray(modes[key], dtype=float)
        if (
            not len(vertices)
            or field.shape != (15, *vertices.shape)
            or not np.isfinite(vertices).all()
            or not np.isfinite(field).all()
        ):
            raise ValueError(f"Invalid reference or elastic modes for structure {key}")
        local = geo.physical_delta(vertices - center)
        mask = _near(local, line, RADIUS_MM)
        counts[key] = int(mask.sum())
        near.append(mask)
        response = np.einsum("pk,knc->pnc", coef, field)
        predictions.append(shifts[:, None, :] + geo.physical_delta(response))

    # The reference membership, shifts and predictions are now fixed. Only at
    # this point access the two target organ fields, exclusively for scoring.
    region = np.concatenate(near)
    if not region.any() or region.all():
        raise ValueError("Expected non-empty near and far regions")
    observed = []
    for p, pred in zip(parts, predictions, strict=True):
        target = np.asarray(e.fields[f"organ{p['id']}"], dtype=float)
        if target.shape != pred.shape or not np.isfinite(target).all():
            raise ValueError("Invalid comparison field")
        observed.append(geo.physical_delta(target))
    ref = np.concatenate(observed, axis=1)
    pred = np.concatenate(predictions, axis=1)
    masks = dict(near=region, far=~region, all=slice(None))
    phases = {}
    for i, phase in enumerate(_PHASES):
        diff = dict(zero=-ref[i], shift=shifts[i] - ref[i], elastic=pred[i] - ref[i])
        phases[phase] = {
            key: {name: _stats(d[mask]) for name, d in diff.items()}
            for key, mask in masks.items()
        }
        phases[phase].update(
            rca_shift_norm_mm=float(np.linalg.norm(shifts[i])),
            rca_fit_mean_mm=float(errors[i]),
        )
    mean = {}
    for key in _REGIONS:
        mean[key] = {}
        for name in _METHODS:
            a, b = [phases[t][key][name] for t in _PHASES]
            mean[key][name] = {m: (a[m] + b[m]) * 0.5 for m in a}
    return dict(
        radius_mm=RADIUS_MM,
        near_count=int(region.sum()),
        all_count=len(region),
        near_by_label=counts,
        phases=phases,
        mean=mean,
    )
