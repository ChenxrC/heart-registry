"""Map the reference cardiac CTA to another phase on the same physical grid.

Point input and displacement output are both ZYX in mm from voxel centre 0.
SimpleITK's fixed->moving map is the desired forward map on *points*.
For the image comparison, pull the moving image back onto the fixed grid.
Only aggregate metrics leave this module. Never serialize the field.
"""

import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk


N_LABELS = 7
MAX_GRID = 1_400_000
MARGIN_MM = 16.0


def _geometry(ref, moving, labels_ref, labels_moving, pitch):
    if (
        ref.ndim != 3
        or min(ref.shape) < 8
        or any(a.shape != ref.shape for a in (moving, labels_ref, labels_moving))
    ):
        raise ValueError("Reference, target and both masks must share a 3D grid")
    for image in (ref, moving):
        if image.dtype.kind not in "iuf" or (
            image.dtype.kind == "f" and not np.isfinite(image).all()
        ):
            raise ValueError("Expected finite HU volumes")
    return _label_grid((labels_ref, labels_moving), pitch, 1.25)


def _label_grid(masks, pitch, minimum_spacing):
    if pitch.shape != (3,) or not np.all(np.isfinite(pitch) & (pitch > 0)):
        raise ValueError("Expected positive finite ZYX voxel pitch in mm")
    boxes = []
    for mask in masks:
        if mask.ndim != 3 or min(mask.shape) < 8:
            raise ValueError("Expected a 3D mask grid")
        if mask.dtype.kind not in "biu" or mask.min() < 0 or mask.max() > N_LABELS:
            raise ValueError("Invalid cardiac label")
        boxes.extend(
            b for b in ndi.find_objects(mask, max_label=N_LABELS) if b is not None
        )
    if not boxes:
        raise ValueError("No cardiac labels in supplied masks")
    pad = np.ceil(MARGIN_MM / pitch).astype(int)
    lo = np.maximum(0, np.min([[s.start for s in b] for b in boxes], axis=0) - pad)
    hi = np.minimum(
        masks[0].shape, np.max([[s.stop for s in b] for b in boxes], axis=0) + pad
    )
    extent = (hi - lo - 1) * pitch
    resolution = max(minimum_spacing, np.cbrt(np.prod(extent) / MAX_GRID))
    n = np.maximum(8, np.rint(extent / resolution).astype(int))
    return tuple(map(slice, lo, hi)), lo * pitch, n + 1, extent / n


def _sample(image, shape, order=1):
    """Resample in index coordinates while preserving both end voxel centres."""
    scale = (np.array(image.shape) - 1) / (np.asarray(shape) - 1)
    return ndi.affine_transform(
        image,
        np.diag(scale),
        output_shape=tuple(shape),
        order=order,
        mode="nearest",
        output=np.float32 if order else np.uint8,
    )


def _prepare(image, shape):
    # Antialias on a bounded intermediate grid, never convert all 512² slices
    # to float or allocate a full-resolution vector field.
    mid = np.minimum(image.shape, 2 * shape - 1)
    data = _sample(image, mid)
    np.clip(data, -160.0, 720.0, out=data)
    ndi.gaussian_filter(
        data, 0.45 * (mid - 1) / (shape - 1), output=data, mode="nearest"
    )
    return _sample(data, shape)


def _image(array, spacing):
    im = sitk.GetImageFromArray(array)
    im.SetSpacing(spacing[::-1].tolist())
    return im


def _pyramid(fixed, target, spacing):
    n = np.array(fixed.shape) - 1
    previous = None
    iterations = []
    for factor, steps in ((4, 30), (2, 24), (1, 18)):
        size = np.maximum(4, np.rint(n / factor).astype(int))

        def level(a):
            if factor != 1:
                a = _sample(ndi.gaussian_filter(a, 0.45 * factor), size + 1)
            return _image(a, spacing * n / size)

        f, m = level(fixed), level(target)
        algorithm = sitk.DiffeomorphicDemonsRegistrationFilter()
        algorithm.SetNumberOfThreads(6)
        algorithm.SetNumberOfWorkUnits(6)
        algorithm.SetNumberOfIterations(steps)
        algorithm.SetUseImageSpacing(True)
        algorithm.SetMaximumUpdateStepLength(0.85)
        algorithm.SetStandardDeviations(1.15)
        algorithm.SetIntensityDifferenceThreshold(2.0)
        if previous is None:
            previous = algorithm.Execute(f, m)
        else:
            initial = sitk.Resample(
                previous,
                f,
                sitk.Transform(),
                sitk.sitkLinear,
                0.0,
                sitk.sitkVectorFloat64,
            )
            previous = algorithm.Execute(f, m, initial)
            del initial
        iterations.append(int(algorithm.GetElapsedIterations()))
    # GetArrayViewFromImage stores spatial axes as ZYX, vector components as XYZ.
    field = sitk.GetArrayViewFromImage(previous)[..., ::-1].astype(
        np.float32, copy=True
    )
    if not np.isfinite(field).all():
        raise ArithmeticError("Non-finite cardiac motion")
    return field, iterations


def _jacobian(field, spacing):
    """Physical det(I + grad u), in the same ZYX convention as the callable."""
    matrix = np.empty((*field.shape[:3], 3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            matrix[..., i, j] = np.gradient(field[..., i], spacing[j], axis=j)
        matrix[..., i, i] += 1.0
    return np.linalg.det(matrix)


def _dice(reference, other):
    pairs = np.bincount((reference * 8 + other).ravel(), minlength=64).reshape(8, 8)
    n = pairs.sum(axis=0) + pairs.sum(axis=1)
    return [float(2 * pairs[i, i] / n[i]) if n[i] else None for i in range(1, 8)]


def _score(field, fixed, target, ref_mask, moving_mask, spacing):
    """Label Dice on the registration grid, HU MAE and Jacobian on heart + halo."""
    halo = ndi.binary_dilation(
        ref_mask > 0, iterations=max(1, int(round(6 / spacing.mean())))
    )
    jac = _jacobian(field, spacing)[halo]
    if not np.isfinite(jac).all():
        raise ArithmeticError("Non-finite Jacobian")
    coords = np.indices(fixed.shape, dtype=np.float32)
    for axis in range(3):
        coords[axis] += field[..., axis] / spacing[axis]
    # Outside the acquisition, treat a segmentation as background; restrict
    # intensity comparison to voxels in bounds both before and after warping.
    remapped = ndi.map_coordinates(moving_mask, coords, order=0, mode="grid-constant")
    moving_hu = ndi.map_coordinates(target, coords, order=1, cval=np.nan)
    valid = halo & np.isfinite(moving_hu)
    if not valid.any():
        raise ArithmeticError("No intensity overlap after warping")
    before = _dice(ref_mask, moving_mask)
    after = _dice(ref_mask, remapped)
    motion = np.linalg.norm(field[ref_mask > 0], axis=1)

    def mean(seq):
        return float(np.mean([x for x in seq if x is not None]))

    return dict(
        grid_mm=spacing.tolist(),
        dice_before=before,
        dice_after=after,
        mean_dice_before=mean(before),
        mean_dice_after=mean(after),
        hu_mae_before=float(np.abs(fixed[valid] - target[valid]).mean()),
        hu_mae_after=float(np.abs(fixed[valid] - moving_hu[valid]).mean()),
        coverage=float(valid.sum() / halo.sum()),
        jacobian_min=float(jac.min()),
        jacobian_max=float(jac.max()),
        jacobian_p01=float(np.percentile(jac, 1)),
        jacobian_p99=float(np.percentile(jac, 99)),
        fold_fraction=float(np.mean(jac <= 0)),
        median_mm=float(np.median(motion)),
        p95_mm=float(np.percentile(motion, 95)),
        max_mm=float(motion.max()),
    )


def register(ref, moving, labels_ref, labels_moving, pitch):
    """Return (delta_zyx_mm(points_zyx_mm), metrics). Labels select ROI and QC only.

    The ZYX image origin, pitch and direction must already agree between phases.
    Displacements outside the working grid use nearest-boundary extension only
    for small offsets, e.g. vertices added by padding at the ends of the scan.
    """
    pitch = np.asarray(pitch, dtype=float)
    box, origin, shape, spacing = _geometry(
        ref, moving, labels_ref, labels_moving, pitch
    )
    fixed = _prepare(ref[box], shape)
    target = _prepare(moving[box], shape)
    mask0 = _sample(labels_ref[box], shape, order=0)
    mask1 = _sample(labels_moving[box], shape, order=0)
    if not np.any(mask0) or not np.any(mask1):
        raise ValueError("Empty cardiac reference or target on working grid")
    field, steps = _pyramid(fixed, target, spacing)
    # Numerical diffeomorphic updates do not guarantee a positive determinant
    # after sampling. Reject any residual fold, do not pass it to the viewer.
    for extra in range(4):
        metrics = _score(field, fixed, target, mask0, mask1, spacing)
        if metrics["fold_fraction"] == 0:
            break
        ndi.gaussian_filter(field, (0.75, 0.75, 0.75, 0), output=field, mode="nearest")
    else:
        raise ArithmeticError("Reference-to-phase deformation folds in the heart")
    metrics.update(iterations=steps, extra_smoothing_passes=extra)

    def displacement(points_zyx_mm):
        p = np.asarray(points_zyx_mm, float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("Expected finite N x 3 ZYX coordinates in mm")
        ijk = (p - origin) / spacing
        if np.any(ijk < -2) or np.any(ijk > shape + 1):
            raise ValueError("Point outside cardiac deformation grid")
        return np.column_stack(
            [
                ndi.map_coordinates(
                    field[..., i], ijk.T, order=1, mode="nearest", output=float
                )
                for i in range(3)
            ]
        )

    return displacement, metrics


def _point_jacobians(delta, points, spacing, upper):
    """Central differences, one-sided at acquisition boundaries."""
    jac = np.empty((len(points), 3, 3))
    for axis in range(3):
        left, right = points.copy(), points.copy()
        left[:, axis] = np.maximum(0, points[:, axis] - spacing[axis])
        right[:, axis] = np.minimum(upper[axis], points[:, axis] + spacing[axis])
        width = right[:, axis] - left[:, axis]
        jac[:, :, axis] = (delta(right) - delta(left)) / width[:, None]
    return jac + np.eye(3)


def _bernstein_coefficients(A, B):
    """Cubic coefficients of det(c I + a A + b B), c + a + b = 1.

    The basis is nonnegative and sums to one throughout the weight simplex.
    Thus the smallest coefficient is a conservative lower bound, including
    between sampled time instants. A negative bound alone is inconclusive.
    """
    ta, tb = (np.trace(m, axis1=1, axis2=2) for m in (A, B))
    da, db, plus, minus = (np.linalg.det(m) for m in (A, B, A + B, A - B))

    def trace_product(x, y):
        return np.einsum("nij,nji->n", x, y)

    return np.stack(
        [
            np.ones_like(da),
            da,
            db,
            ta / 3,
            tb / 3,
            (ta * ta - trace_product(A, A)) / 6,
            (tb * tb - trace_product(B, B)) / 6,
            (ta * tb - trace_product(A, B)) / 6,
            ((plus - minus) / 2 - db) / 3,
            ((plus + minus) / 2 - da) / 3,
        ]
    )


def _basis(a, b, c):
    return np.column_stack(
        [
            c**3,
            a**3,
            b**3,
            3 * c * c * a,
            3 * c * c * b,
            3 * c * a * a,
            3 * c * b * b,
            6 * a * b * c,
            3 * a * a * b,
            3 * a * b * b,
        ]
    )


def mixed_jacobians(d45, d69, mask57, pitch):
    """Check x + a*d45(x) + b*d69(x) on the heart and a small halo.

    At each sampled spatial point, bound the discrete Jacobian determinant
    over *all* nonnegative weights a+b <= 1. This is not a spatial continuum
    guarantee. Also report measured extrema and worst fold fraction on a
    step-0.1 weight lattice. No time sequence or field needs to be persisted.
    """
    pitch = np.asarray(pitch, dtype=float)
    box, origin, shape, spacing = _label_grid((mask57,), pitch, 2.0)
    mask = _sample(mask57[box], shape, order=0) > 0
    if not mask.any():
        raise ValueError("Empty cardiac reference on common grid")
    halo = ndi.binary_dilation(mask, iterations=max(1, int(round(6 / spacing.mean()))))
    points = np.argwhere(halo) * spacing + origin
    upper = (np.asarray(mask57.shape) - 1) * pitch
    weights = (
        np.array([(i, j, 10 - i - j) for i in range(11) for j in range(11 - i)]) / 10
    )
    basis = _basis(*weights.T)
    minima = np.full(len(weights), np.inf)
    folds = np.zeros(len(weights), dtype=np.int64)
    lower, upper_bound, lattice_max = np.inf, -np.inf, -np.inf
    for offset in range(0, len(points), 30000):
        chunk = points[offset : offset + 30000]
        A = _point_jacobians(d45, chunk, spacing, upper)
        B = _point_jacobians(d69, chunk, spacing, upper)
        coeff = _bernstein_coefficients(A, B)
        if not np.isfinite(coeff).all():
            raise ArithmeticError("Non-finite mixed Jacobian")
        lower = min(lower, float(coeff.min()))
        upper_bound = max(upper_bound, float(coeff.max()))
        values = np.einsum("ij,jk->ik", basis, coeff)
        minima = np.minimum(minima, values.min(axis=1))
        lattice_max = max(lattice_max, float(values.max()))
        folds += np.sum(values <= 0, axis=1)
    return dict(
        grid_mm=spacing.tolist(),
        num_points=len(points),
        num_weights=len(weights),
        bernstein_min=lower,
        bernstein_max=upper_bound,
        simplex_certified=bool(lower > 1e-8),
        jacobian_min=float(minima.min()),
        jacobian_max=lattice_max,
        fold_fraction=float(folds.max() / len(points)),
        worst_weights=weights[minima.argmin(), :2].tolist(),
    )
