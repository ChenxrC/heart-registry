"""Server-only axial CT to sparse bone samples in the original DICOM LPS frame."""

import logging
import warnings

import numpy as np
import pydicom
from scipy import ndimage as _ct_ndi


class CTGridError(ValueError):
    """A non-identifying failure code. Keep all image arrays and paths in memory."""


def _ct_vector(ds, field, n):
    value = np.asarray(ds.get(field), dtype=float)
    if value.shape != (n,) or not np.isfinite(value).all():
        raise CTGridError("invalid_ct_geometry")
    return value


def _ct_body_air(hu):
    # A 4x coarser grid is used only for the body envelope and lung initialization.
    # Fill the chest first so removal of thin bed structures cannot open a lung.
    coarse = hu[2::4, 2::4]
    tissue = _ct_ndi.binary_closing(coarse > -380)
    filled = _ct_ndi.binary_fill_holes(tissue)
    core = _ct_ndi.binary_erosion(filled, iterations=3)
    labels, count = _ct_ndi.label(core)
    if not count:
        blank = np.zeros_like(core)
        return blank, blank
    main = 1 + np.bincount(labels.ravel())[1:].argmax()
    body = _ct_ndi.binary_dilation(labels == main, iterations=2)
    return body, body & (coarse < -450)


def _ct_pivot(air, origins, dc, dr):
    # Select one connected airway pair or the two largest substantial lung lobes.
    labels, count = _ct_ndi.label(air)
    if not count:
        raise CTGridError("lung_air_not_found")
    sizes = np.bincount(labels.ravel())[1:]
    area = 16 * np.linalg.norm(np.cross(dc, dr))
    step = np.linalg.norm(origins[-1]-origins[0])/(len(origins)-1)
    order = np.argsort(sizes)[::-1][:2]
    keep = np.zeros(count + 1, dtype=bool)
    for i in order:
        if sizes[i] * area * step >= 150_000 and sizes[i] >= .15 * sizes[order[0]]:
            keep[i + 1] = True
    lungs = keep[labels]
    del labels
    profile = _ct_ndi.uniform_filter1d(lungs.sum(axis=(1, 2)) * area, size=5)
    if profile.max() < 8000 or profile.sum() * step < 400_000:
        raise CTGridError("insufficient_lung_air")
    # Drop thin tracheal tails and disconnected pockets of abdominal gas.
    support, _ = _ct_ndi.label(profile > max(1000., .06 * profile.max()))
    lungs[support != support[profile.argmax()]] = False
    k, r, c = np.nonzero(lungs)
    pts = origins[k] + (4 * c + 2)[:, None] * dc + (4 * r + 2)[:, None] * dr
    low, high = np.percentile(pts[:, 2], [.5, 99.5])
    width = high - low
    band = pts[(pts[:, 2] > low + .25 * width) & (pts[:, 2] < low + .7 * width), :2]
    if width < 90 or not len(band):
        raise CTGridError("insufficient_lung_extent")
    lo, hi = np.percentile(band, [1, 99], axis=0)
    if hi[0] - lo[0] < 110 or hi[1] - lo[1] < 60:
        raise CTGridError("insufficient_lung_extent")
    x, y = (lo + hi) / 2
    # Initialization only. In LPS, +x is left, -y anterior and +z superior.
    return np.array([x + 15., y - 20., low + width / 3], dtype=np.float32)


def _ct_read_stack(paths):
    if len(paths) not in (317, 331):
        raise CTGridError("unexpected_ct_slice_count")
    tags = ["Modality", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID",
            "SeriesNumber", "Rows", "Columns", "ImageOrientationPatient",
            "ImagePositionPatient", "PixelSpacing", "SliceThickness", "RescaleSlope",
            "RescaleIntercept", "RescaleType", "SamplesPerPixel", "NumberOfFrames",
            "PhotometricInterpretation", "PixelRepresentation", "BitsAllocated",
            "BitsStored", "HighBit", "PixelData"]
    slices, seen = [], set()
    air = np.empty((len(paths), 128, 128), dtype=bool)
    for i, path in enumerate(paths):
        ds = pydicom.dcmread(path, specific_tags=tags)
        uid = ds.SOPInstanceUID
        pair = (ds.StudyInstanceUID, ds.SeriesInstanceUID)
        if (not uid or not all(pair) or uid in seen or ds.Modality != "CT"
                or int(ds.SeriesNumber) != 4 or int(ds.get("NumberOfFrames", 1)) != 1
                or int(ds.SamplesPerPixel) != 1 or ds.PhotometricInterpretation != "MONOCHROME2"
                or (ds.Rows, ds.Columns) != (512, 512)
                or not np.isclose(float(ds.SliceThickness), 2., atol=.01)):
            raise CTGridError("invalid_ct_series")
        seen.add(uid)
        iop = _ct_vector(ds, "ImageOrientationPatient", 6).reshape(2, 3)
        spacing = _ct_vector(ds, "PixelSpacing", 2)
        ipp = _ct_vector(ds, "ImagePositionPatient", 3)
        if not i:
            ref, pitch, series = iop, spacing, pair
            normal = np.cross(*ref)
            if (not np.allclose(ref @ ref.T, np.eye(2), atol=1e-5)
                    or abs(normal[2]) < .98 or np.any(pitch <= 0)):
                raise CTGridError("invalid_axial_grid")
            dc, dr = ref[0] * pitch[1], ref[1] * pitch[0]
        if (pair != series or not np.allclose(iop, ref, atol=1e-5, rtol=0)
                or not np.allclose(spacing, pitch, atol=1e-5, rtol=0)):
            raise CTGridError("inconsistent_ct_grid")
        slope, bias = float(ds.RescaleSlope), float(ds.RescaleIntercept)
        if (not np.isfinite([slope, bias]).all() or slope <= 0
                or str(ds.get("RescaleType", "HU")).strip().upper() != "HU"):
            raise CTGridError("invalid_hu_rescale")
        hu = ds.pixel_array.astype(np.float32)
        hu *= slope
        hu += bias
        if hu.shape != (512, 512) or not np.isfinite(hu).all():
            raise CTGridError("invalid_ct_pixels")
        body, air[i] = _ct_body_air(hu)
        r, c = np.nonzero(hu > 145)
        inside = body[r // 4, c // 4]
        r, c = r[inside].astype("i2"), c[inside].astype("i2")
        w = np.minimum((hu[r, c] - 145.) / 620., 1.4)
        slices.append((ipp, r, c, w))
    origins = np.array([item[0] for item in slices])
    order = np.argsort(origins @ normal)
    origins = origins[order]
    # Thickness need not equal the center-to-center spacing for overlapping reconstructions.
    step = float((origins[-1]-origins[0]) @ normal)/(len(origins)-1)
    expected = origins[0] + step * np.arange(len(paths))[:, None] * normal
    if (not .3 <= step <= 3. or np.max(np.abs(expected - origins)) > .15
            or np.max(np.abs(np.diff(origins, axis=0) - step * normal)) > .05):
        raise CTGridError("nonuniform_ct_positions")
    return [slices[i] for i in order], _ct_pivot(air[order], origins, dc, dr), dc, dr


def _ct_cloud(paths):
    slices, pivot, dc, dr = _ct_read_stack(paths)
    # Process in native resolution within the sphere. No 3-D HU volume is kept.
    positions, weights = [], []
    for origin, r, c, w in slices:
        if not len(w):
            continue
        points = origin + c[:, None] * dc + r[:, None] * dr
        near = np.sum((points - pivot) ** 2, axis=1) <= 220 ** 2
        if near.any():
            positions.append(points[near].astype("f4"))
            weights.append(w[near].astype("f4", copy=False))
    if not positions:
        raise CTGridError("missing_bone_samples")
    return np.concatenate(positions), np.concatenate(weights), pivot


def ct_bone_cloud(paths):
    """Return XYZ, weights, approximate center. All LPS coordinates are in mm."""
    logger = logging.getLogger("pydicom")
    previous = logger.disabled
    try:
        logger.disabled = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _ct_cloud(paths)
    except CTGridError:
        raise
    except Exception:
        raise CTGridError("ct_read_failed") from None
    finally:
        logger.disabled = previous
