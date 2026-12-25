"""H transport and seed search on synthetic phantoms with no external models."""

import json

import numpy as np
import pytest
from scipy import ndimage as ndi

from tools import rca_h_ct as h


def phantom():
    shape = (100, 110, 108)
    z, y, x = np.ogrid[:100, :110, :108]
    d = np.array([0.75, 0.65, 0.65])
    labels = np.zeros(shape, np.uint8)
    labels[(((x - 55) * 0.65) ** 2 + ((y - 62) * 0.65) ** 2 < 9.0**2) & (z > 55)] = 6
    labels[
        (((x - 24) * 0.65) ** 2 + ((y - 58) * 0.65) ** 2 < 10.0**2)
        & (z > 30)
        & (z < 70)
    ] = 4
    labels[
        (((x - 49) * 0.65) ** 2 + ((y - 28) * 0.65) ** 2 < 10.0**2)
        & (z > 18)
        & (z < 70)
    ] = 5
    center = np.zeros_like(labels, bool)
    for t in np.linspace(0, 1, 110):
        center[
            round(66 - 45 * t),
            round(62 - 77 * t * (1 - t)),
            round(45 - 32 * np.sin(4 * t)),
        ] = True
    image = np.where(labels == 6, 430, 20).astype(np.int16)
    image[ndi.distance_transform_edt(~center, sampling=d) < 2.1] = 405
    labels[(image == 405) & (labels != 6)] = 0
    return image, d, labels


def test_arterial_mask_proposes_right_anterior_chain():
    raw, d, labels = phantom()
    candidates = h.suggest(raw, d, labels)
    assert candidates and candidates[0].shape[1] == 3
    p = candidates[0]
    assert p[0, 0] < 45 and p[0, 2] > 52 and p[-1, 2] < 27
    assert ndi.map_coordinates(raw, p[:, ::-1].T, order=1).min() > 160
    assert not h.suggest(np.zeros_like(raw), d, labels)


def test_xyz_transport_with_non_isotropic_voxels():
    pytest.importorskip("SimpleITK")
    _, y, x = np.ogrid[:40, :46, :56]
    shape = (40, 46, 56)
    d = np.array([0.7, 0.6, 0.5])
    vols = {
        p: np.where(
            (((x - 18 - k) * 0.5) ** 2 + ((y - 26 - k) * 0.6) ** 2 < 2.2**2), 430, 10
        ).astype(np.int16)
        + np.zeros(shape, np.int16)
        for p, k in zip(h.KNOTS, [2, 0, -2], strict=True)
    }
    labels = np.zeros(shape, np.uint8)
    seeds = [[18, 26, 31], [18, 26, 18], [18, 26, 8]]
    lines, qc = h.trace(vols, d, labels, seeds)
    assert all(lines[78].shape == line.shape for line in lines.values())
    assert np.allclose(lines[70].mean(axis=0), [20, 28, 19.5], atol=0.25)
    assert np.allclose(lines[86].mean(axis=0), [16, 24, 19.5], atol=0.25)
    assert all(qc["phases"][s]["supported_fraction"] == 1 for s in h.KNOTS)
    assert qc["midpoint_p95_mm"] < 0.15 and not qc["independent_midpoint"]
    assert json.dumps(qc, allow_nan=False)


def test_reject_wrapped_seed_and_wrong_phase():
    raw, d, labels = phantom()
    volumes = dict.fromkeys(h.KNOTS, raw)
    with pytest.raises(ValueError, match="outside"):
        h.trace(volumes, d, labels, [[-1, 0, 0], [14, 4, 8]])
    with pytest.raises(ValueError, match="phases"):
        h.trace({78: raw}, d, labels, [[2, 3, 4], [6, 3, 1]])
    with pytest.raises(ValueError, match="spacing"):
        h.suggest(raw, -d, labels)
