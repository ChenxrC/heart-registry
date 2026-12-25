"""Synthetic checks for the offline three-dimensional motion comparison."""

import base64
from types import SimpleNamespace

import numpy as np
import pytest

from tools import rca_g_coupled_view as view


def test_modal_quantization_order_and_bound():
    rng = np.random.default_rng(118)
    modes = rng.normal(size=(15, 213, 3)) * 0.04
    modes[13] = 0
    coeff = rng.normal(size=(60, 15))
    packed = view._pack(modes, 213 * 3)
    scale = np.array(packed["scale"])
    quant = np.frombuffer(base64.b64decode(packed["data"]), "<i2").reshape(15, -1)
    full = modes.reshape(15, -1)
    decoded = quant * scale[:, None]
    assert np.max(np.abs(decoded[13])) == 0
    error = (coeff @ (full - decoded)).reshape(len(coeff), -1, 3)
    bound = 0.5 * np.sqrt(3) * (np.abs(coeff) @ scale)
    assert np.all(np.linalg.norm(error, axis=-1).max(axis=1) <= bound)


def test_surface_vertex_checks():
    sizes = {"1": 9, "4": 12}
    assert view._probes([[1, 2], [4, 3]], sizes) == [[1, 2], [4, 3]]
    for bad in ([[1, 3]], [[4, -1]], [[7, 0]], [[1.0, 1.5]]):
        with pytest.raises(ValueError):
            view._probes(bad, sizes)


def test_missing_is_distinct_from_a_real_zero_and_integer_repeats():
    geometry = SimpleNamespace(centers=np.empty((8, 3)), vertex_index=np.arange(24))
    line = np.array([[10, 10], [20, 20]])
    frame = dict(
        s2=10.0,
        s3=12.0,
        p2=line,
        p3=line,
        c2=line,
        e2=0.0,
        e3=None,
        delta=np.zeros((8, 3)),
        organShift=np.ones(3),
        weights=[0.17, 0.2],
        elastic=np.zeros(15),
        elasticP95=0.0,
    )
    saved = view._frame(frame, geometry)
    assert saved["e2"] == 0 and saved["e3"] is None and saved["measured"]
    # The second view may be held at a recorded number on a fractional DTW step.
    held = view._frame(dict(frame, measured2=False, s3=12.125), geometry)
    assert not held["measured"] and held["e2"] is None
    with pytest.raises(ValueError, match="Residual"):
        view._frame(dict(frame, e3=0.0), geometry)
