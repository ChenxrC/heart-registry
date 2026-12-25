"""CTA transfer checks on a synthetic reference and known linear response."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.rca_g_4d_fit import shape_basis
from tools.rca_g_cine_geometry import Geometry
from tools.rca_g_coupled_probe import probe


def _scene():
    x = np.c_[np.arange(-30, 31, 10), np.zeros((7, 2))]
    g = Geometry([], np.empty(0), x, np.empty(0), 70.0)
    origin = np.array([0.35, -0.08, 0.12])
    object.__setattr__(g, "centers", origin + g.display_delta(x))
    coeff = np.arange(-15, 15, dtype=float).reshape(2, 5, 3) / 10
    shifts = np.array([[2.0, -1.0, 0.6], [1.3, -0.9, 2.0]])
    rca = shifts[:, None] + shape_basis(x) @ coeff
    modes, fields = {}, {}
    rng = np.random.default_rng(5318)
    for i in range(1, 6):
        # First vertex is within 12 mm of a segment but not a centerline node.
        vertices = np.array([[5, 11.8, 0], [10, 2, 0], [12, 24, 0], [1, 0, 22]])
        g.parts.append(dict(id=i, v=(origin + g.display_delta(vertices)).ravel()))
        response = rng.normal(size=(15, 4, 3)) / 3.0
        modes[str(i)] = g.display_delta(response)
        # Construct the comparison signal with explicit xyz-first indexing.
        moved = np.broadcast_to(shifts[:, None], (2, 4, 3)).copy()
        for j in range(5):
            for c in range(3):
                moved += coeff[:, j, c, None, None] * response[j * 3 + c]
        fields[f"organ{i}"] = g.display_delta(moved)
    return SimpleNamespace(x=x, geo=g, modes=rca, fields=fields), modes


def test_known_field_recovered_without_xa_or_organ_coefficients():
    e, modes = _scene()
    t = probe(e, modes)
    assert t["near_count"] == 10 and t["all_count"] == 20
    assert all(k == 2 for k in t["near_by_label"].values())
    for phase in ("45", "69"):
        assert t["phases"][phase]["rca_fit_mean_mm"] < 1e-12
        for key in ("near", "far", "all"):
            row = t["phases"][phase][key]
            assert row["elastic"]["p95_mm"] < 1e-12
            assert row["shift"]["mean_mm"] > 0.1
            assert row["shift"]["shape_mean_mm"] == pytest.approx(
                row["zero"]["shape_mean_mm"]
            )
    json.dumps(t, allow_nan=False)


def test_comparison_only_translation_does_not_change_shape_or_refit_transfer():
    e, modes = _scene()
    for target in e.fields.values():
        target[0] += e.geo.display_delta([3.0, 4.0, 0.0])
    result = probe(e, modes)
    for key in ("near", "far", "all"):
        assert result["mean"][key]["elastic"]["mean_mm"] == pytest.approx(2.5)
        assert result["phases"]["45"][key]["elastic"]["p95_mm"] == pytest.approx(5)
        assert result["mean"][key]["elastic"]["shape_p95_mm"] < 1e-12


def test_constant_translation_does_not_create_local_motion():
    e, modes = _scene()
    e.modes[:] = [1.5, 0.0, 0.0]
    for target in e.fields.values():
        target[:] = 0.0
    t = probe(e, modes)
    assert t["mean"]["far"]["elastic"]["mean_mm"] == pytest.approx(1.5)
    assert t["mean"]["far"]["elastic"]["shape_mean_mm"] < 1e-12
    assert t["mean"]["all"]["zero"]["mean_mm"] == 0.0


def test_wrong_mode_count_rejected():
    e, modes = _scene()
    modes["2"] = modes["2"][:-1]
    with pytest.raises(ValueError, match="elastic modes"):
        probe(e, modes)
