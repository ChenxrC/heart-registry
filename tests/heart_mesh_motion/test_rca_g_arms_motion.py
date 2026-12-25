"""Synthetic branch motion. No case inputs."""

import numpy as np
import pytest

from tools.rca_g_arms_motion import transfer


def fixture():
    p = np.column_stack([np.arange(22), np.zeros((22, 2))])
    fields = np.zeros((2, len(p), 3))
    fields[0, :, 1] = np.linspace(0, 5, len(p))
    weights = np.array([[0, 0], [1, 0], [0.4, 0.3]])
    elastic = np.zeros((3, len(p), 3))
    elastic[2, :, 2] = np.sin(p[:, 0] / 5)
    roots = np.array([[1, 2, 3], [2, 3, 4], [2, 3, 7]])
    return p, fields, weights, elastic, roots


def test_anchor_and_segment_lengths():
    p, fields, weights, elastic, roots = fixture()
    y = transfer(p, fields, weights, elastic, roots)
    np.testing.assert_allclose(y[:, 0], roots)
    np.testing.assert_allclose(y[0], p + roots[0])
    np.testing.assert_allclose(np.linalg.norm(np.diff(y, axis=1), axis=-1), 1)
    assert y[1, -1, 1] > roots[1, 1] + 4
    assert np.ptp(y[2, :, 2]) > 0.5


def test_no_double_counting_of_root_translation():
    p, fields, weights, elastic, roots = fixture()
    a = transfer(p, fields, weights, elastic, roots)
    b = transfer(p, fields + [5, 2, -1], weights, elastic + 7, roots)
    np.testing.assert_allclose(a, b, atol=1e-11)


@pytest.mark.parametrize("invalid", ["weights", "roots", "nan", "edge", "shape"])
def test_reject_invalid_transport(invalid):
    p, fields, weights, elastic, roots = fixture()
    if invalid == "weights":
        weights[0] = [0.6, 0.6]
    if invalid == "roots":
        roots = roots[:, :1]
    if invalid == "nan":
        elastic[2, -1, -1] = np.nan
    if invalid == "edge":
        p[-1] = p[-2]
    if invalid == "shape":
        fields = fields[:, :-1]
    with pytest.raises(ValueError):
        transfer(p, fields, weights, elastic, roots)
