"""Synthetic transverse-plane energy and physical-axis checks, without I/O."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def g(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_g_refine

    return rca_g_refine


def dense_optimum(evidence, step):
    """Nonseparable reference over all 2-D predecessor/successor pairs."""
    n, m, _ = evidence.shape
    cells = np.indices((m, m)).reshape(2, -1).T
    displacement = (cells - m // 2) * step
    local = 0.006 * np.sum(displacement**2, axis=1) - evidence.astype(
        np.float32
    ).reshape(n, -1)
    diff = cells[:, None] - cells[None]
    transition = 0.95 * np.sum((step * diff) ** 2, axis=2)
    transition[np.any(np.abs(diff) > 2, axis=2)] = np.inf
    costs = local[0]
    for price in local[1:]:
        costs = price + np.min(costs[:, None] + transition, axis=0)
    return costs.min()


@pytest.mark.parametrize(
    "n,m,step", [(1, 3, 0.25), (2, 5, 0.5), (21, 7, 0.5), (10, 9, 0.875)]
)
def test_discrete_energy_equals_full_two_dimensional_minimum(g, n, m, step):
    rng = np.random.default_rng(187)
    for _ in range(6):
        values = rng.standard_normal((n, m, m))
        result = g.chain(values, step)
        assert result.shape == (n, 2)
        idx = np.rint(result / step).astype(int) + m // 2
        np.testing.assert_allclose(result, (idx - m // 2) * step)
        assert np.all((idx >= 0) & (idx < m))
        assert np.all(np.abs(np.diff(idx, axis=0)) <= 2)
        score = values.astype(np.float32)[np.arange(n), idx[:, 0], idx[:, 1]]
        energy = (
            0.006 * np.sum(result**2)
            - np.sum(score, dtype=float)
            + 0.95 * np.sum(np.diff(result, axis=0) ** 2)
        )
        assert energy == pytest.approx(dense_optimum(values, step), abs=1e-8)


def test_diagonal_limit_is_per_axis_with_no_edge_wrap(g):
    # Both axes advance the full two-cell step. Every predecessor changes.
    expected = np.array([[0, 6], [2, 4], [4, 2], [6, 0], [4, 1], [4, 3], [2, 5]])
    field = np.zeros((len(expected), 7, 7), np.float32)
    field[np.arange(len(expected)), expected[:, 0], expected[:, 1]] = 50
    prev = field.copy()
    np.testing.assert_allclose(g.chain(field), (expected - 3) * 0.5)
    np.testing.assert_allclose(g.chain(field[::-1]), (expected[::-1] - 3) * 0.5)
    np.testing.assert_array_equal(prev, field)


def test_flat_field_returns_center(g):
    np.testing.assert_array_equal(g.chain(np.ones((11, 41, 41))), np.zeros((11, 2)))


@pytest.mark.parametrize("shape", [(2, 6, 6), (2, 5, 7), (3, 7, 9)])
def test_field_grid_rejects_non_square_or_even(g, shape):
    with pytest.raises(ValueError):
        g.chain(np.zeros(shape))


@pytest.mark.parametrize("bad", [np.inf, np.nan, -np.inf])
def test_field_rejects_nonfinite(g, bad):
    field = np.zeros((4, 5, 5))
    field[1, 0, 0] = bad
    with pytest.raises(ValueError):
        g.chain(field)


def phantom(axis):
    """A parallel displaced bright Gaussian tube in non-isotropic ZYX space."""
    shape = (47, 85, 105)
    pitch = np.array([1.0, 0.5, 0.4])
    center = np.array([23.0, 21.0, 20.0])
    reference = np.repeat(center[None, :], 17, axis=0)
    reference[:, axis] += np.arange(-8.0, 9.0)
    offset = np.array([3.0, -2.0, 4.0])
    offset[axis] = 0
    grid = np.ogrid[:47, :85, :105]
    r2 = sum(
        (grid[k] * pitch[k] - center[k] - offset[k]) ** 2 for k in range(3) if k != axis
    )
    img = np.broadcast_to(
        np.round(690 * np.exp(-0.5 * r2 / 0.9**2) - 35), shape
    ).astype(np.int16)
    return img, pitch, reference, offset


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_anisotropic_zyx_recovery_with_signed_displacements(g, axis):
    img, pitch, ref, offset = phantom(axis)
    # Force discovery from image signal rather than feeding the shifted target.
    raw = ref.copy()
    raw[:, axis] += 1.5
    before = [a.copy() for a in (img, pitch, ref, raw)]
    q = g.refine(img, pitch, ref, raw)
    np.testing.assert_allclose(q, ref + offset, atol=0.25)
    np.testing.assert_allclose(q[:, axis], ref[:, axis], atol=1.0e-8)
    # Traversing the same tube in reverse changes the sign of one basis axis.
    np.testing.assert_allclose(
        g.refine(img, pitch, ref[::-1], raw[::-1]), q[::-1], atol=1.0e-8
    )
    for old, new in zip(before, (img, pitch, ref, raw), strict=True):
        np.testing.assert_array_equal(old, new)


def test_weak_constant_evidence_quantifies_return_to_reference(g):
    img, pitch, ref, _ = phantom(2)
    img.fill(-180)
    raw = ref + [4.0, -6.0, 8.0]
    # argmin .006 |d|² + .002 |d - raw_normal|² = raw_normal / 4.
    # Tangential motion is outside this estimator's 2-D search space.
    np.testing.assert_allclose(
        g.refine(img, pitch, ref, raw), ref + [1.0, -1.5, 0.0], atol=1.0e-8
    )


def test_local_hole_never_uses_phantom_bright_edge(g):
    img, pitch, ref, offset = phantom(0)
    center = int(ref[len(ref) // 2, 0] / pitch[0])
    img[center] = -180
    q = g.refine(img, pitch, ref, ref + offset)
    assert np.max(np.linalg.norm(q - (ref + offset), axis=1)) < 0.5
