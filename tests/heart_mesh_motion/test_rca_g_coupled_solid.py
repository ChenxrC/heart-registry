"""Synthetic checks for the condensed energy and the global full-frame matching."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
try:
    import rca_g_coupled_solid as solid
    import rca_g_coupled_path as scan
    import rca_g_coupled_fit as model
finally:
    sys.path.pop(0)


def test_lame_energy_direct():
    rng = np.random.default_rng(7)
    grid = rng.normal(size=(77, 3))
    sites = rng.normal(size=(5, 3))
    c = rng.normal(size=(5, 3))
    r = 2.0
    k = solid.energy(grid, sites, r)
    diff = sites[None] - grid[:, None]
    phi = np.exp(-0.5 * (diff**2).sum(2) / r**2)
    du = (phi[:, :, None] * diff / r**2).transpose(0, 2, 1) @ c
    strain = (du + du.transpose(0, 2, 1)) * 0.5
    expected = (
        2 * np.sum(strain**2, axis=(1, 2))
        + 2 * np.trace(du, axis1=1, axis2=2) ** 2
        + np.sum((phi @ c) ** 2, axis=1) / 36**2
    )
    np.testing.assert_allclose(
        c.ravel() @ k @ c.ravel(), np.mean(expected), rtol=1.0e-11
    )


def test_condensed_energy_and_separation():
    rng = np.random.default_rng(881)
    pts = rng.uniform(-18, 18, size=(32, 3))
    normal = model.unit(rng.normal(size=(32, 3)))
    basis = rng.normal(size=(32, 5))
    sites = pts[::4]
    t, h, g = solid.solve_transfer(pts, normal, basis, sites, pts, 14.0)
    assert np.linalg.eigvalsh(h).min() > 0
    f = np.exp(
        -0.5 * np.sum((pts[:, None, :] - sites[None, :, :]) ** 2, axis=2) / 14.0**2
    )
    z = rng.normal(size=15)
    displacement = f @ (t @ z).reshape(-1, 3)
    res = basis @ z.reshape(5, 3)
    np.testing.assert_allclose((g @ z).reshape(-1, 3), res - displacement, atol=1.0e-10)

    def energy(c):
        gap = res - f @ c.reshape(-1, 3)
        return (
            0.42 * np.sum(gap**2) + 0.58 * np.sum((gap * normal).sum(1) ** 2)
        ) / len(pts) + c @ (
            solid.energy(pts, sites, 14.0) * 14**2 + np.eye(len(c)) * 2.0e-5
        ) @ c

    assert energy(t @ z) == pytest.approx(z @ h @ z)
    assert energy(t @ z) < energy(np.zeros(len(t)))


def test_continuous_path_contains_every_exposure_once_or_twice():
    scores = np.zeros((27, 36))
    scores[6] = 1.0
    scores[:, 22] = 1.0
    pairs = scan.path(scores, model.CORE)
    assert pairs[0] == (1, 1) and pairs[-1] == (27, 36)
    assert set(model.CORE) <= set(pairs)
    for v, n in enumerate((27, 36)):
        a = np.asarray(pairs)[:, v]
        assert set(a) == set(range(1, n + 1))
        assert np.max(np.bincount(a)) <= 2
        recommended = scan.matches(pairs, scores, model.CORE, v)
        assert len(recommended) == n
        assert all(recommended[t[v] - 1] == t[1 - v] for t in model.CORE)
        assert np.all(np.diff(recommended) >= 0)
    with pytest.raises(ValueError):
        scan.path(scores, [(2, 1), (1, 12)])


def test_weak_image_gradient():
    class Grid:
        def forward(self, xyz):
            return xyz, lambda g: g

    rng = np.random.default_rng(2)
    x = rng.random(6400)
    d = rng.normal(size=x.shape)
    f = model.Signal(Grid(), rng.random((240, 240)))
    v, g = f(x)
    assert 0 <= v <= 1
    fd = (f(x + 1.0e-5 * d)[0] - f(x - 1.0e-5 * d)[0]) / 2.0e-5
    assert g @ d == pytest.approx(fd, abs=1.0e-7)
