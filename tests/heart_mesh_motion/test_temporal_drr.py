"""Independent CPU checks for the synthetic time-dependent DRR experiment."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from tools import temporal_drr as drr


def _axes(view):
    """World-space detector axes via explicit extrinsic Y, then X rotation."""
    yaw, pitch = np.radians(drr.ANGLES[view])
    a, b = np.cos(yaw), np.sin(yaw)
    c, d = np.cos(pitch), np.sin(pitch)
    return np.array([[a, 0, b], [b * d, c, -a * d], [-b * c, d, a * c]])


def _quadrature(source, pixel, center, sigma, peak):
    """Numerically integrate the 3D density along the finite ray in world mm."""
    length = np.linalg.norm(pixel - source)
    direction = (pixel - source) / length
    nearest = (center - source) @ direction

    def attenuation(s):
        x = source + s * direction - center
        return peak * np.exp(-0.5 * (x @ x) / sigma**2)

    # Resolve the narrow peak even on a metre-long ray.
    breaks = nearest + sigma * np.array([-12, -4, 0, 4, 12])
    assert breaks.min() > 0 and breaks.max() < length
    return quad(attenuation, 0, length, points=breaks, epsabs=1e-13, epsrel=1e-12)[0]


@pytest.mark.parametrize("view", [0, 1, 2])
def test_projection_and_ray_integral_against_finite_world_space_quadrature(view):
    x = np.array([[14.0, -18.0, -6.0], [14.7, -18.2, -5.0]])
    sigmas = np.array([0.9, 1.7])
    peaks = np.array([0.32, 0.26])
    u, v, n = _axes(view)
    source = -drr.SOD * n
    spacing = drr.PIXEL * drr.SID / drr.SOD
    center = (drr.SIZE - 1) / 2
    # Intersection of the line source->x with the plane of the detector.
    p = source + (x - source) * (drr.SID / ((x - source) @ n))[:, None]
    expected = center + p @ np.stack([u, -v]).T / spacing
    np.testing.assert_allclose(drr.project(x, view), expected, atol=1e-11, rtol=0)
    image = drr.rays(
        torch.from_numpy(x[None]),
        view,
        torch.from_numpy(sigmas),
        torch.from_numpy(peaks),
    )[0]
    for dj, di in [(0, 0), (-1, 2), (2, -3)]:
        j, i = np.rint(expected[0]).astype(int) + [dj, di]
        pixel = source + drr.SID * n + spacing * ((j - center) * u - (i - center) * v)
        value = sum(
            _quadrature(source, pixel, *args)
            for args in zip(x, sigmas, peaks, strict=True)
        )
        assert float(image[i, j]) == pytest.approx(value, rel=1e-10, abs=1e-12)


def test_clipping_never_accumulates_off_detector_mass_on_an_edge():
    points = torch.tensor(
        [[[300.0, 300.0, 0.0]], [[0.0, 0.0, 0.0]]], dtype=torch.float64
    )
    ones = torch.ones(1, dtype=torch.float64)
    images = drr.rays(points, 0, ones, ones)
    assert images[0].count_nonzero().item() == 0
    assert images[1].sum().item() > 0
    assert images[1, [0, -1]].count_nonzero().item() == 0


def test_exposure_midpoints_and_photon_domain_averaging():
    t = torch.tensor([0.0, 0.99], dtype=torch.float64)
    e = drr.exposure(t, 5)
    torch.testing.assert_close(e.mean(1), t)
    torch.testing.assert_close(
        torch.diff(e, dim=1), torch.full_like(e[:, 1:], drr.EXPOSURE / 5)
    )
    tau = torch.tensor([0.1, 2.0, 4.0], dtype=torch.float64).reshape(1, 3, 1, 1)
    expected = -np.log(np.exp(-tau.numpy()).mean(1))
    np.testing.assert_allclose(drr.integrate(tau).numpy(), expected, atol=1e-13)
    assert drr.integrate(tau).item() < tau.mean().item()
    # Very dark rays should remain finite even where direct exp(-tau) underflows.
    torch.testing.assert_close(drr.integrate(tau + 1200), drr.integrate(tau) + 1200)


def test_periodic_spline_partition_and_c2_seam():
    t = torch.linspace(-1.23, 2.03, 173, dtype=torch.float64)
    w = drr.spline(t)
    assert w.min().item() >= 0
    torch.testing.assert_close(w.sum(-1), torch.ones_like(t))
    torch.testing.assert_close(drr.spline(t + 1), w)
    eps = 1.0e-10
    t = torch.tensor([1 - eps, eps], dtype=torch.float64, requires_grad=True)
    y = drr.spline(t) @ torch.arange(drr.K, dtype=t.dtype)
    v = torch.autograd.grad(y.sum(), t, create_graph=True)[0]
    a = torch.autograd.grad(v.sum(), t)[0]
    for derivative in (y, v, a):
        torch.testing.assert_close(derivative[0], derivative[1], atol=2e-5, rtol=0)


def test_time_delay_gradient_through_spline_projection_and_exposure():
    phase = torch.arange(drr.K, dtype=torch.float64) * 2 * np.pi / drr.K
    controls = torch.stack(
        [phase.sin(), 0.6 * phase.cos(), 0.4 * (2 * phase).sin()], dim=1
    )
    t = torch.tensor([0.0, 0.32, 0.96], dtype=torch.float64)
    sigma = t.new_tensor([1.2])
    peak = t.new_tensor([0.45])

    def signal(lag):
        times = drr.exposure(t + lag / drr.COUNT, 3)
        points = (drr.spline(times) @ controls).reshape(-1, 1, 3)
        image = drr.rays(points, 1, sigma, peak)
        # Use the centre pixel, away from the numerical support cutoff.
        center = image[:, drr.SIZE // 2, drr.SIZE // 2].reshape(3, 3)
        return drr.integrate(center) @ t.new_tensor([1.0, 0.1, 0.2])

    lag = torch.tensor(0.23, dtype=torch.float64, requires_grad=True)
    grad = torch.autograd.grad(signal(lag), lag)[0]
    h = 1e-5
    fd = (signal(lag.detach() + h) - signal(lag.detach() - h)) / (2 * h)
    assert abs(grad.item()) > 1e-4
    torch.testing.assert_close(grad, fd, atol=1e-9, rtol=1e-7)


def test_truth_is_periodic_anchored_and_has_unmodelled_local_motion():
    x, _, paths = drr.tree()
    assert len({i for path in paths for i in path}) == len(x)
    np.testing.assert_allclose(drr.truth(0.57, x), x, atol=1e-12)
    np.testing.assert_allclose(drr.truth(drr.T, x), drr.truth(drr.T + 1, x), atol=1e-12)
    basis = drr.modes(x).reshape(6, -1).T
    displacements = (drr.truth(drr.T, x) - x).reshape(len(drr.T), -1).T
    coeff = np.linalg.lstsq(basis, displacements, rcond=None)[0]
    # Exact parameter recovery must not constitute an exact phantom match.
    assert np.abs(displacements - basis @ coeff).max() > 0.1


def test_training_receives_only_nominal_nonheld_ab_frames_and_ct_shapes(monkeypatch):
    """Poison the held frames, third view and all clean images before splitting."""
    np.testing.assert_array_equal(drr.HOLD, [2, 7, 12, 17, 22])
    train = np.delete(np.arange(25), [2, 7, 12, 17, 22])
    np.testing.assert_array_equal(drr.TRAIN, train)
    frames = np.full((3, 25, drr.SIZE, drr.SIZE), np.nan, np.float32)
    for v in (0, 1):
        frames[v, train] = (100 * v + train)[:, None, None]
    clean = np.full_like(frames, np.nan)
    ct = drr.truth(np.array([0.45, 0.57, 0.69]), drr.tree()[0])
    methods = []

    def inspect_training(images, times, shapes, sigma, peak, method, device):
        assert images.shape == (2, 20, drr.SIZE, drr.SIZE)
        assert np.isfinite(images).all()
        for v in (0, 1):
            np.testing.assert_array_equal(images[v, :, 0, 0], 100 * v + train)
        np.testing.assert_allclose(times, train / 25, atol=1e-14)
        np.testing.assert_allclose(shapes, ct, atol=1e-12)
        methods.append(method)
        return None, {}

    class ScoringStarted(Exception):
        """Stop after exercising the complete split, before report generation."""

    def finished_training(*args, **kwargs):
        raise ScoringStarted

    monkeypatch.setattr(drr, "simulate", lambda *a, **kw: (frames, clean))
    monkeypatch.setattr(drr, "fit", inspect_training)
    monkeypatch.setattr(drr, "evaluate_results", finished_training)
    with pytest.raises(ScoringStarted):
        drr.solve_run("cpu", 7, None)
    assert sorted(methods) == ["fixed", "frame", "joint"]


def test_fit_objective_does_not_query_generator_or_true_lag(monkeypatch):
    """Evaluate each actual loss and gradient at its initial guess on a tiny case."""

    def forbidden(*args, **kwargs):
        pytest.fail("The estimator accessed the phantom motion oracle")

    monkeypatch.setattr(drr, "truth", forbidden)
    monkeypatch.setattr(drr, "simulate", forbidden)
    monkeypatch.setattr(drr, "DELAY", float("nan"))
    monkeypatch.setattr(drr, "SIZE", 24)
    x = drr.tree()[0][::12] * 0.2
    ct = np.stack([x + [1.0, 0.0, 0.0], x, x + [0.0, 1.0, 0.0]])
    times = drr.T[[0, 6, 14]]
    observations = (
        np.random.default_rng(7).normal(size=(2, len(times), 24, 24)).astype(np.float32)
    )
    sigma = torch.ones(len(x), dtype=torch.float32)
    peak = 0.2 * sigma
    calls = []

    def probe(fun, x0, **kwargs):
        value, grad = fun(x0)
        assert np.isfinite(value) and np.isfinite(grad).all()
        assert grad.shape == x0.shape
        calls.append(value)
        return SimpleNamespace(x=x0, fun=value, nit=0, success=True, status=0)

    monkeypatch.setattr(drr, "minimize", probe)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for method in ("frame", "fixed", "joint"):
            calls.clear()
            estimate, log = drr.fit(observations, times, ct, sigma, peak, method, "cpu")
            assert calls and log["lag"] == 0
            assert np.isfinite(estimate(drr.T[drr.HOLD])).all()
            if method != "frame":
                np.testing.assert_allclose(estimate(np.array([0.57]))[0], x, atol=1e-6)
    finally:
        torch.set_num_threads(threads)
