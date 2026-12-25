"""Tiny CPU-only denoising experiment with known vessel attenuation."""

import json

import numpy as np
import pytest
import torch

from tools import rca_g_pulse_diffusion as diffusion


def phantom(n=10, h=40, w=46):
    yy, xx = np.mgrid[:h, :w]
    phase = np.linspace(0, np.pi * 2, n, endpoint=False)[:, None, None]
    center = w * (0.45 + 0.15 * np.sin(phase + yy / h * 6))
    trunk = np.exp(-0.5 * ((xx - center) / 3) ** 2)
    arms = np.exp(-0.5 * ((yy - 0.55 * h - 0.3 * (xx - center)) / 2) ** 2) * (
        xx > center
    )
    area = np.maximum(trunk, arms) ** 0.12
    area[area < 0.03] = 0
    channels = np.broadcast_arrays(
        trunk,
        arms,
        trunk * 0.6,
        phase / (np.pi * 2),
        np.sin(phase),
        np.cos(phase),
        0.35 + 0.12 * np.cos(xx * 0.04),
        area,
    )
    c = np.stack(channels, axis=1).astype(np.float32)
    y = ((0.22 + 0.12 * np.sin(phase)) * trunk + 0.15 * arms) * area
    return c, y.astype(np.float32)


@pytest.fixture(scope="module", autouse=True)
def small_cpu_runs():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def fit_result():
    c, y = phantom()
    progress = []
    model, log = diffusion.fit(
        c[:8],
        y[:8],
        steps=45,
        batch_size=4,
        patch=32,
        device="cpu",
        progress=lambda i, n, loss: progress.append((i, n, loss)),
    )
    return model, log, progress, c[8:], y[8:]


def test_heldout_synthetic_darkening_improves_from_wrong_geometry_amplitude(fit_result):
    model, log, progress, c, y = fit_result
    json.dumps(log, allow_nan=False)
    assert len(progress) == 2 and progress[-1][0:2] == (45, 45)
    assert log["history"][-1]["loss"] < log["history"][0]["loss"]
    assert log["parameters"] < 100000 and not model.training
    result = diffusion.predict(model, c, steps=5)
    region = c[:, 7] > 0.1
    mae = np.abs(result - y)[region].mean()
    assert mae < 0.65 * np.abs(diffusion.geometry(c) - y)[region].mean()


def test_shared_spatial_noise_and_outside_support(fit_result):
    model, _, _, c, _ = fit_result
    c = np.repeat(c[:1], 3, axis=0)
    c[:, 7, :, :4] = 0
    c[:, 7, :, 4] = 0.13
    p = diffusion.predict(model, c, seed=57, steps=4, batch_size=2)
    assert p.dtype == np.float32 and p.shape == c[:, 7].shape
    assert np.all(p >= 0) and np.all(p <= c[:, 7])
    assert np.all(p[:, :, :4] == 0)
    np.testing.assert_allclose(p[0], p[2], atol=2e-6)
    np.testing.assert_array_equal(
        p, diffusion.predict(model, c, seed=57, steps=4, batch_size=2)
    )
    assert np.max(abs(p - diffusion.predict(model, c, seed=123, steps=4))) > 1.0e-6


def test_forward_and_deterministic_reverse_share_the_same_residual(fit_result):
    # An oracle that knows x0 must preserve the incoming noise at every DDIM step.
    _, _, _, c, y = fit_result

    class Oracle(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.states = []

        def forward(self, state, context, alpha, sigma):
            self.states.append((state.numpy(), alpha.numpy(), sigma.numpy()))
            return torch.from_numpy(y[:, None])

    model = Oracle()
    out = diffusion.predict(model, c, steps=7)
    initial = model.states[0][0]
    x0 = diffusion.GAIN * (y - diffusion.geometry(c))[:, None]
    assert len(model.states) == 7
    for x, a, s in model.states:
        np.testing.assert_allclose(x, a * x0 + s * initial, atol=2.0e-6)
    np.testing.assert_array_equal(out, y)


def test_validates_shapes_and_ranges(fit_result):
    model, _, _, c, y = fit_result
    with pytest.raises(ValueError, match="conditioning"):
        diffusion.predict(model, c[:, :7])
    with pytest.raises(ValueError, match="normalized target"):
        diffusion.fit(c, y[:, None], steps=1, device="cpu")
    with pytest.raises(ValueError, match="support"):
        diffusion.fit(c * 0, y, steps=1, device="cpu")
    with pytest.raises(ValueError, match="steps"):
        diffusion.predict(model, c, steps=0)
    bad = c.copy()
    bad[0, 7, 0, 0] = np.nan
    with pytest.raises(ValueError, match="channels"):
        diffusion.geometry(bad)
