"""Small offline conditional XA darkening model. No model or dataset downloads.

For a clean darkening map Y and geometry-only renderer G the diffusion variable
is x0 = 3 (Y - G). Training adds VP cosine noise; the network predicts the clean
map, equivalent to x0 prediction. Sampling uses the deterministic DDIM update.
The soft domain gates Y once, never the already masked training target.

Channel order: trunk, arms, depth, angle, phase sin, phase cos, background,
soft support. The two phase channels are signed, the rest lie in [0,1].
Generated images are conditional renderings, not measurements or labels.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GAIN = 3.0


def _array(cond):
    c = np.asarray(cond, dtype=np.float32)
    if c.ndim != 4 or c.shape[1] != 8 or not c.shape[0] or min(c.shape[-2:]) < 8:
        raise ValueError("Expected nonempty conditioning [N,8,H,W], H and W >= 8")
    if (
        not np.isfinite(c).all()
        or c.max() > 1.0001
        or c.min() < -1.0001
        or c[:, :4].min() < -0.0001
        or c[:, 6:].min() < -0.0001
    ):
        raise ValueError("Condition channels must be in [0,1] except signed sin/cos")
    return np.ascontiguousarray(c)


def geometry(cond):
    """Untrained reference renderer [N,H,W], same support as the learned model."""
    c = _array(cond)
    return np.clip(0.70 * c[:, 0] + 0.45 * c[:, 1], 0, 1) * np.clip(c[:, 7], 0, 1)


def _prior(c):
    return (0.70 * c[:, :1] + 0.45 * c[:, 1:2]).clamp(0, 1) * c[:, 7:8].clamp(0, 1)


def _conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.SiLU())


class PulseDenoiser(nn.Module):
    """Local two-resolution encoder/decoder without crop-dependent normalization."""

    def __init__(self):
        super().__init__()
        self.full = nn.Sequential(_conv(11, 16), _conv(16, 16))
        self.half_res = nn.Sequential(_conv(16, 24, 2), _conv(24, 24))
        self.deep = nn.Sequential(_conv(24, 40, 2), _conv(40, 40), _conv(40, 40))
        self.up = nn.Sequential(_conv(64, 24), _conv(24, 24))
        self.head = nn.Sequential(_conv(40, 16), nn.Conv2d(16, 1, 3, 1, 1))

    def forward(self, x, c, alpha, sigma):
        timing = torch.cat([alpha, sigma], 1).expand(-1, -1, *x.shape[-2:])
        hi = self.full(torch.cat([x, c, timing], 1))
        lo = self.half_res(hi)
        deep = F.interpolate(self.deep(lo), size=lo.shape[-2:], mode="nearest")
        mid = self.up(torch.cat([lo, deep], 1))
        local = F.interpolate(mid, size=hi.shape[-2:], mode="nearest")
        residual = self.head(torch.cat([hi, local], 1)).float()
        anchor = 4 * (0.70 * c[:, :1] + 0.45 * c[:, 1:2]).clamp(0, 1) - 2.5
        return torch.sigmoid(anchor + residual) * c[:, 7:8].clamp(0, 1)


def _locations(c, batch_size, patch, steps, rng):
    """Uniform image sampling. Prefer projected vessel crops, not target peaks."""
    n, _, h, w = c.shape
    indices = rng.integers(n, size=(steps, batch_size))
    y = rng.integers(h - patch + 1, size=indices.shape)
    x = rng.integers(w - patch + 1, size=indices.shape)
    biased = rng.random(size=indices.shape) < 0.85
    for i in range(n):
        yy, xx = np.nonzero(((c[i, 0] + c[i, 1]) > 0.12) & (c[i, 7] > 0.2))
        if not len(yy):
            continue
        mask = (indices == i) & biased
        ids = rng.integers(len(yy), size=mask.sum())
        margin = patch // 8
        for d, values, limit in [(y, yy, h), (x, xx, w)]:
            shift = rng.integers(margin, patch - margin, size=ids.shape)
            d[mask] = np.clip(values[ids] - shift, 0, limit - patch)
    return np.stack((indices, y, x), axis=1)


def _loss(pred, truth, cond):
    # The soft region and geometric core prevent the mostly empty crop from
    # overwhelming the small vessel. Compare derivatives to measured details.
    weight = (
        0.03 + 0.45 * cond[:, 7:8] + 0.52 * (cond[:, :1] + cond[:, 1:2]).clamp(0, 1)
    )
    error = pred - truth
    photo = (weight * (error.square() + 0.08 * error.abs())).sum() / weight.sum()
    edge = 0
    for d in (-1, -2):
        local = weight.narrow(d, 1, weight.shape[d] - 1)
        edge = edge + (local * torch.diff(error, dim=d).abs()).sum() / local.sum()
    return photo + 0.035 * edge


def fit(
    cond,
    target,
    *,
    steps,
    device,
    seed=42,
    batch_size=6,
    patch=96,
    lr=0.001,
    progress=None,
):
    """Fit and return an EMA denoiser on device and a JSON-safe learning log.

    progress(step, total, loss) is called at step 1, every 100 steps and the end.
    """
    c = _array(cond)
    y = np.asarray(target, dtype=np.float32)
    if (
        y.shape != (len(c), *c.shape[-2:])
        or not np.isfinite(y).all()
        or y.min() < 0
        or y.max() > 1
    ):
        raise ValueError("Expected finite normalized target [N,H,W]")
    if min(steps, batch_size) < 1 or patch < 8 or lr <= 0:
        raise ValueError("Invalid training configuration")
    if not np.any(c[:, 7] > 0):
        raise ValueError("Training set contains no projected support")
    size = min(patch, *c.shape[-2:])
    device = torch.device(device)
    cuda = device.type == "cuda"
    amp = cuda and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    # Keep parameter initialization reproducible without changing caller RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = PulseDenoiser()
    model = model.to(device=device, memory_format=torch.channels_last).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=1.0e-4, foreach=True
    )
    packed = np.concatenate([c, y[:, None]], axis=1).transpose(0, 2, 3, 1).copy()
    data = torch.from_numpy(packed).to(device)
    locations = torch.from_numpy(_locations(c, batch_size, size, steps, rng)).to(device)
    axis = torch.arange(size, device=device)
    losses = []
    log = []
    start = time.perf_counter()
    for i, (ids, rows, cols) in enumerate(locations.unbind(0), 1):
        crop = data[
            ids[:, None, None],
            rows[:, None, None] + axis[None, :, None],
            cols[:, None, None] + axis,
        ]
        # Paired mirror augmentation preserves channels, support and measured target.
        flip = int(rng.integers(4))
        if flip:
            crop = crop.flip([d for d in (1, 2) if flip & d])
        crop = crop.permute(0, 3, 1, 2)
        ctx, truth = crop[:, :8], crop[:, 8:9]
        clean = GAIN * (truth - _prior(ctx))
        phase = torch.rand((batch_size, 1, 1, 1), device=device, generator=generator)
        # Explicitly train the first DDIM step where no clean signal remains.
        phase = torch.where(phase > 0.85, 1.0, phase / 0.85) * (math.pi / 2)
        alpha, sigma = phase.cos().clamp_min(0), phase.sin()
        noisy = alpha * clean + sigma * torch.randn(
            clean.shape, device=device, generator=generator
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            pred = model(noisy, ctx, alpha, sigma)
        loss = _loss(pred, truth, ctx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if i % 4 == 0 or i == steps:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(model.parameters()),
                    max(0.1, 4 / max(i, 4)),
                )
        losses.append(loss.detach())
        if i == 1 or i % 100 == 0 or i == steps:
            value = float(torch.stack(losses).mean().item())
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite diffusion loss")
            log.append(dict(step=i, loss=value))
            losses.clear()
            if progress is not None:
                progress(i, steps, value)
    return ema, dict(
        steps=steps,
        batch_size=batch_size,
        patch=size,
        seed=seed,
        lr=lr,
        images=len(c),
        device=str(device),
        bf16=amp,
        history=log,
        elapsed_s=time.perf_counter() - start,
        parameters=sum(p.numel() for p in ema.parameters()),
        training="cosine VP, clean residual prediction, EMA, darkening and gradient loss",
    )


@torch.inference_mode()
def predict(model, cond, *, seed=42, steps=12, batch_size=4):
    """DDIM with eta=0 and a single shared spatial noise field across frames."""
    if steps < 1 or batch_size < 1:
        raise ValueError("Positive inference steps and batch size required")
    c = _array(cond)
    device = next(model.parameters()).device
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((1, 1, *c.shape[-2:]), generator=generator).to(device)
    result = []
    times = np.linspace(math.pi / 2, 0, steps + 1)
    for begin in range(0, len(c), batch_size):
        ctx = torch.from_numpy(c[begin : begin + batch_size]).to(
            device=device, memory_format=torch.channels_last
        )
        prior = _prior(ctx)
        state = noise.expand_as(prior)
        for angle, previous in zip(times, times[1:]):
            alpha, sigma = math.cos(angle), math.sin(angle)
            a = ctx.new_full((len(ctx), 1, 1, 1), alpha)
            s = ctx.new_full((len(ctx), 1, 1, 1), sigma)
            pred = model(state, ctx, a, s)
            x0 = GAIN * (pred - prior)
            epsilon = (state - alpha * x0) / sigma
            state = math.cos(previous) * x0 + math.sin(previous) * epsilon
        result.append(pred[:, 0].cpu().numpy())
    return np.concatenate(result, axis=0)
