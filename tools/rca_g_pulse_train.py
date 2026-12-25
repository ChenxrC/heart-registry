"""Memory-only G training and five-view XA synthesis. Archive optional weights via SFTP."""

import argparse
import getpass
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import cv2
import torch
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_pulse_render as render, rca_g_pulse_diffusion as diff
else:
    import rca_g_pulse_render as render
    import rca_g_pulse_diffusion as diff


def connect(host):
    import paramiko

    if not sys.stdin.isatty():
        raise RuntimeError("Use a terminal to enter the SSH password")
    user = paramiko.SSHConfig.from_path(str(Path.home() / ".ssh/config")).lookup(host)[
        "user"
    ]
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(
        host,
        username=user,
        password=getpass.getpass("SSH password (non-echo): "),
        allow_agent=False,
        look_for_keys=False,
        timeout=9,
        auth_timeout=10,
    )
    client.get_transport().set_keepalive(20)
    return client


def save_weights(client, model, log, coefs):
    # The server receives a non-pickle array of weights and training metadata only.
    from datetime import datetime, timezone

    payload = io.BytesIO()
    params = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(payload, **params, coefs=coefs, training=json.dumps(log))
    with client.open_sftp() as sftp:
        base = sftp.normalize(".") + "/rca_pulse_models"
        try:
            mode = sftp.lstat(base).st_mode
        except FileNotFoundError:
            sftp.mkdir(base, mode=0o700)
            mode = sftp.lstat(base).st_mode
        import stat

        if not stat.S_ISDIR(mode) or (mode & 0o077):
            raise RuntimeError("Need private model directory")
        name = "pulse_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".npz"
        with sftp.open(base + "/" + name, "wx") as h:
            h.write(payload.getvalue())
        with sftp.open(base + "/" + name, "rb") as h:
            if h.read() != payload.getvalue():
                raise RuntimeError("Checkpoint verification failed")
    print("Verified weights", name, len(payload.getvalue()), flush=True)
    return name


def read_checkpoint(client, name, device):
    if not re.fullmatch(r"pulse_[0-9]{8}T[0-9]{6}Z\.npz", name):
        raise ValueError("Need a pulse model filename")
    with client.open_sftp() as sftp:
        with sftp.open(sftp.normalize(".") + "/rca_pulse_models/" + name, "rb") as h:
            payload = h.read(1024 * 1024)
    model = diff.PulseDenoiser()
    with np.load(io.BytesIO(payload), allow_pickle=False) as a:
        model.load_state_dict({k: torch.from_numpy(a[k]) for k in model.state_dict()})
        log = json.loads(str(a["training"]))
        log["archive"] = name
        return model.eval().to(device), log, a["coefs"]


def transmission(c):
    # A modest circular tube opacity. No patient-specific iodine calibration.
    tau = 1.16 * c[:, 0] + 0.53 * c[:, 1]
    return (
        np.clip(255.0 * c[:, 6] * (1.0 - np.exp(-tau)) / render.GAIN, 0.0, 1.0)
        * c[:, 7]
    )


def guided(c, raw):
    # Shared-dose structural anchor to prevent the stochastic appearance model
    # from cutting through the projected trunk on bright background regions.
    smoothed = np.stack([cv2.GaussianBlur(a, (5, 5), 1.0) for a in raw])
    return 0.55 * transmission(c) + 0.45 * np.minimum(smoothed, c[:, 7])


def images(model, c, coefs):
    raw = diff.predict(model, c)
    return [
        render.compose(c, y) for y in (render.baseline(c, coefs), guided(c, raw), raw)
    ]


def prompt(model, data, *, angle_fraction, step, curves=None, seed=42):
    """Generate one 240² view in memory from 3D controls, without exposing the XA target."""
    if not 6 <= step <= 22:
        raise ValueError("Synthesis is limited to steps 6 through 22")
    c = data.condition(angle_fraction, step, curves)[None]
    y = diff.predict(model, c, seed=seed)
    return dict(
        kind="synthetic",
        raw=render.compose(c, y)[0],
        guided=render.compose(c, guided(c, y))[0],
    )


def evaluate(data, model, coefs, ctx, truth, device, steps):
    keys = render.TEST_KEYS
    c, y, real = data.measured(keys)
    geo, synth, raw = images(model, c, coefs)
    core = c[:, 0] + c[:, 1] > 0.30

    def mae(image):
        return np.array(
            [np.mean(abs(a - b)[m]) for a, b, m in zip(image, real, core, strict=True)],
            float,
        )

    metrics = {}
    alternatives = {}
    for k in ["noangle", "nophase", "shift"]:
        u = c.copy()
        if k == "noangle":
            u[:, 3] = 1.0 - u[:, 3]
        elif k == "nophase":
            u[:, 4:6] *= -1.0
        else:
            for ch in (0, 1, 2, 7):
                u[:, ch, :, 12:] = c[:, ch, :, :-12]
                u[:, ch, :, :12] = 0.0
        alternatives[k] = render.compose(u, guided(u, diff.predict(model, u)))
    xview = np.empty_like(synth)
    for v in (2, 3):
        train = np.array([src != v for src, _ in data.train_keys])
        test = np.array([src == v for src, _ in keys])
        print("Learning only from S" + str(5 - v), "for S" + str(v), flush=True)
        other, _ = diff.fit(ctx[train], truth[train], steps=steps, device=device)
        xview[test] = render.compose(
            c[test], guided(c[test], diff.predict(other, c[test]))
        )
    for title, img in dict(
        geo=geo,
        synth=synth,
        raw=raw,
        prior=render.compose(c, transmission(c)),
        xview=xview,
        fixed=render.compose(c, diff.geometry(c)),
        **alternatives,
    ).items():
        metrics["mae_" + title] = float(mae(img).mean())
    held = [
        dict(
            view=v,
            frame=t,
            t=float(data.clock[v, t]),
            real=render.encode(real[i]),
            geo=render.encode(geo[i]),
            synth=render.encode(synth[i]),
            raw=render.encode(raw[i]),
            mae_raw=float(mae(raw)[i]),
            mae_xview=float(mae(xview)[i]),
            mae_geo=float(mae(geo)[i]),
            mae_synth=float(mae(synth)[i]),
        )
        for i, (v, t) in enumerate(keys)
    ]
    return metrics, held


def render_all(data, model, coefs):
    frames = []
    for u in render.VIEWS:
        tick = time.perf_counter()
        c = np.stack([data.condition(u, t) for t in render.STEPS])
        geo, synth, raw = images(model, c, coefs)
        frames.append(
            [
                dict(geo=render.encode(a), synth=render.encode(b), raw=render.encode(r))
                for a, b, r in zip(geo, synth, raw, strict=True)
            ]
        )
        print(
            "Rendered", u, len(c), round(time.perf_counter() - tick, 1), "s", flush=True
        )
    return frames


def write_page(out, payload):
    source = Path(__file__).with_name("rca_g_pulse_synthesis.html")
    template = source.read_text(encoding="utf8")
    if template.count("__SYNTHESIS__") != 1:
        raise ValueError("Need one data insertion")
    contents = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    (out / "synthesis.html").write_text(
        template.replace("__SYNTHESIS__", contents), encoding="utf8"
    )


def refresh(out):
    content = (out / "synthesis.html").read_text(encoding="utf8")
    payload, _ = json.JSONDecoder().raw_decode(content, content.index('{"angles":'))
    write_page(out, payload)


def train(root, steps=1600, host=None, device="cuda", checkpoint=None):
    client = connect(host) if host else None
    try:
        data = render.Data(root)
        ctx, y, _ = data.measured(data.train_keys)
        coefs = render.baseline_fit(ctx, y)

        def progress(i, n, value):
            if i == 1 or i % 400 == 0:
                print("Training", i, n, round(value, 6), flush=True)

        if checkpoint:
            if not client:
                raise ValueError("Need weights host")
            model, log, saved = read_checkpoint(client, checkpoint, device)
            np.testing.assert_allclose(saved, coefs)
            if (
                log["train_keys"] != list(map(list, data.train_keys))
                or steps != log["steps"]
            ):
                raise ValueError("Wrong training split")
        else:
            model, log = diff.fit(ctx, y, steps=steps, device=device, progress=progress)
        log.update(
            period=float(data.period),
            gain=render.GAIN,
            ddim_steps=12,
            train_keys=data.train_keys,
            test_keys=render.TEST_KEYS,
            coefs=coefs.tolist(),
        )
        if device == "cuda" and not checkpoint:
            log["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
        if client and not checkpoint:
            log["archive"] = save_weights(client, model, log, coefs)
    finally:
        if client:
            client.close()
    metrics, held = evaluate(data, model, coefs, ctx, y, device, steps)
    metrics.update(
        train=len(ctx), test=len(held), steps=steps, params=log["parameters"]
    )
    print("Held", metrics, flush=True)
    numeric = [
        {k: v for k, v in row.items() if k not in ("real", "geo", "synth", "raw")}
        for row in held
    ]
    (data.out / "learning.json").write_text(
        json.dumps(
            dict(metrics=metrics, training=log, held=numeric),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ),
        encoding="utf8",
    )
    frames = render_all(data, model, coefs)
    angles = [
        dict(u=u, name=name)
        for u, name in zip(
            render.VIEWS,
            ["S2 方向", "中间 25%", "中间 50%", "中间 75%", "S3 方向"],
            strict=True,
        )
    ]
    write_page(
        data.out,
        dict(
            angles=angles,
            times=render.STEPS.tolist(),
            frames=frames,
            held=held,
            metrics=metrics,
            period=data.period,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=render.p.ROOT)
    parser.add_argument(
        "--weights-host",
        help="Optional existing research SSH host from your local configuration",
    )
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(
            args.root.resolve(),
            args.steps,
            args.weights_host,
            args.device,
            args.checkpoint,
        )
