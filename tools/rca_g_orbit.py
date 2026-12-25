"""Orbit the solved G tree at fixed scale, and probe the existing pulse appearance model."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_pulse_render as r, rca_g_orbit_overlap as overlap
else:
    import rca_g_pulse_render as r
    import rca_g_orbit_overlap as overlap


ANGLES = list(range(0, 81, 10))
SIZE = 400
BG = 0.58
TEMPLATE = Path(__file__).with_name("rca_g_orbit_scene.html")


def rot(a, b):
    """Shortest rotation from unit a to unit b."""
    axis = np.cross(a, b)
    n = np.linalg.norm(axis)
    if n < 1e-10:
        if a @ b < 0:
            raise ValueError("Antipodal directions")
        return np.eye(3)
    return Rotation.from_rotvec(axis * (np.arctan2(n, a @ b) / n)).as_matrix()


class Orbit:
    """The origin is the fixed CTA reference trunk centre, looking along camera -Z."""

    def __init__(self, cams):
        R = cams.rot([0, 1]).as_matrix()
        sources = np.array([-a.T @ t for a, t in zip(R, cams.T, strict=True)])
        distances = np.linalg.norm(sources, axis=1)
        if np.min(distances) < 1:
            raise ValueError("Invalid source distance")
        u, v = sources / distances[:, None]
        normal = np.cross(u, v)
        n = np.linalg.norm(normal)
        if n < 1e-8:
            raise ValueError("Cannot infer an orbit from collinear sources")
        self.span = float(np.rad2deg(np.arctan2(n, u @ v)))
        self.axis = normal / n
        self.distance = float(distances[0])
        # Aim at the trunk once. Transport the detector basis with the source.
        self.start = R[0] @ rot(R[0, 2], u).T
        self.K = cams.K[0].copy()
        self.K[:2, :2] *= 240 / 388
        self.K[:2, 2] = 0

    def camera(self, degrees):
        q = Rotation.from_rotvec(self.axis * np.deg2rad(degrees)).as_matrix()
        R = self.start @ q.T
        P = self.K @ np.column_stack((R, [0.0, 0.0, -self.distance]))
        return P, self.K.copy()

    def code(self, degrees):
        # Keep the scalar in the domain of the fitted denoiser. Geometry is not clamped.
        return float(np.clip(degrees / self.span, 0, 1))

    def frame(self, curves, angles, size=SIZE):
        """One fixed window for all directions and instants. Never follow individual frames."""
        self.K[:2, 2] = 0
        points = np.concatenate([x.reshape(-1, 3) for x in curves.values()])
        bounds = []
        for a in angles:
            P, _ = self.camera(a)
            if np.min(points @ P[2, :3] + P[2, 3]) <= 0:
                raise ValueError("Behind detector source")
            xy = r.p.graph.project(P, points)
            bounds.append([xy.min(axis=0), xy.max(axis=0)])
        low, high = np.min(bounds, axis=(0, 1)), np.max(bounds, axis=(0, 1))
        margin = (size - 1 - high + low) / 2
        if margin.min() < 13:
            raise ValueError("Increase virtual detector area")
        self.K[:2, 2] = low - margin
        return margin.tolist()


def condition(orbit, degrees, t, curves, period):
    m, b, z, support = r.channels(
        curves, *orbit.camera(degrees), canvas_size=SIZE, pixel_matrix=True
    )
    phase = 2.0 * np.pi * (t - 6.0) / period
    return np.stack(
        [
            m,
            b,
            z,
            *(
                np.full_like(m, f)
                for f in (orbit.code(degrees), np.sin(phase), np.cos(phase), BG)
            ),
            support,
        ]
    )


def segments(ref, moving, matrix):
    """Three material intervals on the trunk, shared across views and time."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))]
    edges = np.searchsorted(arc, arc[-1] * np.array([0, 1 / 3, 2 / 3, 1]))
    uv = r.p.graph.project(matrix, moving.reshape(-1, 3)).reshape(len(moving), -1, 2)
    # The detector coordinates denote pixel centres. Canvas coordinates start at corners.
    xy = np.round((uv + 0.5) / SIZE, 5)
    return [
        [line[i : j + 1].tolist() for i, j in zip(edges[:-1], edges[1:], strict=True)]
        for line in xy
    ]


def write_page(out, payload):
    transfer = out / "transfer.json"
    if transfer.is_file():
        report = json.loads(transfer.read_bytes())
        if report["matches"]:
            payload["cross"] = {k: v["mae"] for k, v in report["directions"].items()}
            payload["cross"]["both"] = report["combined"]
    text = TEMPLATE.read_text(encoding="utf8")
    if text.count("__ORBIT__") != 1:
        raise ValueError("Expected one data slot")
    packed = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    tmp = out / "index.html.tmp"
    tmp.write_text(text.replace("__ORBIT__", packed), encoding="utf8")
    tmp.replace(out / "index.html")


def read_page(out):
    src = (out / "index.html").read_text(encoding="utf8")
    marker = "const data="
    payload, _ = json.JSONDecoder().raw_decode(src, src.index(marker) + len(marker))
    return payload


def refresh(out):
    write_page(out, read_page(out))


def build(root, host, device):
    if __package__:
        from . import rca_g_pulse_train as learn
    else:
        import rca_g_pulse_train as learn

    out = root / "rca_g_orbit_01"
    out.mkdir(exist_ok=True)
    data = r.Data(root)
    info = json.loads((data.out / "learning.json").read_bytes())
    config = info["training"]
    if host:
        with learn.connect(host) as client:
            model, log, coefs = learn.read_checkpoint(client, config["archive"], device)
        source = log["archive"]
    else:
        c, y, _ = data.measured(data.train_keys)
        model, log = learn.diff.fit(
            c, y, steps=config["steps"], seed=config["seed"], device=device
        )
        source = "local-refit"
        coefs = r.baseline_fit(c, y)
    if log["images"] != len(data.train_keys) or log["steps"] != config["steps"]:
        raise ValueError("Mismatched training set or schedule")
    print("Model", source, log["images"], coefs, flush=True)
    curves = {k: f(r.STEPS) for k, f in data.curves.items()}
    ref, roots = r.p.forest.reference(root)
    orbit = Orbit(data.cams)
    margin = orbit.frame(curves, ANGLES)
    print("Span, margin", orbit.span, margin, flush=True)
    payload = dict(
        angles=ANGLES,
        times=r.STEPS.tolist(),
        span=orbit.span,
        method=source,
        metrics=info["metrics"],
        frames=[],
        overlaps=[],
        paths=[],
    )
    stats = dict(
        source=source,
        span=orbit.span,
        grid=SIZE,
        gray=BG,
        margin=margin,
        times=r.STEPS.tolist(),
        by_angle={},
        measured_only=info["metrics"],
    )
    for a in ANGLES:
        values = overlap.measure(ref, roots, curves, orbit.camera(a)[0])
        payload["overlaps"].append(values["self_fraction"])
        payload["paths"].append(segments(ref["M"], curves["M"], orbit.camera(a)[0]))
        stats["by_angle"][a] = dict(
            code=orbit.code(a),
            within=a <= orbit.span,
            **{
                k: dict(mean=float(np.mean(v)), min=min(v), max=max(v))
                for k, v in values.items()
            },
        )
        frames = []
        for first in range(0, len(r.STEPS), 4):
            batch = np.stack(
                [
                    condition(
                        orbit, a, t, {k: q[i] for k, q in curves.items()}, data.period
                    )
                    for i, t in enumerate(r.STEPS[first : first + 4], start=first)
                ]
            )
            if np.any(batch[:, 7, [0, -1]]) or np.any(batch[:, 7, :, [0, -1]]):
                raise ValueError("Clipped support")
            geo, synth, raw = learn.images(model, batch, coefs)
            physical = r.compose(batch, learn.transmission(batch))
            if not all(np.isfinite(im).all() for im in (geo, synth, raw, physical)):
                raise FloatingPointError("Nonfinite prediction")
            frames.extend(
                dict(
                    geo=r.encode(g),
                    raw=r.encode(d),
                    synth=r.encode(s),
                    prior=r.encode(p),
                )
                for g, s, d, p in zip(geo, synth, raw, physical, strict=True)
            )
        payload["frames"].append(frames)
        print(
            "Angle",
            a,
            "frames",
            len(frames),
            "overlap",
            np.mean(values["self_fraction"]),
            flush=True,
        )
    (out / "stats.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False), encoding="utf8"
    )
    if (out / "index.html").is_file():
        old = read_page(out)
        if "anatomy" in old and all(
            old.get(k) == payload[k] for k in ("angles", "times", "span", "paths")
        ):
            payload["anatomy"] = old["anatomy"]
            if "heart" in old:
                payload["heart"] = old["heart"]
    write_page(out, payload)
    print(out / "index.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=r.p.ROOT)
    parser.add_argument(
        "--weights-host", help="Reuse private pulse archive. Otherwise refit in RAM."
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--refresh", action="store_true", help="Repack HTML with the existing images"
    )
    args = parser.parse_args()
    if args.refresh:
        refresh(args.root / "rca_g_orbit_01")
        return
    with threadpool_limits(limits=1):
        build(args.root, args.weights_host, args.device)


if __name__ == "__main__":
    main()
