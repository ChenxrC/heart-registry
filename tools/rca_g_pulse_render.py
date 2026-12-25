"""Pose-conditioned projective inputs from the solved G geometry. No image is a 3D label."""

from pathlib import Path
import json
import base64
import numpy as np
import cv2
from scipy.linalg import rq
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import CubicSpline

if __package__:
    from . import rca_g_pulse as p
else:
    import rca_g_pulse as p

VIEWS = (0.0, 0.25, 0.5, 0.75, 1.0)
STEPS = np.linspace(6, 22, 65)
TEST_KEYS = (
    (2, 7),
    (3, 10),
    (3, 11),
    (2, 9),
    (3, 13),
    (3, 14),
    (3, 15),
    (2, 10),
    (3, 16),
)
GAIN = 130.0
SIZE = 240


class Cameras:
    """Rotate the imaging axes on SO(3) and interpolate camera translations in camera coordinates."""

    def __init__(self, matrices):
        self.K = []
        self.T = []
        rotations = []
        for P in matrices:
            k, r = rq(P[:, :3])
            signs = np.sign(np.diag(k)) * [1.0, 1.0, -1.0]
            r = signs[:, None] * r
            k = k * signs
            if np.linalg.det(r) < 0.999:
                raise ValueError("Expected positive image depth and negative camera Z")
            self.K.append(k / -k[2, 2])
            self.T.append(np.linalg.solve(k, P[:, 3]))
            rotations.append(r)
        self.rot = Slerp([0.0, 1.0], Rotation.from_matrix(rotations))
        for t, P in enumerate(matrices):
            np.testing.assert_allclose(
                self.camera(t)[0] / self.camera(t)[0][2, 3], P / P[2, 3], atol=2.0e-7
            )

    def camera(self, a):
        if not 0 <= a <= 1:
            raise ValueError("Interpolation only")
        K = self.K[0] * (1 - a) + self.K[1] * a
        T = self.T[0] * (1 - a) + self.T[1] * a
        R = self.rot(a).as_matrix()
        P = K @ np.column_stack([R, T])
        return P, K


def channels(curves, P, K, *, canvas_size=SIZE, pixel_matrix=False):
    """Circular tube chord proxy and source depth, on the central XA crop.
    This approximation does not model CT tissue, scatter, or contrast flow.
    """
    # For a virtual detector P and K may already be in output pixels.
    pixel = 1.0 if pixel_matrix else 240 / 388
    depth = np.zeros((canvas_size, canvas_size), np.float32)
    thickness = np.zeros((2, canvas_size, canvas_size), np.float32)
    nearest = np.full_like(depth, np.inf)
    support = np.zeros_like(depth)
    for k, curve in curves.items():
        # Densify before computing the distance field. Work in small rectangles.
        distances = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))
        ]
        steps = np.linspace(0, distances[-1], max(3, int(distances[-1] * 4.5)))
        xyz = np.column_stack([np.interp(steps, distances, col) for col in curve.T])
        uv = p.graph.project(P, xyz)
        if not pixel_matrix:
            uv = p.fit.preview(uv)
        z = xyz @ P[2, :3] + P[2, 3]
        if z.min() <= 0:
            raise ValueError("Outside detector")
        radius = p.graph.radius(k) * K[0, 0] * pixel / z
        a = thickness[int(k != "M")]
        # Accumulate the minimum normalized squared distance to a projected tube.
        span = 10 if k == "M" else 7
        offsets = np.arange(-span, span + 1)
        for sl in np.array_split(np.arange(len(z)), max(1, len(z) // 160)):
            x, y = uv[sl].T.astype(np.float32)
            row = np.rint(y).astype(int)[:, None, None] + offsets[None, :, None]
            col = np.rint(x).astype(int)[:, None, None] + offsets[None, None, :]
            d = (row - y[:, None, None]) ** 2 + (col - x[:, None, None]) ** 2
            q = d / (radius[sl, None, None] ** 2)
            good = (
                (row >= 0)
                & (row < canvas_size)
                & (col >= 0)
                & (col < canvas_size)
                & (q < 5.8)
            )
            i, j, h = np.nonzero(good)
            r = row[i, j, 0]
            c = col[i, 0, h]
            norm = q[i, j, h]
            np.maximum.at(a, (r, c), np.sqrt(np.maximum(1.0 - norm, 0.0)))
            np.maximum.at(
                support, (r, c), np.clip((2.32 - np.sqrt(norm)) / 0.84, 0.0, 1.0)
            )
            np.minimum.at(nearest, (r, c), norm)
            take = norm <= nearest[r, c] + 1.0e-7
            depth[r[take], c[take]] = np.clip(
                0.5 + (z[sl[i[take]]] - P[2, 3]) / 130.0, 0.0, 1.0
            )
    m, b = [cv2.GaussianBlur(a, (5, 5), 0.72) for a in thickness]
    depth = cv2.GaussianBlur(depth, (5, 5), 0.8)
    return m, b, depth, cv2.GaussianBlur(support, (5, 5), 0.75)


class Data:
    def __init__(self, root=p.ROOT):
        self.out = Path(root) / "rca_g_pulse_01"
        study = p.Study(root)
        body = p.view._read(self.out / "cine.html")[1]
        geo = p.forest.load_geometry(root / "rca_route_01")
        self.cams = Cameras(study.P)
        self.clock = dict(zip(study.keys, study.clock, strict=True))
        self.curves = {}
        for branch in body["branches"]:
            pts = np.frombuffer(base64.b64decode(branch["xyz"]), "<f4").reshape(
                36, -1, 3
            )
            self.curves[branch["id"]] = CubicSpline(
                np.arange(1, 37),
                geo.physical_delta(pts - geo.centers.mean(0)),
                bc_type="natural",
                extrapolate=False,
            )
        self.period = json.loads((self.out / "period.json").read_bytes())["views"]["3"][
            "gray"
        ]["position"]["peak_steps"]
        with np.load(root / "rca_g_cine_01/input/xa.npz", allow_pickle=False) as f:
            self.xa = {v: f["s" + str(v)] for v in [2, 3]}
        self.bg = np.array([self.xa[v][0] for v in [2, 3]], np.float32)
        self.train_keys = [
            (v, t)
            for v, ts in [(2, range(4, 16)), (3, range(6, 23))]
            for t in ts
            if (v, t) not in TEST_KEYS
        ]

    def condition(self, u, t, curves=None):
        """Pose fraction u, S3 step t, optional G-centred CTA curves in mm."""
        if not 1 <= t <= 36:
            raise ValueError("No extrapolation beyond G")
        if curves is None:
            curves = {k: fn(t) for k, fn in self.curves.items()}
        elif "M" not in curves or set(curves).difference(self.curves):
            raise ValueError("Expected M and optional known G arms")
        for q in curves.values():
            if (
                np.ndim(q) != 2
                or np.shape(q)[1] != 3
                or len(q) < 2
                or not np.isfinite(q).all()
            ):
                raise ValueError("Expected finite XYZ samples")
        m, b, z, support = channels(curves, *self.cams.camera(u))
        phase = 2.0 * np.pi * (t - 6.0) / self.period
        bg = ((1.0 - u) * self.bg[0] + u * self.bg[1]) / 255.0
        return np.stack(
            [
                m,
                b,
                z,
                np.full_like(m, u),
                np.full_like(m, np.sin(phase)),
                np.full_like(m, np.cos(phase)),
                bg,
                support,
            ]
        ).astype(np.float32)

    def measured(self, keys):
        c = np.stack([self.condition(v - 2, self.clock[v, t]) for v, t in keys])
        real = np.stack([self.xa[v][t - 1] for v, t in keys]).astype(np.float32)
        target = np.clip((c[:, 6] * 255.0 - real) / GAIN, 0, 1) * c[:, 7]
        return c, target, real


def baseline_fit(c, y):
    """Matched two-coefficient attenuation renderer, trained on the same split."""
    use = c[:, 0] + c[:, 1] > 0.16
    a = np.stack([(c[:, i] * c[:, 7])[use] for i in (0, 1)], axis=1)
    return np.clip(np.linalg.lstsq(a, y[use], rcond=None)[0], 0.0, 1.0)


def baseline(c, coefs):
    return np.clip(coefs[0] * c[:, 0] + coefs[1] * c[:, 1], 0.0, 1.0) * c[:, 7]


def compose(c, dark):
    return np.clip(255.0 * c[:, 6] - GAIN * dark, 0.0, 255.0)


def encode(image):
    ok, blob = cv2.imencode(
        ".webp",
        np.rint(image).clip(0, 255).astype("uint8"),
        [cv2.IMWRITE_WEBP_QUALITY, 84],
    )
    if not ok:
        raise RuntimeError("Image encoding failure")
    return "data:image/webp;base64," + base64.b64encode(blob).decode("ascii")
