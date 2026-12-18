"""Two-view RCA landmark fitting with explicit provenance and fixed inter-camera geometry."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import attachment as at
from . import paired_vessel as pv
from .fused_motion import detector_jacobian
from .geometry import project_lps


@dataclass
class Mark:
    key: str
    frame: int
    index: int
    xy: np.ndarray
    direction: np.ndarray
    upstream: bool
    confirmation: str
    point: np.ndarray
    error: np.ndarray

    @property
    def weight(self):
        # Continuous downweighting of points incompatible with the existing two-view rays.
        return min(1.0, 4.4 / max(1e-6, float(np.linalg.norm(self.error) / np.sqrt(2))))


def project(x, cameras, offset):
    return np.array([project_lps(x - offset, c)[0] for c in cameras])


def read_marks(doc, digest, frames, cameras, offsets, confirmations, upstream):
    """External decisions are bound to a single file by the caller. Nulls alone never confirm."""
    if (
        doc.get("schema") != "rca_bifurcation_review_v1"
        or doc.get("source_sha256") != digest
        or doc.get("frame_base") != 0
        or doc.get("image_size") != [512, 512]
        or doc.get("view_order") != ["S1", "S2"]
        or doc.get("coordinate_system") != "native xy, zero-based pixel centres, x right y down"
        or any(
            doc.get(k) is not False for k in ("clinical_use", "geometry_accepted", "phase_confirmed")
        )
    ):
        raise ValueError("Incompatible input or provenance")
    marks = []
    seen = set()
    for row in doc["records"]:
        name = row["branch"]
        f, g = row["frames"]
        key = (name, f, g)
        if key in seen or type(f) != int or type(g) != int or g != f - 4 or not 18 <= f <= 24:
            raise ValueError("Duplicated or unexpected frame pair")
        seen.add(key)
        if row["decision"] == "same" and row["paired_root_confirmed"] is True:
            confirmation = "review_file"
        elif row["decision"] is None and row["paired_root_confirmed"] is False and key in confirmations:
            confirmation = "explicit_user_reply"
        else:
            continue
        branch = frames[str(f)]["branches"][name]
        index = branch["root"]
        values = np.asarray([[q["root"], q["direction"]] for q in row["views"]])
        if (
            values.shape != (2, 2, 2)
            or values.dtype.kind not in "iu"
            or values.min() < 0
            or values.max() >= 512
        ):
            raise ValueError("Invalid native pixel coordinate")
        xy = values[:, 0].astype(float)
        delta = values[:, 1] - xy
        if np.min(np.linalg.norm(delta, axis=1)) < 3 or index < 12:
            raise ValueError("Degenerate direction or anchor")

        def residual(x):
            return (project(x[None], cameras, offsets[f - 18])[:, 0] - xy).ravel()

        res = least_squares(residual, np.array(branch["path"][0]))
        if not res.success or np.linalg.matrix_rank(res.jac) < 3:
            raise ValueError("Triangulation failed")
        err = np.linalg.norm(res.fun.reshape(2, 2), axis=1)
        marks.append(Mark(name, f, index, xy, delta, key in upstream, confirmation, res.x, err))
    return marks


def shared_update(a, cameras, edges, surfaces, marks):
    """Fit one common LPS correction about the original mean trunk."""
    raw = a["rigid_rca"]
    pivot = raw.mean((0, 1))
    offsets, v, f, r = a["shared_offset"], a["joint_vertices"], a["faces"], a["radii"]

    def residual(t):
        T = at.matrix(t, pivot)
        terms = [t[:3] * 3.0, t[3:] * 2.0]
        for m in marks:
            sd = surfaces[m.frame - 18].query(at.move(m.point[None], T))[0]
            terms.append(21.0 * m.weight * (sd - r[m.index] - 0.60))
        for i, s in enumerate(surfaces):
            y = s.query(at.move(raw[i, ::15], T))[0] - r[::15] - 0.5
            terms.append(0.45 * y)
        for key in ["A", "B"]:
            for j, fr in enumerate(a[key + "_s1_frame"]):
                y = surfaces[fr - 18].query(at.move(a["rigid_" + key][j, ::8], T))[0] - 1.15
                terms.append(0.28 * y)
        first = at.transform_camera(cameras[0], T)
        for i in range(len(v)):
            terms.append(0.265 * at.edge_residual(v[i] - offsets[i] @ T[:3, :3].T, f, first, edges[i]))
        return np.concatenate(terms)

    fit = least_squares(
        residual,
        [-3, 1, 0, 0, 0, 0],
        bounds=([-6.0] * 3 + [-8.0] * 3, [6.0] * 3 + [8.0] * 3),
        ftol=1e-5,
        max_nfev=40,
    )
    if not fit.success:
        raise ValueError("Shared pose failed to converge")
    return at.matrix(fit.x, pivot), fit.x


def angular_errors(signal, direction):
    n = np.linalg.norm(signal, axis=1) * np.linalg.norm(direction, axis=1)
    if np.any(n < 1e-9):
        raise ValueError("Degenerate projection")
    return np.rad2deg(np.arccos(np.clip(np.sum(signal * direction, axis=1) / n, -1, 1)))


def measure(m, trunk, branch, cams, offset):
    nearby = trunk[[m.index, m.index - 12]] if m.upstream else branch[[0, 15]]
    pixels = project(nearby, cams, offset)
    root = pixels[:, 0]
    return dict(
        xy=root.tolist(),
        error_px=np.linalg.norm(root - m.xy, axis=1).tolist(),
        direction_deg=angular_errors(pixels[:, 1] - root, m.direction).tolist(),
    )


def flex(original, radii, surface, cams, offset, root, traces, main, R, directions=None):
    """Refit the branch with fixed root, symmetric trace distances and length penalties."""
    n = len(original)
    arc = pv.arclength(original)
    M = at.basis(n, 9)[:, 1:]
    # Fit the relative curve directly with a clamped root.
    init = at.branch_pose(
        original,
        radii,
        surface,
        cams,
        offset,
        root,
        traces,
        main,
        R,
        directions=directions,
        margin=1.35,
    )
    k = np.linalg.lstsq(M, init - root, rcond=None)[0]
    db = np.diff(M, axis=0)
    d2 = np.diff(M, n=2, axis=0)
    smooth = np.kron(d2, np.eye(3))
    margin = (radii[:, None] + R[None, :] + 1.1) * np.minimum(arc[:, None] / 6.0, 1.0)
    views = []
    for c, xy in zip(cams, traces):
        views.append((c, project_lps(original - offset, c)[0], cKDTree(xy)))

    def design(b, g):
        return (b[:, :, None] * g[:, None, :]).reshape(len(g), -1)

    def process(q):
        x = root + M @ q.reshape(-1, 3)
        sd, normal = surface.query(x)
        gap = sd - radii - 0.65
        G = design(M, normal)
        E = [8.0 * gap, 52.0 * np.minimum(gap + 0.17, 0)]
        J = [8.0 * G, 52.0 * G * (gap[:, None] < -0.17)]
        sep = cdist(x, main) - margin
        ids = sep.argmin(1)
        y = x - main[ids]
        y /= np.maximum(np.linalg.norm(y, axis=1)[:, None], 1e-9)
        deficit = sep.min(1)
        E.append(72.0 * np.minimum(deficit, 0))
        J.append(72.0 * design(M, y) * (deficit[:, None] < 0))
        for view, (cam, baseline, tree) in enumerate(views):
            uv = project_lps(x - offset, cam)[0]
            jac = detector_jacobian(x - offset, cam)
            idx = tree.query(uv)[1]
            back = cKDTree(uv).query(tree.data)[1]
            for dim in range(2):
                jac2 = design(M, jac[:, dim])
                E.extend(
                    [
                        (uv - tree.data[idx])[:, dim],
                        0.45 * (uv - baseline)[:, dim],
                        0.75 * (uv[back] - tree.data)[:, dim],
                    ]
                )
                J.extend([jac2, 0.45 * jac2, 0.75 * jac2[back]])
            if directions is not None:
                unit = directions[view] / np.linalg.norm(directions[view])
                delta = uv[15] - uv[0]
                mag = np.linalg.norm(delta)
                E.append(6.0 * (delta - unit * max(11.0, mag)))
                deriv = np.eye(2) - np.outer(unit, delta / mag) if mag > 11 else np.eye(2)
                J.append(6.0 * deriv @ np.kron(M[15:16], jac[15]))
        seg = np.diff(x, axis=0)
        length = np.linalg.norm(seg, axis=1)
        E.append(310.0 * (length - np.diff(arc)))
        J.append(310.0 * design(db, seg / np.maximum(length, 1e-9)[:, None]))
        E.append(np.array([105.0 * (length.sum() - arc[-1])]))
        J.append(105.0 * design(db, seg / np.maximum(length, 1e-9)[:, None]).sum(axis=0, keepdims=True))
        E.append(230.0 * smooth @ q)
        J.append(230.0 * smooth)
        return np.concatenate(E), np.vstack(J)

    result = least_squares(
        lambda q: process(q)[0], k.ravel(), jac=lambda q: process(q)[1], max_nfev=55, ftol=2e-6
    )
    if not np.isfinite(result.cost):
        raise ValueError("Branch fit is nonfinite")
    return root + M @ result.x.reshape(-1, 3)
