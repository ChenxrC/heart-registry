"""Conditional RCA camera trial and local, image-plane heart surface motion."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from . import paired_vessel as pv
from .geometry import project_lps


def pivot_camera(cam, pivot, params):
    """Rigid rotation vector (degrees) about a model pivot followed by translation."""
    rot = Rotation.from_rotvec(np.deg2rad(params[:3])).apply

    def move(pt):
        return pivot + rot(pt - pivot) + params[3:]

    return replace(
        cam,
        source_lps_mm=move(cam.source_lps_mm),
        detector_center_lps_mm=move(cam.detector_center_lps_mm),
        u_lps=rot(cam.u_lps),
        v_lps=rot(cam.v_lps),
        n_lps=rot(cam.n_lps),
        geometry_accepted=False,
    )


def fit_pose(cams, pivot, marks):
    """Freeze the original eligibility mask even when testing other camera poses."""
    rows = [(i, tag, m["xy"]) for i, group in enumerate(marks) for tag, m in group.items() if m["used"]]
    frame = np.array([r[0] for r in rows])
    if len(np.unique(frame)) < 3 or len(rows) < 7:
        raise ValueError("Insufficient paired contacts")
    xy = np.array([row[2] for row in rows])
    r1 = pv.rays(cams[0], xy[:, 0])
    scale = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

    def residual(params):
        c = pivot_camera(cams[1], pivot, params)
        normal = np.cross(r1, pv.rays(c, xy[:, 1]))
        return normal @ (c.source_lps_mm - cams[0].source_lps_mm) / np.linalg.norm(normal, axis=1)

    def solve(include):
        result = least_squares(
            lambda x: np.r_[residual(x)[include], x / scale],
            np.zeros(6),
            bounds=(-2 * scale, 2 * scale),
            loss="soft_l1",
        )
        if not result.success:
            raise ValueError("Pose fit failed")
        return result.x

    params = solve(frame >= 0)
    held = np.zeros(len(rows))
    for i in np.unique(frame):
        held[frame == i] = residual(solve(frame != i))[frame == i]
    old, new, held = [np.abs(x) for x in (residual(np.zeros(6)), residual(params), held)]
    return [cams[0], pivot_camera(cams[1], pivot, params)], dict(
        rotation_deg_xyz=params[:3].tolist(),
        translation_mm=params[3:].tolist(),
        pivot_mm=pivot.tolist(),
        nominal_mm=float(old.mean()),
        fitted_mm=float(new.mean()),
        held_frame_mm=float(held.mean()),
        contacts=[
            dict(frame_index=int(i), tag=tag, nominal=float(a), fitted=float(b), held=float(c))
            for (i, tag, _), a, b, c in zip(rows, old, new, held)
        ],
    )


def background_offset(image, ref, centers):
    """Vote using bandpass normalized correlation away from the marked arc."""
    import cv2

    def hp(im):
        im = im.astype("float32")
        return gaussian_filter(im, 1) - gaussian_filter(im, 5)

    votes = []
    for x, y in centers:
        x0, y0 = max(0, x - 68), max(0, y - 68)
        patch = ref[y - 28 : y + 28, x - 28 : x + 28]
        region = image[y0 : y + 68, x0 : x + 68]
        match = cv2.matchTemplate(hp(region), hp(patch), cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(match)
        votes.append([x0 + u + 28 - x, y0 + v + 28 - y, score])
    good = np.array([v[:2] for v in votes if v[2] >= 0.5])
    if len(good) < 3:
        raise ValueError("Unreliable background")
    delta = np.rint(np.median(good, axis=0)).astype(int)
    if np.sum(np.linalg.norm(good - delta, axis=1) <= 2) < 3:
        raise ValueError("Inconsistent background")
    return delta, votes


def track_arc(image, reference_xy, offset):
    """Track negative jumps near a hand-initialized arc. Missing rows stay missing."""
    sm = gaussian_filter(image.astype(float), (4, 2))
    grad = -np.gradient(sm, axis=1)
    points, shifts, rows = [], [], []
    for x, y in np.asarray(reference_xy, int) + offset:
        peaks = find_peaks(grad[y], height=1.15)[0]
        keep = [
            u
            for u in peaks
            if abs(u - x) <= 16
            and 5 <= u < sm.shape[1] - 6
            and sm[y, u + 6] >= 97
            and 7 <= sm[y, u - 5] - sm[y, u + 6] <= 43
        ]
        if keep:
            u = max(keep, key=lambda v: grad[y, v] - 0.08 * abs(v - x))
            points.append([int(u), int(y)])
            shifts.append(u - x)
            rows.append(y - offset[1])
    if len(points) < 5 or np.ptp(rows) < 40:
        raise ValueError("Insufficient arc coverage")
    # Robust small-slope model. Do not extrapolate the slope through occlusions.
    mid = np.mean(rows)

    def fit(q):
        return np.r_[q[0] + q[1] * (rows - mid) - shifts, 15 * q[1]]

    result = least_squares(
        fit, [np.median(shifts), 0.0], loss="soft_l1", bounds=([-16, -0.24], [16, 0.24])
    )

    def field(y):
        return result.x[0] + result.x[1] * (np.clip(y, min(rows), max(rows)) - mid)

    return points, field


def left_contour(uv, faces, rows):
    """Outer left intersection of projected triangular edges at given ordinates."""
    a, b = uv[faces.ravel()], uv[np.roll(faces, 1, axis=1).ravel()]
    lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    result = []
    for y in rows:
        mask = (lo <= y) & (y < hi)
        if not np.any(mask):
            raise ValueError("Mesh not visible at requested row")
        p, q = a[mask], b[mask]
        result.append(np.min(p[:, 0] + (y - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1])))
    return np.array(result)


def mesh_quality(v, moved, faces):
    def n(x):
        a, b, c = x[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    old, new = n(v), n(moved)
    ratios = np.linalg.norm(new, axis=1) / np.linalg.norm(old, axis=1)
    if (
        not np.isfinite(ratios).all()
        or np.any(np.sum(old * new, axis=1) <= 0)
        or ratios.min() < 0.5
        or ratios.max() > 2
    ):
        raise ValueError("Surface flip or excessive local stretch")
    return [float(ratios.min()), float(ratios.max())]


def drive_surface(v, faces, camera, reference_xy, images, ref, centers):
    """One-view horizontal displacement only. Do not close the static CT mismatch."""
    uv, z = project_lps(v, camera)
    y = np.arange(80, 251, 2)
    edge = left_contour(uv, faces, y)
    distance = uv[:, 0] - np.interp(uv[:, 1], y, edge)
    weight = np.exp(-0.5 * ((distance / 85.0) ** 2 + ((uv[:, 1] - 155) / 68.0) ** 2))
    unit = (z * weight / pv.focal(camera)[0])[:, None] * camera.u_lps
    out, report = {}, []
    for index, image in images.items():
        shift, votes = background_offset(image, images[ref], centers)
        points, field = track_arc(image, reference_xy, shift)
        disp = field(uv[:, 1])[:, None] * unit
        moved = v + disp
        ratio = mesh_quality(v, moved, faces)
        new = left_contour(project_lps(moved, camera)[0], faces, y)
        xobs, yobs = (np.array(points) - shift).T
        err = xobs - np.interp(yobs, reference_xy[:, 1], reference_xy[:, 0])
        pred = np.interp(yobs, y, new - edge)
        row = dict(
            frame=index,
            background_px=shift.tolist(),
            votes=votes,
            observed_xy=points,
            observed_rows=len(points),
            median_relative_dx_px=float(np.median(err)),
            mean_abs_relative_before_px=float(np.abs(err).mean()),
            mean_abs_relative_after_px=float(np.abs(err - pred).mean()),
            mean_abs_static_gap_px=float(np.abs(xobs - np.interp(yobs, y, edge)).mean()),
            max_vertex_motion_model_mm=float(np.linalg.norm(disp, axis=1).max()),
            face_area_ratio=ratio,
        )
        report.append(row)
        out[index] = dict(
            shift=shift.tolist(),
            points=points,
            delta=disp,
            contour=new.tolist(),
            dx=row["median_relative_dx_px"],
        )
    return out, report, dict(y=y.tolist(), base=edge.tolist(), weight=weight)
