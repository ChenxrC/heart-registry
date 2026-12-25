"""Bone-dominant, differentiable 2D/3D registration. No vessel loss."""

from dataclasses import replace

import cv2
import numpy as np
from scipy.optimize import minimize

from .geometry import project_lps
from .ray_drr import pose, rotation_jacobian


def blur(f, sigma):
    return cv2.GaussianBlur(f, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


class MaskedNCC:
    """Local contrast band with normalized convolution. Excluded samples carry zero gradient."""

    def __init__(self, target, mask, low, high):
        self.w = np.asarray(mask, dtype="f4")
        self.lo = low
        self.hi = high
        self.a = 1 / np.maximum(blur(self.w, low), 1e-5)
        self.b = 1 / np.maximum(blur(self.w, high), 1e-5)
        ref = self.band(target)
        self.ref = ref / max(1e-6, np.sqrt(np.sum(ref * ref)))

    def band(self, x):
        y = self.w * x
        return self.w * (blur(y, self.lo) * self.a - blur(y, self.hi) * self.b)

    def value_grad(self, x):
        z = self.band(x)
        norm = max(1e-6, np.sqrt(np.sum(z * z)))
        z /= norm
        score = np.sum(z * self.ref)
        y = self.w * (self.ref - z * score) / norm
        return float(score), self.w * (blur(y * self.a, self.lo) - blur(y * self.b, self.hi))


def masks(n, records, offset):
    y, x = np.indices((512, 512))
    if n == 1:
        include = (x >= 265) & (x < 502) & (y > 12) & (y < 501)
        withheld = ((y >= 76) & (y < 129)) | ((y >= 342) & (y < 404))
    else:
        include = (
            ((x > 114) & (x < 501) & (y > 10) & (y < 500))
            if n == 2
            else ((x > 139) & (x < 320) & (y > 42) & (y < 454))
        )
        withheld = np.zeros((512, 512), np.uint8)
        for r in records:
            if r["role"] != "holdout":
                continue
            for seg in r["arcs_xy_px"]:
                cv2.polylines(
                    withheld,
                    [np.rint(np.asarray(seg) - offset).astype("int32")],
                    False,
                    1,
                    24 if n == 2 else 12,
                )
        withheld = withheld > 0
    hold = include & withheld
    buffer = cv2.dilate(hold.astype("uint8"), np.ones((9, 9), "uint8")) > 0
    return include & ~buffer, hold


def make_metric(image, mask, size, sigmas):
    weight = cv2.resize(mask.astype("f4"), (size, size), interpolation=cv2.INTER_AREA)
    target = cv2.resize(-image * mask, (size, size), interpolation=cv2.INTER_AREA) / np.maximum(
        weight, 1e-6
    )
    return MaskedNCC(target, weight > 0.99, *sigmas)


def test_scores(image, masks, drr):
    return [make_metric(image, m, 512, (1.2, 9.0)).value_grad(drr)[0] for m in masks]


def search_offsets(renderer, cam, center, image, train, sod):
    """Multi-scale lateral search, weighted correlation over training support only."""
    n = 160
    # Extend the detector at the same spacing, keeping the pixel-centre convention.
    pad = 96
    big = n + 2 * pad
    from .geometry import resize_camera

    small = resize_camera(cam, (n, n))
    expanded = replace(small, image_hw=(big, big), principal_xy_px=small.principal_xy_px + pad)
    drr = renderer.render(expanded, center, big, 1.8, sod)[0]
    t = make_metric(image, train, n, (0.85, 5.0))
    x = t.ref
    w = t.w
    y = blur(drr, 0.85) - blur(drr, 5.0)

    def dot(v, a):
        return cv2.matchTemplate(v, a, cv2.TM_CCORR)

    norm = np.sqrt(np.maximum(dot(y * y, w) - dot(y, w) ** 2 / w.sum(), 1e-4))
    score = dot(y, x - x.sum() / w.sum() * w) / norm
    v, u = np.indices(score.shape)
    depth = (center - cam.source_lps_mm) @ cam.n_lps
    sid = (cam.detector_center_lps_mm - cam.source_lps_mm) @ cam.n_lps
    mx = (u - pad) * small.spacing_row_col_mm[1] * depth / sid
    my = (v - pad) * small.spacing_row_col_mm[0] * depth / sid
    ranked = score - 0.025 * ((mx / 25.0) ** 2 + (my / 35.0) ** 2)
    ranked[(abs(mx) > 38) | (abs(my) > 49)] = -np.inf
    result = []
    for i in range(12):
        j, k = np.unravel_index(np.argmax(ranked), ranked.shape)
        if not np.isfinite(ranked[j, k]):
            break
        result.append([float(mx[j, k]), float(my[j, k]), 0.0])
        ranked[(mx - mx[j, k]) ** 2 + (my - my[j, k]) ** 2 < 6**2] = -np.inf
    return result


def fit_view(
    renderer,
    cam,
    center,
    image,
    train,
    starts,
    sod,
    *,
    lock_bone=False,
    global_search=False,
    rot_limit=7.0,
    image_first=False,
):
    # Local translation parameters are expressed along u,v,n (mm), rotations in degrees.
    basis = np.stack([cam.u_lps, cam.v_lps, cam.n_lps])
    scale = np.array([3.0, 3.0, 8.0, 1.5, 1.5, 1.5])
    prior = (
        np.array([12.0, 14.0, 18.0, 3.0, 3.0, 3.0])
        if not lock_bone
        else np.array([2.3, 2.3, 16.0, 3.5, 3.5, 3.5])
    )
    if image_first:
        prior = np.array([18.0, 22.0, 22.0, 4.0, 4.0, 4.0])
    bounds = np.array([42.0, 55.0, 45.0, rot_limit, rot_limit, rot_limit]) / scale

    def get_pose(z):
        t = z * scale
        p = np.r_[t[:3] @ basis, t[3:]]
        return pose(cam, center, p), p

    def optimise(start, N, step, sigmas, iterations):
        metric = make_metric(image, train, N, sigmas)

        def func(z):
            c, p = get_pose(z)
            raw = renderer.render(c, center + p[:3], N, step, sod)
            val, g = metric.value_grad(raw[0])
            d = np.einsum("ihw,hw->i", raw[1:], g, dtype="f8")
            grad = np.r_[basis @ d[:3], np.deg2rad(d[3:] @ rotation_jacobian(p[3:]))]
            reg = 0.0035
            t = z * scale / prior
            return -val + reg * np.sum(t * t), (-grad + 2 * reg * t / prior) * scale

        result = minimize(
            func,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(-bounds, bounds)),
            options=dict(maxiter=iterations, ftol=2e-7, gtol=1e-5, maxls=12),
        )
        return result

    if global_search:
        starts = starts + search_offsets(renderer, cam, center, image, train, sod)
    coarse = []
    for delta in starts:
        z = np.r_[delta, np.zeros(3)] / scale
        f = optimise(z, 128, 2.0, (0.7, 4.0), 27)
        coarse.append(f)
    fine = []
    for f in sorted(coarse, key=lambda t: t.fun)[:12]:
        q = optimise(f.x, 224, 1.4, (0.75, 5.0), 32)
        last = optimise(q.x, 320, 1.0, (0.85, 5.5), 50)
        c, p = get_pose(last.x)
        fine.append(
            (
                c,
                dict(
                    loss=float(last.fun),
                    parameters=p.tolist(),
                    local_parameters=(last.x * scale).tolist(),
                    converged=bool(last.success),
                    status=str(last.message),
                    bound_hit=bool(np.any(abs(last.x) > bounds * 0.99)),
                ),
            )
        )
    fine.sort(key=lambda item: item[1]["loss"])
    return fine, [
        dict(start=list(delta), objective=float(f.fun), offset=(f.x * scale).tolist())
        for delta, f in zip(starts, coarse)
    ]


def centered(cam, offset):
    return replace(cam, principal_xy_px=cam.principal_xy_px + np.asarray(offset))


def hull_consistency(meshes, records, cam, other, records2):
    """Cross-view check using projected CT support, not matched contour vertices."""
    from scipy.spatial import cKDTree

    from .conditional_bone_pose import sample_record

    rows = []
    for r in records:
        otherrow = next(o for o in records2 if o["structure_id"] == r["structure_id"])
        xyz = meshes[r["structure_id"]][0]
        a = project_lps(xyz, cam)[0]
        b = project_lps(xyz, other)[0]
        src = sample_record(r)
        dst = sample_record(otherrow)
        # Compare the envelopes of the two annotated regions only. The apparent
        # silhouette at the other angle generally corresponds to different 3D points.
        lo, hi = src.min(0), src.max(0)
        keep = np.all((a >= lo) & (a <= hi), axis=1)
        value = None
        if keep.any():
            value = float(cKDTree(b[keep]).query(dst)[0].mean())
        rows.append(
            dict(
                region=r["region_id"],
                role=r["role"],
                supported_fraction=float(keep.mean()),
                target_to_support_px=value,
            )
        )
    return rows
