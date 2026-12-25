"""Known-truth checks in synthetic image space only."""

import numpy as np
from scipy.ndimage import gaussian_filter

from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.ray_drr import (
    RayDRR,
    affine,
    pose,
    reference,
    rotation_jacobian,
)


def gradient_check():
    cam = CameraData(
        [0, 0, -100], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 100], [40, 40], [1, 1], (81, 81), {}
    )
    v = gaussian_filter(np.random.default_rng(345).normal(size=(80, 80, 80)), 1.5)
    v[:8] = 0
    v[-8:] = 0
    m = np.diag([1.0, 1.0, -1.0])
    b = np.array([40, 40, 40])
    pivot = np.zeros(3)
    q = np.array([0.2, 0.33, 0.77, 2.4, -5.0, 3.0])

    def f(x):
        return reference(v, m, b, pose(cam, pivot, x), x[:3], 80, 95, 62.4, 0.8)

    with RayDRR(v, m, b) as ray:
        a = ray.render(pose(cam, pivot, q), q[:3], n=80, step=0.8, center=100.0, half=38.0)
    rel = []
    for j in range(6):
        off = np.eye(6)[j] * 0.001
        approx = (f(q + off) - f(q - off)) / 0.002
        deriv = (
            a[j + 1]
            if j < 3
            else np.einsum("i,ihw->hw", np.deg2rad(rotation_jacobian(q[3:])[:, j - 3]), a[4:])
        )
        rel.append(float(np.linalg.norm(deriv - approx) / np.linalg.norm(approx)))
    err = float(np.max(abs(a[0] - f(q))))
    if err > 1e-4 or max(rel) > 0.05:
        raise ValueError("CUDA renderer check failed")
    return dict(max_abs=err, relative_l2=rel)


def phantom(d, s, paths):
    import SimpleITK as sitk

    check = gradient_check()
    rng = np.random.default_rng(33435)
    ct = d.ct()
    a = sitk.GetArrayFromImage(ct).astype("f4")
    v = np.clip((a - 145) / 620, 0, 1.4)
    del a
    cameras = [CameraData(**s["views"][str(i)]["camera"]) for i in (1, 2, 7)]
    x = paths[:, ::10].reshape(-1, 3)
    recover = []
    with RayDRR(v, *affine(ct)) as ray:
        for cam, n in zip(cameras, (1, 2, 7)):
            sod = d.meta[n]["source_to_patient_mm"]
            rendered = ray.render(cam, d.pivot, 512, 0.9, sod)[0]
            image = -rendered + rng.normal(size=rendered.shape).astype("f4") * rendered.std() * 0.03
            delta = np.array([3.0, -2.0, 4.0, 0.8, -0.7, 0.6])
            trial = pose(cam, d.pivot, delta)
            mask = np.zeros_like(image, dtype=bool)
            mask[30:-30, 30:-30] = True
            fits, _ = bf.fit_view(
                ray, trial, d.pivot, image, mask, [[0.0, 0.0, 0.0]], sod, image_first=True
            )
            fitted, info = fits[0]

            def score(other):
                return float(
                    np.linalg.norm(project_lps(x, other)[0] - project_lps(x, cam)[0], axis=1).mean()
                )

            recover.append(
                dict(
                    view=n,
                    before_px=score(trial),
                    after_px=score(fitted),
                    converged=info["converged"],
                    bound_hit=info["bound_hit"],
                )
            )
    xy = np.stack([project_lps(x, c)[0] for c in cameras[:2]])
    clean = pv.midpoint(*cameras[:2], *xy)[0]
    np.testing.assert_allclose(clean, x, atol=1e-6, rtol=0)

    def summary(y):
        e = np.linalg.norm(y - x, axis=-1)
        return dict(mean_model_mm=float(e.mean()), p95_model_mm=float(np.percentile(e, 95)))

    draws = np.stack(
        [pv.midpoint(*cameras[:2], *(xy + rng.normal(size=xy.shape)))[0] for _ in range(100)]
    )
    shifted = pose(cameras[1], d.pivot, np.array([0, 0, 0, 0, 1, 0]))
    tilted = pv.midpoint(cameras[0], shifted, *xy)[0]
    print("simulation", check, recover, summary(draws), summary(tilted), flush=True)
    return dict(
        gradient=check,
        synthetic_recovery=recover,
        initial_mm_deg=delta.tolist(),
        noise_sigma_relative=0.03,
        independent_pixel_sigma1=summary(draws),
        perturb_s2_y_degree1=summary(tilted),
        samples=len(x),
        draws=100,
        scope="Same renderer used for synthetic generation and recovery. No patient truth or error bars.",
    )
