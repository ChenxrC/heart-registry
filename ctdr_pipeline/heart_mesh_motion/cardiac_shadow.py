"""Heart surface versus projected cardiac and vascular silhouette, without moving cameras."""

import numpy as np
import trimesh
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from . import fixed_vessel as fv
from .geometry import project_lps
from .radial_motion import fan


def extract(labels, img, ids, limit=20000):
    import pyvista as pv

    # Crop before smoothing. No alteration of input masks.
    fg = np.isin(labels, ids)
    indices = np.nonzero(fg)
    lo = np.maximum(0, np.array([x.min() for x in indices]) - 6)
    hi = np.array([x.max() for x in indices]) + 7
    fg = fg[tuple(slice(a, b) for a, b in zip(lo, hi))]
    pad = 4
    a = ndi.gaussian_filter(np.pad(fg.astype("f4"), pad), 1.15 / np.array(img.GetSpacing())[::-1])
    b, n = ndi.label(a > 0.45)
    if n < 1:
        raise ValueError("Empty organ")
    main = 1 + np.argmax(np.bincount(b.ravel())[1:])
    mask = ndi.binary_fill_holes(b == main)
    field = ndi.gaussian_filter(mask.astype("f4"), 0.8 / np.array(img.GetSpacing())[::-1])
    vertices, faces, _, _ = marching_cubes(field, 0.5, allow_degenerate=False)
    xyz = (vertices + lo - pad)[:, ::-1] * img.GetSpacing() @ np.array(img.GetDirection()).reshape(
        3, 3
    ).T + img.GetOrigin()
    surface = pv.PolyData(xyz, np.c_[np.full(len(faces), 3), faces].ravel())
    if len(faces) > limit:
        surface = surface.decimate_pro(
            1 - limit / len(faces), preserve_topology=True, boundary_vertex_deletion=False
        )
    mesh = trimesh.Trimesh(surface.points, surface.faces.reshape(-1, 4)[:, 1:], process=False)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("Invalid surface")
    if mesh.volume < 0:
        mesh.invert()
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def sectors(arc, meshes, cam, center):
    t = np.arange(48) * np.pi / 24
    dirs = np.column_stack((np.cos(t), np.sin(t)))
    obs = np.stack(
        [fan(x, np.c_[np.arange(len(x) - 1), np.arange(1, len(x))], center, dirs)[0] for x in arc]
    )
    radii = []
    for v, f in meshes:
        xy = fv.pixels(project_lps(v, cam)[0], True)
        r = fan(xy, np.c_[f.ravel(), np.roll(f, 1, axis=1).ravel()], center, dirs)[0]
        radii.append(r)
    # Union of shadows, not a replacement heart surface or a multi-organ attachment target.
    pred = np.fmax.reduce(radii)
    if not np.isfinite(pred).all():
        raise ValueError("Angular coverage")
    q = np.floor((t + np.pi / 4) / (np.pi / 2)).astype(int) % 4
    e = abs(obs - pred)
    return dict(
        absolute_px=float(np.nanmean(e)),
        sectors_px={
            k: float(np.nanmean(e[:, q == j]))
            for j, k in enumerate(["right", "lower", "left", "upper"])
        },
        signed_mean_by_direction_px=[
            float(np.nanmean(x)) if np.isfinite(x).any() else None for x in (obs - pred).T
        ],
        radii=pred.tolist(),
        observed_count=int(np.isfinite(obs).sum()),
    )
