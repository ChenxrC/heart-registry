"""In-memory, six-image, low-resolution bone-weighted DRR review export."""
import base64
from io import BytesIO
import logging
from pathlib import Path
import re
import warnings

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

if __package__:
    from .shade_rca_cine_server import _key, _locate, _load
    from .shade_rca_ct_link import link_ct
    from .shade_rca_ct_grid import ct_bone_cloud
    from .shade_rca_ct_server import _ct_camera
    from ctdr_pipeline.heart_mesh_motion.xa_ct_project import _ct_render, ct_view


def _bone_thumbnail(view):
    # The first fit is the only candidate used for assessment. Keep its pose
    # server-side and rerender at native pitch rather than scaling the 128 grid.
    q = view["basis"] @ view["seeds"][0]
    dense = _ct_render(view["samples"], 4.*view["focal"], q, size=512)
    if not np.isfinite(dense).all() or np.any(dense < 0):
        raise ValueError("Invalid projection")
    smooth = gaussian_filter(dense, 3.3)
    crop = np.s_[62:450,62:450]
    lo,hi = np.percentile(smooth[crop], [.5,99.5])
    if not hi > lo + 1.e-7:
        raise ValueError("Insufficient projected signal")
    broad = np.clip((smooth-lo)/(hi-lo),0.,1.)
    detail = smooth-gaussian_filter(smooth,23.)
    contrast = np.sqrt(gaussian_filter(detail*detail,28.) + (.04*(hi-lo))**2)
    # High attenuation appears dark, as in the XA previews. Use one contrast
    # transform with no text or projected geometry in the raster.
    grey = np.clip(184. - 102.*broad - 64.*np.tanh(.85*detail/contrast), 8., 247.)
    # Native detector center of thumbnail sample i = 61.5 + (i+.5)*388/240.
    image = Image.fromarray(np.rint(grey[crop]).astype(np.uint8))
    raster = image.resize((240,240), getattr(Image,"Resampling",Image).LANCZOS)
    buffer = BytesIO()
    raster.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _preview_group(folder, group):
    paths = _locate(folder,group)
    status, files = link_ct(folder,group,paths)
    if not status["eligible"]:
        raise ValueError("No research pairing")
    cloud = ct_bone_cloud(files)
    result = {}
    for s,spec in group["runs"].items():
        camera = _ct_camera(paths[s])
        if int(s) != camera["series"]:
            raise ValueError("Unexpected series")
        cine,_,_ = _load(paths[s],spec)
        cache = []
        stats,_ = ct_view(*cloud, camera, cine, joint_data=cache)
        del cine
        expected = group["reference"][s]
        if (stats["passed"] is not expected["passed"] or
                not np.isclose(stats["held_after"],expected["held_after"],atol=1.e-6,rtol=0)):
            raise ValueError("Original assessment did not reproduce")
        result[s] = _bone_thumbnail(cache[0])
        del cache
    return result


def bone_previews(root, plan):
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    allowed = {"A":{"1","2","3"},"B":{"3","4","5"}}
    if (len(plan)!=2 or {g["label"] for g in plan.values()}!=set(allowed)
            or any(set(g["runs"])!=allowed[g["label"]] for g in plan.values())):
        raise ValueError("Unexpected target list")
    folders = {}
    for folder in Path(root).iterdir():
        prefix = re.match(r"^[0-9]+",folder.name)
        if not prefix or folder.is_symlink() or not folder.is_dir():
            continue
        key = _key("registry-research-v1:"+prefix[0])
        if key in plan:
            if key in folders:
                raise ValueError("Ambiguous target directory")
            folders[key] = folder
    if folders.keys()!=plan.keys():
        raise ValueError("Missing target directory")
    groups = {g["label"]:_preview_group(folders[k],g) for k,g in plan.items()}
    return dict(schema="xa-bone-preview-v1", groups=groups)
