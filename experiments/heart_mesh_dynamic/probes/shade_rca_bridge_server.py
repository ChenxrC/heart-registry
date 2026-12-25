"""Compute CT projection consistency for a fixed list of background-only views."""
import logging
from pathlib import Path
import re
import warnings

import numpy as np

if __package__:
    from .shade_rca_cine_server import _key, _load, _locate
    from .shade_rca_ct_link import link_ct
    from .shade_rca_ct_grid import ct_bone_cloud, CTGridError
    from .shade_rca_ct_server import _ct_camera
    from ctdr_pipeline.heart_mesh_motion.xa_ct_project import ct_view, _ct_render
    from ctdr_pipeline.heart_mesh_motion.xa_bone_landmarks import bone_landmarks


def _bridge_view(s, req, path, cloud):
    if path is None:
        return dict(series=int(s),status="missing_xa")
    failure = "invalid_camera"
    try:
        camera = _ct_camera(path)
        if camera["series"] != int(s):
            raise ValueError
        if not np.isclose(np.linalg.norm(camera["source"]),810.,atol=.01,rtol=0.):
            return dict(series=int(s),status="unsupported_sod")
        f = np.asarray(camera["f"])
        if (not np.isfinite(camera["sid"]) or camera["sid"] <= 810.
                or f.shape != (2,) or not np.isfinite(f).all() or min(f) <= 0):
            raise ValueError
        failure = "invalid_cine"
        cine, _, _ = _load(path, req)
        failure = "projection_failed"
        cache = []
        stats, _ = ct_view(*cloud, camera, cine, joint_data=cache)
        d = cache[0]
        images = [_ct_render(d["samples"],d["focal"],d["basis"] @ s) for s in d["seeds"]]
        marks = bone_landmarks(cine,*images)
        # Explicit allowlist. Never return an exception string or camera.
        metrics = {k:float(stats[k]) for k in ("held_before","held_after",
                   "split_lateral_mm","split_axial_mm")}
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError
        return dict(series=int(s), status="completed", landmarks=marks, **metrics,
                    passed=bool(stats["passed"]), boundary=bool(stats["boundary"]))
    except Exception:
        return dict(series=int(s),status=failure)


def _bridge_group(folder,g):
    try:
        paths = _locate(folder,g)
    except ValueError:
        # One missing run must not prevent validation of other confirmed runs.
        paths = {}
        for s,req in g["runs"].items():
            try:
                paths.update(_locate(folder,dict(g,runs={s:req})))
            except ValueError:
                continue
    if not paths:
        return dict(status="missing_xa")
    active = dict(g,runs={s:g["runs"][s] for s in paths})
    status,files = link_ct(folder,active,paths)
    if not status["eligible"]:
        return dict(status="pairing_rejected")
    try:
        cloud = ct_bone_cloud(files)
    except CTGridError:
        return dict(status="ct_grid_rejected")
    views = [_bridge_view(s,r,paths.get(s),cloud) for s,r in g["runs"].items()]
    return dict(status="completed", views=views)


def bridge_groups(root,plan):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    folders = {key:[] for key in plan}
    for folder in Path(root).iterdir():
        prefix = re.match(r"^[0-9]+", folder.name)
        if not prefix or folder.is_symlink() or not folder.is_dir():
            continue
        key = _key("registry-research-v1:"+prefix[0])
        if key in folders:
            folders[key].append(folder)
    results = {}
    for key,g in plan.items():
        label = g["label"]
        if len(folders[key]) != 1:
            results[label] = dict(status="missing_or_ambiguous_group")
            continue
        try:
            results[label] = _bridge_group(folders[key][0],g)
        except Exception:
            results[label] = dict(status="group_read_failed")
    return results
