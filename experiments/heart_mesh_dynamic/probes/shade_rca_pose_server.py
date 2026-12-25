"""XA calibration experiment. Only aggregate quality checks leave the server."""
import logging
import os
from pathlib import Path
import re
import warnings

import numpy as np
import pydicom

if __package__:
    from .shade_rca_cine_server import _key, _locate, _load
    from ctdr_pipeline.heart_mesh_motion.xa_static_pairs import match_static_pair
    from ctdr_pipeline.heart_mesh_motion.xa_patch_pairs import match_patch_pair
    from ctdr_pipeline.heart_mesh_motion.xa_epipolar_probe import support_probe
    from ctdr_pipeline.heart_mesh_motion.xa_repeat_pose import repeat_pose
    from ctdr_pipeline.heart_mesh_motion.xa_pose import POSE_EDGES, fit_pose, pose_check


def _reference_check(folder, paths, order):
    """Audit explicit DICOM references only. No identity inference or CT pixels."""
    fields = ["Modality", "StudyInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID",
              "ReferencedSeriesSequence", "StudiesContainingOtherReferencedInstancesSequence",
              "TableXPositionToIsocenter", "TableYPositionToIsocenter", "TableZPositionToIsocenter",
              "TableTopLateralPosition", "TableTopLongitudinalPosition", "TableTopVerticalPosition"]

    def header(p):
        return pydicom.dcmread(p, specific_tags=fields, stop_before_pixels=True)

    xa = [header(paths[s]) for s in order]
    ct_series, ct_studies, ct_refs, ct_frames = set(), set(), set(), set()

    def refs(h):
        found = set()
        for item in [h, *h.get("StudiesContainingOtherReferencedInstancesSequence", [])]:
            found.update(str(v.SeriesInstanceUID) for v in item.get("ReferencedSeriesSequence", [])
                         if v.get("SeriesInstanceUID"))
        return found

    def field(h, tag):
        return {str(h.get(tag))} if h.get(tag) else set()

    for base, _, names in os.walk(folder, followlinks=False):
        for name in names:
            p = Path(base)/name
            if p.is_symlink() or p.suffix.lower() not in (".dcm", ".dicom", ".ima", ""):
                continue
            try:
                ds = header(p)
            except (OSError, pydicom.errors.InvalidDicomError, ValueError):
                continue
            if ds.get("Modality") == "CT":
                ct_series.update(field(ds, "SeriesInstanceUID"))
                ct_studies.update(field(ds, "StudyInstanceUID"))
                ct_refs.update(refs(ds))
                ct_frames.update(field(ds, "FrameOfReferenceUID"))
    return dict(ct_present=bool(ct_series),
                shared_study=any(field(h, "StudyInstanceUID") & ct_studies for h in xa),
                shared_frame=any(field(h, "FrameOfReferenceUID") & ct_frames for h in xa),
                series_reference=any((refs(h) & ct_series) or
                                     (field(h, "SeriesInstanceUID") & ct_refs) for h in xa),
                table_triplets=sum(any(all(h.get(tag) is not None for tag in triple)
                                       for triple in [fields[-6:-3], fields[-3:]]) for h in xa))


def _pose_group(folder, group):
    order = [str(i) for i in group["order"]]
    paths = _locate(folder, group)
    info = _reference_check(folder, paths, order)
    runs = group["runs"]
    cams = [runs[s]["camera"] for s in order]
    data = {s: _load(paths[s], r)[:2] for s, r in runs.items()}
    stats, edges, patch_stats, patch_edges, probes, weak = [], {}, [], {}, [], {}
    for i, j in POSE_EDGES:
        pair = match_static_pair(data[order[i]][0], data[order[j]][0])
        stats.append(pair["stats"])
        edges[i, j] = pair["points"]
        pair = match_patch_pair(data[order[i]][0], data[order[j]][0], support_probe=True)
        weak[i,j] = pair["tentative"]
        probes.append(support_probe([cams[i], cams[j]], pair["tentative"], seed=11*i+j))
        patch_stats.append(pair["stats"])
        patch_edges[i, j] = pair["points"]
    fit, delta = fit_pose(cams, edges)
    patch_fit, patch_delta = fit_pose(cams, patch_edges)
    # The same appearance filter is also run on a predetermined repeat pair.
    repeat = [group["ref"]] + [s for s in runs if s not in order]
    appearance = match_static_pair(*(data[s][0] for s in repeat[:2]))["stats"]
    repeat_pairs = {(a,b):match_patch_pair(data[a][0], data[b][0])["points"]
                    for i,a in enumerate(repeat) for b in repeat[i+1:]}

    def replication(s, scale, offset):
        # Only applicable where S2 (the third camera) has a validated repeat.
        rows = []
        for i in (0, 1):
            candidates = match_patch_pair(data[order[i]][0], data[s][0], support_probe=True)
            pairs = candidates["tentative"]
            pairs[:,1] = 255.5 + scale*(pairs[:,1]-255.5) + offset
            rows.append(support_probe([cams[i], cams[2]], weak[i,2], evaluation=pairs,
                                      seed=100*int(s) + i))
        return rows

    controls = repeat_pose({s:data[s][0] for s in repeat}, {s:data[s][1] for s in repeat},
                           check_pairs=repeat_pairs,
                           check_map=replication if group["ref"] == order[2] else None)
    clicks = [runs[s]["points"] for s in order]
    before = pose_check(cams, clicks, np.zeros((3, 2)))
    after = pose_check(cams, clicks, delta) if delta is not None else None
    patch_after = pose_check(cams, clicks, patch_delta) if patch_delta is not None else None
    return dict(order=group["order"], reference=info, matches=stats, fit=fit, probes=probes,
                patch_matches=patch_stats, patch_fit=patch_fit, patch_corrected=patch_after,
                repeat=controls, repeat_match=appearance, original=before, corrected=after)


def collect_pose(root, plan):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    output = {}
    for folder in Path(root).iterdir():
        prefix = re.match(r"^[0-9]+", folder.name)
        if not prefix or folder.is_symlink() or not folder.is_dir():
            continue
        g = plan.get(_key("registry-research-v1:"+prefix[0]))
        if not g:
            continue
        if g["label"] in output:
            raise ValueError("Repeated group")
        output[g["label"]] = _pose_group(folder, g)
    if set(output) != {"A", "B"}:
        raise ValueError("Incomplete groups")
    return output
