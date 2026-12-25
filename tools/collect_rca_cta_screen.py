"""Screen the already linked A/B CT stacks for CTA suitability, in memory.
No image, DICOM free text, study identifiers or click coordinates leave the server.
"""
import argparse
import inspect
from pathlib import Path

if __package__:
    from .collect_rca_cine_signals import execute_known_host, request
else:
    from collect_rca_cine_signals import execute_known_host, request


def _series_flags(headers):
    """Report positive evidence only. A missing tag is not evidence of absence."""
    import re
    import numpy as np

    def positive(key):
        for h in headers:
            try:
                if float(h.get(key, 0)) > 0:
                    return True
            except (ValueError, TypeError):
                pass
        return False

    def declared(keys):
        return any(str(h.get(key) or "").strip().upper() not in (
            "", "NONE", "NO", "N", "0", "0.0", "NA", "N/A", "UNKNOWN", "UNSPECIFIED")
                   for h in headers for key in keys)

    def constant(key, n):
        values = np.asarray([h[key].value if hasattr(h[key], "value") else h[key]
                             for h in headers], float).reshape(len(headers), n)
        if not np.isfinite(values).all() or not np.allclose(values, values[0], atol=.0001):
            raise ValueError("Inconsistent geometry")
        return values[0]

    if len(headers) < 2 or any(int(h.get("NumberOfFrames", 1)) != 1 for h in headers):
        raise ValueError("Expected a single-frame CT stack")
    orientation = constant("ImageOrientationPatient", 6).reshape(2, 3)
    axis = np.cross(*orientation)
    if not np.allclose(orientation @ orientation.T, np.eye(2), atol=.0001):
        raise ValueError("Invalid slice orientation")
    thickness = float(constant("SliceThickness", 1)[0])
    spacing = constant("PixelSpacing", 2)
    pos = np.asarray([h.get("ImagePositionPatient") for h in headers], float)
    step = np.diff(np.sort(pos @ axis))
    if not np.isfinite(step).all() or min(step) <= 0 or min(spacing) <= 0 or thickness <= 0:
        raise ValueError("Unexpected CT spacing")
    text = " ".join({str(h.get(k) or "").upper() for h in headers for k in
                     ("ProtocolName", "StudyDescription", "SeriesDescription", "ImageType")})
    return dict(slices=len(headers), thickness_mm=round(thickness, 3),
                step_mm=round(float(np.median(step)), 3), max_step_mm=round(float(max(step)), 3),
                pixel_mm=spacing.round(3).tolist(),
                contrast_tags=declared(("ContrastBolusAgent", "ContrastBolusIngredient"))
                          or positive("ContrastBolusVolume"),
                coronary_text=bool(re.search("CCTA|CORONAR|冠脉|冠状动脉", text)),
                angio_text=bool(re.search("CTA|ANGIO|增强|造影", text)),
                chest_text=bool(re.search("CHEST|THORAX|LUNG|胸部|肺部", text)),
                plain_text=bool(re.search("NON[ -]?CONTRAST|WITHOUT CONTRAST|平扫", text)),
                sync_tags=declared(("CardiacSynchronizationTechnique", "CardiacSignalSource",
                                    "TriggerTime", "NominalPercentageOfCardiacPhase"))
                          or positive("HeartRate") or positive("NominalInterval"),
                gated_text=bool(re.search("ECG|EKG|GATED|门控", text)))


def _density_check(slices, pivot, dc, dr):
    """Summarize dense cubes near a lung-based pivot, not a segmented blood pool.

    The existing grid reader encodes body voxels above 145 HU as (HU-145)/620.
    Evaluate whole boxes. Results are not ROI locations, anatomical labels or
    contrast measurements of a named artery. High density can also be bone.
    """
    import numpy as np
    from scipy.ndimage import uniform_filter

    dz = slices[1][0] - slices[0][0]
    axes = np.stack([dz, dr, dc])
    pitch = np.linalg.norm(axes, axis=1)
    mid = np.linalg.solve(axes.T, np.subtract(pivot, slices[0][0]))
    half = np.ceil(98 / pitch).astype(int)
    start = np.maximum(0, np.rint(mid).astype(int) - half)
    end = np.minimum([len(slices), 512, 512], np.rint(mid).astype(int) + half + 1)
    if np.any(end <= start):
        raise ValueError("Pivot outside stack")
    dense = np.zeros(end - start, dtype=np.uint8)
    for i, (_, row, col, w) in enumerate(slices[start[0]:end[0]]):
        r, c = row - start[1], col - start[2]
        valid = ((r >= 0) & (r < dense.shape[1]) & (c >= 0) & (c < dense.shape[2])
                 & (w <= (650.-145.)/620.))
        dense[i, r[valid], c[valid]] = 1 + (w[valid] >= (200.-145.)/620.).astype(np.uint8)
    # A neighbourhood the size of a large blood pool is a feasibility check.
    # Exclude all windows truncated by the scan or by the in-memory crop.
    window = 2 * np.rint(5 / pitch).astype(int) + 1
    r2 = 0.
    for i, (lo, hi) in enumerate(zip(start, end)):
        axis = np.arange(lo, hi)
        q = ((axis - mid[i]) * pitch[i])**2
        q[(axis - lo < window[i]//2) | (hi - axis <= window[i]//2)] = np.inf
        shape = [1, 1, 1]
        shape[i] = -1
        r2 = r2 + q.reshape(shape)
    summary = []
    for level, low in ((1, 145), (2, 200)):
        scores = uniform_filter(dense >= level, size=window, output=np.float32, mode="constant")
        for radius in (55, 85):
            near = r2 <= radius**2
            if not near.any():
                raise ValueError("No complete test boxes")
            peak = float(scores[near].max())
            summary.append(dict(low_hu=low, radius_mm=radius, peak_fraction=round(peak, 5),
                                reaches_90pct=peak >= .90))
    return dict(box_voxels=window.tolist(), box_mm=(pitch*window).round(2).tolist(), metrics=summary)


def _companion_headers(folder, ref, tags):
    """Look for other reconstructed stacks in the matched study, headers only."""
    import os
    from pathlib import Path
    import pydicom

    identity = ["StudyInstanceUID", "SeriesInstanceUID", "PatientName",
                "PatientBirthDate", "Modality", "SeriesNumber", "SOPInstanceUID"]
    anchor = pydicom.dcmread(ref, stop_before_pixels=True, specific_tags=identity)
    target = _link_fields(anchor)
    if target is None:
        raise ValueError("Unlinked reference")
    batches = {}
    for base, _, names in os.walk(folder, followlinks=False):
        for name in names:
            path = Path(base)/name
            if path.is_symlink() or path.suffix.lower() not in (".dcm", ".dicom", ".ima", ""):
                continue
            if name.upper() == "DICOMDIR":
                continue
            h = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags + identity)
            if (h.get("Modality") != "CT" or h.get("StudyInstanceUID") != anchor.StudyInstanceUID
                    or h.get("SeriesInstanceUID") == anchor.SeriesInstanceUID):
                continue
            if _link_fields(h) != target:
                raise ValueError("Ambiguous companion")
            batches.setdefault(h.SeriesInstanceUID, []).append(h)
    result = []
    for headers in sorted(batches.values(), key=lambda h: -len(h)):
        if len({h.SOPInstanceUID for h in headers}) != len(headers):
            raise ValueError("Duplicate instances")
        frames = sum(int(h.get("NumberOfFrames", 1)) for h in headers)
        if len(headers) >= 10 and len(headers) == frames:
            result.append(_series_flags(headers))
        else:
            result.append(dict(frames=frames, short_or_multiframe=True))
    return result


def _screen(root, plan, density, companions):
    import importlib.util
    import logging
    import re
    import warnings
    import pydicom
    from pathlib import Path

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    tags = ("ImagePositionPatient ImageOrientationPatient SliceThickness PixelSpacing NumberOfFrames "
            "ProtocolName StudyDescription SeriesDescription ImageType ContrastBolusAgent "
            "ContrastBolusIngredient ContrastBolusVolume CardiacSynchronizationTechnique "
            "CardiacSignalSource TriggerTime NominalPercentageOfCardiacPhase HeartRate NominalInterval").split()
    tags = [k for k in tags if pydicom.datadict.tag_for_keyword(k) is not None]
    result = {}
    for folder in Path(root).iterdir():
        prefix = re.match(r"^[0-9]+", folder.name)
        if not prefix or folder.is_symlink() or not folder.is_dir():
            continue
        group = plan.get(_key("registry-research-v1:"+prefix[0]))
        if not group:
            continue
        label = group["label"]
        if label in result:
            raise ValueError("Ambiguous match")
        status, files = link_ct(folder, group, _locate(folder, group))
        if not status["eligible"]:
            result[label] = dict(eligible=False)
            continue
        heads = [pydicom.dcmread(f, stop_before_pixels=True, specific_tags=tags) for f in files]
        result[label] = dict(eligible=True, **_series_flags(heads))
        if density:
            result[label]["density"] = _density_check(*_ct_read_stack(files))
        if companions:
            result[label]["companions"] = _companion_headers(folder, files[0], tags)
    return dict(groups=result, sam3_available=importlib.util.find_spec("sam3") is not None,
                gpu_device=Path("/dev/nvidia0").exists())


def screen_code(plan, root, density=False, companions=False):
    probes = Path(__file__).resolve().parents[1]/"experiments/heart_mesh_dynamic/probes"
    base = (probes/"shade_rca_cine_server.py").read_text(encoding="utf8")
    base = base[:base.index("def _load(")]
    link = (probes/"shade_rca_ct_link.py").read_text(encoding="utf8")
    # No camera, points, annotations or cine content needed.
    spec = {key: dict(label=g["label"], study=g["study"],
                      runs={s: {"key": v["key"]} for s, v in g["runs"].items()},
                      ct_slices={"A": 331, "B": 317}[g["label"]]) for key, g in plan.items()}
    code = "\n".join((base, link, inspect.getsource(_series_flags), inspect.getsource(_screen)))
    if density:
        grid = (probes/"shade_rca_ct_grid.py").read_text(encoding="utf8")
        code += "\n" + grid[:grid.index("def _ct_cloud(")] + "\n" + inspect.getsource(_density_check)
    if companions:
        code += "\n" + inspect.getsource(_companion_headers)
    code += f"\nroot={root!r}\nplan={spec!r}\ndensity={density!r}\ncompanions={companions!r}\n"
    code += """
try:
    print(json.dumps(_screen(root,plan,density,companions),allow_nan=False))
except Exception as exc:
    print(json.dumps(dict(error=type(exc).__name__,location=[])))
"""
    compile(code, "<screen>", "exec")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--density", action="store_true", help="Also check CT signal in memory")
    parser.add_argument("--companions", action="store_true", help="Check other same-study CT headers")
    args = parser.parse_args()
    plan, _ = request(args.root)
    code = screen_code(plan, args.remote_root, args.density, args.companions)
    result = execute_known_host(args.host, args.user, code)
    if set(result["groups"]) != {"A", "B"}:
        raise ValueError("Missing groups")
    print(result)
