"""Aggregate, read-only search for CT + XA pairs inside the research collection.
Everything below the header parser runs on the source host. No path, UID,
identity token, raw text or image is returned. The training split is tracked
separately from all other directories; this inventory does not fit a model.
"""
import argparse
from pathlib import Path
import json
import logging
import os
import re
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pydicom

if __package__:
    from experiments.heart_mesh_dynamic.probes.shade_rca_ct_link import _link_fields
    from experiments.heart_mesh_dynamic.probes.shade_rca_geometry import geometry_report
    from experiments.heart_mesh_dynamic.probes.shade_rca_screen import case_key, numeric, view_header


def record_ct(h):
    def valid(k):
        return str(h.get(k) or "").upper().strip() not in {
            "", "NONE", "0", "0.0", "NO", "UNKNOWN", "NA", "N/A", "UNSPECIFIED", "N"}
    text = " ".join(str(h.get(k, "")) for k in
                    ("ProtocolName", "SeriesDescription", "StudyDescription", "ImageType")).upper()
    flags = set()
    for tag, pattern in (
        ("coronary", r"CCTA|CORONAR[YI]|冠状动脉|冠脉"),
        ("angio", r"(?:^|[^A-Z])CTA(?:[^A-Z]|$)|ANGIO|增强|造影"),
        ("cardiac", r"CARDIA[CQ]|HEART|心[脏肌]"),
        ("chest", r"CHEST|LUNG|THORAX|胸部|肺部"),
        ("localizer", r"LOCALIZER|SCOUT|TOPOGRAM|定位像"),
        ("gating", r"ECG|EKG|GATED|门控"),
        ("plain", r"NON[ -]?CONTRAST|WITHOUT CONTRAST|平扫"),
        ("calcium", r"CALCIUM|CAC[S ]|AGATSTON|钙化|积分"),
    ):
        if re.search(pattern, text):
            flags.add(tag)
    if (any(valid(k) for k in ("ContrastBolusIngredient", "ContrastBolusAgent"))
            or (numeric(h.get("ContrastBolusVolume")) or 0) > 0):
        flags.add("contrast")
    if any(valid(k) for k in ("CardiacSynchronizationTechnique", "CardiacSignalSource",
                              "HeartRate", "NominalInterval", "RWaveTimeVector")) or any(
            h.get(k) is not None for k in ("TriggerTime", "NominalPercentageOfCardiacPhase")):
        flags.add("sync")
    try:
        ori = np.asarray(h.ImageOrientationPatient, float).reshape(2, 3)
        normal = np.cross(*ori)
        if not np.allclose(ori @ ori.T, np.eye(2), atol=.0001):
            raise ValueError
        z = float(np.dot(normal, np.asarray(h.ImagePositionPatient, float)))
        if not np.isfinite(z):
            raise ValueError
        flags.add("axial" if abs(normal[2]) >= .85 else "other_axis")
    except (AttributeError, TypeError, ValueError):
        z = None
    return int(h.get("NumberOfFrames") or 1), numeric(h.get("SliceThickness")), z, flags


def ct_summary(records):
    flags = set.union(*(v[3] for v in records))
    frames = sum(v[0] for v in records)
    thickness = {round(v[1], 4) for v in records if v[1] and v[1] > 0}
    t = min(thickness) if thickness else None
    z = sorted(set(round(v[2], 3) for v in records if v[2] is not None))
    step = float(np.median(np.diff(z))) if len(z) > 1 else None
    span = z[-1] - z[0] if len(z) > 1 else 0
    multi = frames > len(records)
    broad = frames >= 40 and "localizer" not in flags
    thin = t is not None and t <= 1
    suggest = flags & {"coronary", "contrast", "cardiac", "angio", "sync", "gating"}
    # A broad search, keeping incomplete or unusual acquisitions visible too.
    return dict(frames=frames, levels=len(z), step=step, span=span, thickness=t, flags=flags,
                broad=broad, thin=thin, multi=multi, suggest=bool(suggest),
                uncertain=(multi or len(thickness) != 1 or len(z) != frames
                           or any(v[1] is None for v in records)))


def scan_folder(item):
    folder, split, rank, detail = item
    errors = Counter()
    xa, ct, owners = defaultdict(list), defaultdict(list), defaultdict(set)
    seen, ct_paths = set(), defaultdict(list)
    def err(_):
        errors["directory_errors"] += 1
    for parent, dirs, files in os.walk(folder, onerror=err, followlinks=False):
        dirs[:] = [n for n in dirs if not (Path(parent)/n).is_symlink()]
        for file in files:
            path = Path(parent)/file
            if path.is_symlink() or file.upper() == "DICOMDIR":
                continue
            if path.suffix.lower() not in (".dcm", ".dicom", ".ima", ""):
                errors["other_extensions"] += 1
                # DICOM files may have arbitrary names. Probe just the magic.
                try:
                    with path.open("rb") as f:
                        f.seek(128)
                        if f.read(4) != b"DICM":
                            continue
                except OSError:
                    errors["directory_errors"] += 1
                    continue
            try:
                h = pydicom.dcmread(path, specific_tags=SEARCH_TAGS, stop_before_pixels=True)
                modality = h.get("Modality")
                if modality not in ("CT", "XA"):
                    errors["other_modality"] += 1
                    continue
                uid, study = h.get("SOPInstanceUID"), h.get("StudyInstanceUID")
                if not uid or not study or not h.get("SeriesInstanceUID"):
                    errors["missing_uid"] += 1
                    continue
                if uid in seen:
                    errors["duplicate"] += 1
                    continue
                seen.add(uid)
                if modality == "CT":
                    code = ("CT", study, h.SeriesInstanceUID)
                    ct[code].append(record_ct(h))
                    if detail:
                        ct_paths[code].append(path)
                else:
                    code = ("XA", study)
                    xa[code].append(view_header(h, {}, 8))
                owners[code].add(_link_fields(h))
            except Exception:
                errors["unreadable"] += 1
    def owner(code):
        ids = owners[code]
        return next(iter(ids)) if len(ids) == 1 else None
    studies = []
    for code, runs in xa.items():
        shots = [v for v in runs if not v["flags"]]
        geo = geometry_report(shots, max_alternatives=0)
        studies.append(dict(person=owner(code), views=len(shots), triple=bool(geo["best"]),
                            stereo=any(p["eligible"] for p in geo["pairs"]),
                            hinted=sum(v["header_hint"] == "RCA" for v in shots)))
    return dict(split=split, rank=rank, counts=errors, xa=studies,
                ct=[dict(ct_summary(rows), person=owner(code), files=ct_paths[code]) for code, rows in ct.items()])


def density_stats(files):
    """Presence of spatially continuous high attenuation. No vessel label.

    Inspect a central field sampled every two pixels at ~1.5 mm intervals.
    The volume counts centres of complete ~10 mm boxes meeting a fill test,
    not a measurement of vessel or blood volume.
    """
    from scipy.ndimage import uniform_filter
    tags = ["ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing",
            "Rows", "Columns", "NumberOfFrames", "RescaleSlope", "RescaleIntercept"]
    layers = []
    for path in files:
        h = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
        ori = np.array(h.ImageOrientationPatient, float).reshape(2, 3)
        spacing = np.array(h.PixelSpacing, float)
        if not layers:
            ref, pixel = ori, spacing
            normal = np.cross(*ori)
        if (not np.allclose(ref, ori, atol=.0001) or not np.allclose(pixel, spacing)
                or min(pixel) <= 0 or int(h.get("NumberOfFrames", 1)) != 1):
            return {"status": "mixed"}
        z = float(np.dot(normal, h.ImagePositionPatient))
        layers.append((z, path))
    layers.sort()
    dz = np.diff([p[0] for p in layers])
    step = float(np.median(dz))
    if step < .1 or np.max(abs(dz-step)) > .08:
        return {"status": "irregular"}
    every = max(1, round(1.5/step))
    slab = []
    for _, path in layers[::every]:
        ds = pydicom.dcmread(path)
        if str(ds.get("RescaleType", "HU")).strip().upper() != "HU" or float(ds.RescaleSlope) <= 0:
            return {"status": "units"}
        y, x = int(ds.Rows)//5, int(ds.Columns)//5
        hu = ds.pixel_array[y:-y:2, x:-x:2].astype(np.float32)
        hu *= float(ds.RescaleSlope)
        hu += float(ds.RescaleIntercept)
        if not np.isfinite(hu).all():
            return {"status": "values"}
        slab.append(((hu >= 200) & (hu <= 650)).astype(np.uint8) +
                    ((hu >= 300) & (hu <= 650)).astype(np.uint8))
    a = np.stack(slab)
    spacing = np.array([every*step, *(pixel*2)])
    window = np.maximum(3, 2*np.rint((10/spacing-1)/2).astype(int)+1)
    inside = tuple(slice(k//2, -(k//2)) for k in window)
    evidence = []
    for level in (1, 2):
        fraction = uniform_filter(a >= level, size=window, output=np.float32, mode="constant")[inside]
        evidence.append([round(100*float(fraction.max()), 1),
                         round(np.count_nonzero(fraction >= .90)*float(spacing.prod())/1000, 2)])
    return dict(status="ok", density=evidence)


def candidates(rows):
    out = []
    for row in rows:
        for c in row["ct"]:
            if not c["broad"] or not (c["thin"] or c["suggest"] or c["thickness"] is None
                                      or c["frames"] >= 600):
                continue
            linked = [x for x in row["xa"] if c["person"] and x["person"] == c["person"] and x["triple"]]
            data = dict(part=row["split"], ordinal=row["rank"], n=c["frames"], levels=c["levels"],
                        thick=c["thickness"], step=round(c["step"], 3) if c["step"] else None,
                        span=round(c["span"], 1), flags=sorted(c["flags"]),
                        shots=max([x["views"] for x in linked], default=0))
            if (linked and c["thin"] and c["span"] >= 80 and "axial" in c["flags"]
                    and not c["multi"] and c["levels"] == c["frames"]):
                try:
                    data.update(density_stats(c["files"]))
                except Exception as exc:
                    data.update(status=type(exc).__name__)
            out.append(data)
    return out


def aggregate(rows):
    totals, series, bands = Counter(), Counter(), Counter()
    study_people = {x["person"] for row in rows for x in row["xa"] if x["person"] and x["triple"]}
    ct_people = {c["person"] for row in rows for c in row["ct"] if c["person"] and c["broad"]}
    matched_people = set()
    for row in rows:
        totals.update(row["counts"])
        totals["folders"] += 1
        xa, ct = row["xa"], row["ct"]
        totals["with_xa"] += bool(xa)
        totals["with_ct"] += bool(ct)
        totals["both"] += bool(xa and ct)
        totals["xa_studies"] += len(xa)
        totals["ct_series"] += len(ct)
        totals["xa_2"] += any(x["stereo"] for x in xa)
        totals["xa_3"] += any(x["triple"] for x in xa)
        totals["xa_rca_hint"] += any(x["hinted"] >= 3 for x in xa)
        totals["xa_studies_3"] += sum(x["triple"] for x in xa)
        totals["xa_unlinked"] += sum(x["person"] is None for x in xa)
        found = set()
        for c in ct:
            pairs = [x for x in xa if c["person"] and x["person"] == c["person"]]
            if c["frames"] >= 40:
                series["40plus"] += 1
            if c["multi"]:
                series["multiframe"] += 1
            if not c["broad"]:
                if c["suggest"]:
                    series["short_or_scout_with_hint"] += 1
                if c["thin"]:
                    series["short_or_scout_thin"] += 1
                continue
            found.add("broad")
            series["broad"] += 1
            if not c["person"]:
                series["unlinked"] += 1
            if c["uncertain"]:
                series["uncertain"] += 1
            series.update(c["flags"])
            t = c["thickness"]
            bands["unknown" if t is None else str(round(t, 3))] += 1
            if pairs:
                found.add("link")
                if any(x["stereo"] for x in pairs):
                    found.add("link2")
                if any(x["triple"] for x in pairs):
                    matched_people.add(c["person"])
                    found.add("link3")
            sets = dict(thin=c["thin"], up_to_15=t is not None and t <= 1.5,
                        hinted=c["suggest"], thin_hint=c["thin"] and c["suggest"],
                        major=c["frames"] >= 600, axial="axial" in c["flags"],
                        thin_axial=c["thin"] and "axial" in c["flags"],
                        thin_span=c["thin"] and c["span"] >= 80 and "axial" in c["flags"],
                        coronary="coronary" in c["flags"], contrast="contrast" in c["flags"])
            for name, ok in sets.items():
                if ok:
                    found.add(name)
                    if c["person"] in study_people:
                        found.add(name + "_any3")
                    if any(x["triple"] for x in pairs):
                        found.add(name + "_link3")
                    if any(x["stereo"] for x in pairs):
                        found.add(name + "_link2")
        totals.update(found)
    totals["unique_linked3"] = len(matched_people)
    totals["unique_any3"] = len(ct_people & study_people)
    return dict(folders_and_files=dict(totals), series=dict(series), thickness=dict(bands))


def search(root, allowed, detail=False):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    folders = []
    keys = sorted(allowed)
    for p in sorted(Path(root).iterdir()):
        if p.is_symlink() or not p.is_dir():
            continue
        token = case_key(p)
        train = token in allowed
        folders.append((p, "training" if train else "other", keys.index(token)+1 if train else 0, detail))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(scan_folder, folders))
    data = {s: aggregate([r for r in rows if s == "all" or r["split"] == s])
            for s in ("training", "other", "all")}
    if detail:
        data["screen"] = candidates(rows)
    return data


def payload(root, allowed, detail=False):
    probes = Path(__file__).resolve().parents[1]/"experiments/heart_mesh_dynamic/probes"
    def source(name):
        return (probes/(name+".py")).read_text(encoding="utf8")
    screen = source("shade_rca_screen").split("def scan_case(")[0]
    geometry = source("shade_rca_geometry")
    link = source("shade_rca_ct_link")
    link = link[link.index("import datetime"):link.index("def _link_reject(")]
    local = Path(__file__).read_text(encoding="utf8").split("def payload(")[0]
    extra = """PatientName PatientBirthDate ImageOrientationPatient ImagePositionPatient SliceThickness
               StudyDescription ImageType ContrastBolusIngredient ContrastBolusAgent ContrastBolusVolume
               NominalPercentageOfCardiacPhase""".split()
    code = "\n".join([screen, geometry, link, local])
    code += f"\nSEARCH_TAGS=[t for t in set(TAGS+{extra!r}) if pydicom.datadict.tag_for_keyword(t) is not None]\n"
    code += f"\nROOT={root!r}\nALLOWED={set(allowed)!r}\nDETAIL={detail!r}\n"
    code += """
try:
    print(json.dumps(search(ROOT, ALLOWED, DETAIL), allow_nan=False, separators=(",",":")))
except Exception as exc:
    import traceback
    print(json.dumps({"error":type(exc).__name__,"location":[f.lineno for f in traceback.extract_tb(exc.__traceback__)]}))
"""
    compile(code, "<aggregate>", "exec")
    return code


if __name__ == "__main__":
    from collect_rca_cine_signals import execute_known_host
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--detail", action="store_true", help="Check signal on matched thin stacks")
    args = parser.parse_args()
    inv = args.root/"rca_server_screen_02/inventory.json"
    allowed = json.loads(inv.read_bytes())["available"]
    if len(set(allowed)) != 63 or any(not re.fullmatch("[0-9a-f]{16}", k) for k in allowed):
        raise ValueError("Unexpected training inventory")
    code = payload(args.remote_root, allowed, args.detail)
    result = execute_known_host(args.host, args.user, code)
    for name in ("training", "other", "all"):
        group = result[name]["folders_and_files"]
        print(name, [group.get(k, 0) for k in ("folders", "both", "unique_linked3",
              "thin_span_link3", "thin_hint_link3", "coronary_link3", "unreadable", "directory_errors")])
    for r in sorted(result.get("screen", []), key=lambda x: x["ordinal"]):
        print(r["ordinal"], r["n"], r["levels"], r["thick"], r["step"], r["span"], r["shots"])
        print("  ", " ".join(r["flags"]))
        if "status" in r:
            print("  ", r["status"], r.get("density", ""))
