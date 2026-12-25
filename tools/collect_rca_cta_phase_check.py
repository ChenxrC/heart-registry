"""Server-only verification of repeated layers and coverage for shortlisted CT."""
from collections import Counter, defaultdict
import argparse
import json
import logging
import os
from pathlib import Path
import warnings

import numpy as np
import pydicom


def phase_stat(rows):
    """Check repeated positions and whether a timing tag splits complete volumes."""
    positions = [tuple(round(float(a), 2) for a in ds.ImagePositionPatient) for ds in rows]
    levels = Counter(positions)
    groups = {}
    tr = {}
    for tag in ("TriggerTime", "NominalPercentageOfCardiacPhase", "TemporalPositionIdentifier",
                "NominalCardiacTriggerDelayTime", "AcquisitionNumber", "NominalInterval"):
        values = [ds.get(tag) for ds in rows]
        if any(v is None for v in values):
            continue
        values = [round(float(v), 3) for v in values]
        unique = sorted(set(values))
        sets = defaultdict(set)
        for loc, val in zip(positions, values):
            sets[val].add(loc)
        matched = len(rows) == len(levels)*len(sets) and all(len(s) == len(levels) for s in sets.values())
        groups[tag] = [len(unique), bool(matched)]
        if tag in ("TriggerTime", "NominalPercentageOfCardiacPhase") and len(unique) <= 6 and matched:
            tr[tag] = unique
    base = rows[0]
    same = all(np.allclose(r.ImageOrientationPatient, base.ImageOrientationPatient, atol=1e-4)
               and np.allclose(r.PixelSpacing, base.PixelSpacing, atol=1e-4)
               and [r.Rows, r.Columns] == [base.Rows, base.Columns] for r in rows)
    return dict(count=len(rows), depths=len(levels), repeats=sorted(set(levels.values())),
                uniform=bool(same), pixel=round(float(base.PixelSpacing[0]), 3),
                tag_counts=groups, timing=tr)


def chest_coverage(paths, datasets):
    """Estimate lung support and central density around the project's lung pivot."""
    ref = np.asarray(datasets[0].ImageOrientationPatient, float).reshape(2, 3)
    step = np.asarray(datasets[0].PixelSpacing, float)
    dc, dr = ref[0]*step[1], ref[1]*step[0]
    normal = np.cross(*ref)
    origin = np.asarray([r.ImagePositionPatient for r in datasets], float)
    order = np.argsort(origin @ normal)
    if abs(normal[2]) < .98 or not np.allclose(np.diff(origin[order], axis=0), normal*.625, atol=.04):
        return dict(status="non_axial_or_mixed")
    def pixels(i):
        ds = pydicom.dcmread(paths[i])
        if ds.pixel_array.shape != (512,512) or str(ds.get("RescaleType","HU")).upper() != "HU":
            raise ValueError("unsupported")
        return ds.pixel_array.astype(np.float32)*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
    sampled = order[::4]
    air = np.stack([_ct_body_air(pixels(i))[1] for i in sampled])
    try:
        mid = _ct_pivot(air, origin[sampled], dc, dr)
    except CTGridError:
        return dict(status="no_reliable_lung_pivot")
    # Keep only a small neighbourhood around a rough cardiac centre in memory.
    axial = (origin[order] - mid) @ normal
    subset = order[abs(axial) <= 75][::2]
    if len(subset) < 80:
        return dict(status="insufficient_coverage")
    slices = []
    for i in subset:
        hu = pixels(i)
        y, x = np.nonzero(hu > 145)
        weight = np.minimum((hu[y,x]-145)/620, 1.4)
        slices.append((origin[i], y, x, weight))
    stat = _density_check(slices, mid, dc, dr)
    return dict(status="pivot_in_scan", both_margins_75=bool(min(-axial[0], axial[-1])>=75),
                near200=stat["metrics"][2]["peak_fraction"])


def verify(root, wanted):
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    fields = ("Modality SeriesInstanceUID StudyInstanceUID SOPInstanceUID ImagePositionPatient "
              "ImageOrientationPatient PixelSpacing Rows Columns SliceThickness TriggerTime "
              "NominalPercentageOfCardiacPhase TemporalPositionIdentifier NominalCardiacTriggerDelayTime "
              "AcquisitionNumber NominalInterval PatientName PatientBirthDate HeartRate "
              "RWaveTimeVector CardiacSynchronizationTechnique").split()
    fields = [k for k in fields if pydicom.datadict.tag_for_keyword(k) is not None]
    output = {}
    for folder in Path(root).iterdir():
        if folder.is_symlink() or not folder.is_dir() or case_key(folder) not in wanted:
            continue
        label, study = wanted[case_key(folder)]
        if label in output:
            raise ValueError("Duplicate folder")
        stacks, xa = defaultdict(list), []
        for base, _, names in os.walk(folder, followlinks=False):
            for n in names:
                p = Path(base)/n
                if p.is_symlink() or n.upper()=="DICOMDIR" or p.suffix.lower() not in (".dcm",".dicom",".ima",""):
                    continue
                h = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=fields)
                if h.get("Modality") == "XA" and key("xa-study:"+str(h.StudyInstanceUID)) == study:
                    xa.append(h)
                elif h.get("Modality") == "CT" and float(h.get("SliceThickness") or 0) == .625:
                    stacks[h.SeriesInstanceUID].append((p,h))
        ids = {_link_fields(ds) for ds in xa}
        if not xa or len(ids)!=1 or None in ids:
            raise ValueError("Unverified XA")
        actual = []
        for stack in stacks.values():
            if len(stack)<80:
                continue
            paths, rows = zip(*stack)
            if {_link_fields(ds) for ds in rows} != ids or len({ds.SOPInstanceUID for ds in rows}) != len(rows):
                raise ValueError("Inconsistent CT")
            stat = phase_stat(rows)
            if len(rows)>900:
                try:
                    stat["coverage"] = chest_coverage(paths, rows)
                except Exception as e:
                    stat["coverage"] = dict(status=type(e).__name__)
            actual.append(stat)
        output[label] = dict(xa_sync=any(any(k in ds for k in ("TriggerTime","RWaveTimeVector",
                            "CardiacSynchronizationTechnique","NominalInterval")) for ds in xa),
                            ct=sorted(actual, key=lambda x:x["count"], reverse=True))
    return output


def assemble(root, remote_root, specs):
    base = Path(__file__).resolve().parents[1]/"experiments/heart_mesh_dynamic/probes"
    def src(name):
        return (base/(name+".py")).read_text(encoding="utf8")
    code = src("shade_rca_screen").split("def scan_case(")[0]
    code += "\n" + src("shade_rca_ct_link").split("def _link_reject(")[0]
    code += "\n" + src("shade_rca_ct_grid").split("def _ct_read_stack(")[0]
    helper = Path(__file__).with_name("collect_rca_cta_screen.py").read_text(encoding="utf8")
    code += "\ndef _density_check(" + helper.split("def _density_check(")[1].split("def _companion_headers(")[0]
    code += "\n" + Path(__file__).read_text(encoding="utf8").split("def assemble(")[0]
    source = root/"rca_server_screen_02"
    allowed = sorted(json.loads((source/"inventory.json").read_bytes())["available"])
    cases = [c for p in source.glob("headers_*.json") for c in json.loads(p.read_bytes())["cases"]]
    wanted = {}
    for spec in specs:
        if not (spec[0] in "DEFG" and 1 <= int(spec[1:]) <= len(allowed)):
            raise ValueError("Unknown selection")
        token = allowed[int(spec[1:])-1]
        study, = [s for c in cases if c["case_key"]==token for s in c["xa_studies"]]
        wanted[token] = (spec[0], study["study_key"])
    code += f"\nroot={remote_root!r}\nwanted={wanted!r}\n"
    code += """
try:
    print(json.dumps(verify(root,wanted),allow_nan=False))
except Exception as exc:
    import traceback
    print(json.dumps({"error":type(exc).__name__,"location":[f.lineno for f in traceback.extract_tb(exc.__traceback__)]}))
"""
    compile(code, "<phase>", "exec")
    return code


if __name__ == "__main__":
    from collect_rca_cine_signals import execute_known_host
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("specs", nargs="+")
    args = parser.parse_args()
    code = assemble(args.root, args.remote_root, args.specs)
    summary = execute_known_host(args.host, args.user, code)
    for k, g in sorted(summary.items()):
        print(k, "XA sync fields", g["xa_sync"])
        for item in g["ct"]:
            for field, value in item.items():
                print(" ", field, value)
