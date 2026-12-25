"""Stand-alone read-only server code for the holdout with nominal phases 45,57,69.

The source directory and identity are never returned. Only deidentified, cropped
image bytes may be requested via the separately authorized client.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from PIL import Image
import base64
import hashlib
import itertools
import json
import logging
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pydicom

# The read-only SSH entry point injects these definitions from source.
if __package__:
    from tools.rca_cycle_headers import (
        _num,
        _CYCLE_TAGS,
        _cycle_key,
        _volume,
        _ct_rows,
        _ecg,
    )
    from experiments.heart_mesh_dynamic.probes.shade_rca_screen import (
        TAGS,
        view_header,
        header_side,
        case_key,
    )
    from experiments.heart_mesh_dynamic.probes.shade_rca_frames import thumbnail
    from experiments.heart_mesh_dynamic.probes.shade_rca_cine_server import _load
    from ctdr_pipeline.heart_mesh_motion.xa_cine_signals import motion_summary
    from ctdr_pipeline.heart_mesh_motion.xa_phase_compare import visible_motion
    from tools.xa_cardiac_phase import partial_dtw

PHASES = (45, 57, 69)


def paths(folder):
    for base, dirs, names in os.walk(folder, followlinks=False):
        dirs[:] = [n for n in dirs if not (Path(base) / n).is_symlink()]
        for n in names:
            p = Path(base) / n
            if (
                n.upper() != "DICOMDIR"
                and p.suffix.lower() in ("", ".dcm", ".dicom", ".ima")
                and not p.is_symlink()
                and p.is_file()
            ):
                yield p


def contains_mid(folder, *, replay=False):
    if replay:
        # Re-review only. The previously verified stack has 3 x 224
        # distinct single-frame CT files and six XA series. Sparse reads
        # shortlist folders only, never authorize the use of any pixels.
        entries = list(paths(folder))
        if len(entries) < 3 * 224 + 6:
            return False
        probe = [entries[i] for i in np.linspace(0, len(entries) - 1, 32, dtype=int)]
    else:
        probe = paths(folder)
    for p in probe:
        try:
            h = pydicom.dcmread(
                p,
                stop_before_pixels=True,
                specific_tags=["Modality", "NominalPercentageOfCardiacPhase"],
            )
            if (
                h.get("Modality") == "CT"
                and _num(h.get("NominalPercentageOfCardiacPhase")) == 57
            ):
                return True
        except (ValueError, pydicom.errors.InvalidDicomError):
            continue
    return False


def privacy(h):
    return all(
        str(h.get(t, "")).strip().upper() in {"NO", ""}
        for t in ("BurnedInAnnotation", "RecognizableVisualFeatures")
    )


def validate(folder):
    tags = set(
        _CYCLE_TAGS + TAGS + ["BurnedInAnnotation", "RecognizableVisualFeatures"]
    ) - {"WaveformSequence"}
    stacks, xa = defaultdict(list), defaultdict(list)
    for p in paths(folder):
        h = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=list(tags))
        if (
            h.get("Modality") == "CT"
            and _num(h.get("NominalPercentageOfCardiacPhase")) in PHASES
        ):
            stacks[h.StudyInstanceUID, h.SeriesInstanceUID].append((p, h))
        if h.get("Modality") == "XA":
            xa[h.StudyInstanceUID].append((p, h))
    valid = []
    for batch in stacks.values():
        raw = [h for _, h in batch]
        owners = {_cycle_key(h) for h in raw}
        if (
            None in owners
            or len(owners) != 1
            or len({h.SOPInstanceUID for h in raw}) != len(raw)
        ):
            continue
        grid = _volume([row for h in raw for row in _ct_rows(h)])
        if (
            grid is None
            or grid[3] != set(PHASES)
            or grid[2] != "nominal"
            or len(grid[1]) < 64
        ):
            continue
        geo = grid[0]
        if len({h.get("FrameOfReferenceUID") for h in raw}) != 1 or not raw[0].get(
            "FrameOfReferenceUID"
        ):
            continue
        matched = [v for v in xa.values() if {_cycle_key(h) for _, h in v} == owners]
        if len(matched) != 1:
            continue
        cine = {}
        sync = set()
        for p, h in matched[0]:
            _ecg(h, sync)
            shot = view_header(h, {}, 8)
            i = shot["series"]
            if (
                shot["flags"]
                or not i
                or not privacy(h)
                or max(h.Rows, h.Columns) > 2048
                or shot["frames"] > 300
            ):
                continue
            if i in cine:
                raise ValueError("Duplicate XA series")
            cine[i] = (p, h)
        if len(cine) < 2:
            continue
        if (
            geo[:2] != (512, 512)
            or not np.allclose(geo[2], [1, 0, 0, 0, 1, 0], atol=1e-4)
            or not all(privacy(h) for h in raw)
        ):
            raise ValueError("Unexpected CTA")
        ct = {
            ph: sorted(
                [
                    (p, h)
                    for p, h in batch
                    if float(h.NominalPercentageOfCardiacPhase) == ph
                ],
                key=lambda t: float(t[1].ImagePositionPatient[2]),
            )
            for ph in PHASES
        }
        levels = len(ct[57])
        dz = float(
            ct[57][-1][1].ImagePositionPatient[2] - ct[57][0][1].ImagePositionPatient[2]
        ) / (levels - 1)
        pitch = [dz, *map(float, raw[0].PixelSpacing)]
        if not 0.2 < dz < 1.6 or not 0.15 < min(pitch[1:]) <= max(pitch[1:]) < 1.0:
            raise ValueError("Bad CTA pitch")
        valid.append((ct, cine, pitch, sorted(sync)))
    return valid


def locate(root, training, replay=False):
    folders = [
        p
        for p in Path(root).iterdir()
        if not p.is_symlink() and p.is_dir() and case_key(p) not in training
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        if replay:
            checks = pool.map(lambda p: contains_mid(p, replay=True), folders)
            found = [p for p, ok in zip(folders, checks) if ok]
        if not replay or not found:
            found = [p for p, ok in zip(folders, pool.map(contains_mid, folders)) if ok]
    candidates = [r for folder in found for r in validate(folder)]
    if len(candidates) != 1:
        raise ValueError("Ambiguous 45 57 69")
    return candidates[0]


def pixels(path, h):
    d = pydicom.dcmread(path)
    if (
        d.SOPInstanceUID != h.SOPInstanceUID
        or _cycle_key(d) != _cycle_key(h)
        or not privacy(d)
        or int(d.SamplesPerPixel) != 1
    ):
        raise ValueError("Changed source")
    return d


def xa_raw(source, k, full):
    p, h = source
    d = pixels(p, h)
    array = d.pixel_array
    n = int(h.NumberOfFrames)
    if array.shape != (n, h.Rows, h.Columns) or h.Rows != h.Columns:
        raise ValueError("XA dimensions")
    ids = range(n) if full else [round(0.60 * (n - 1))]
    for i in ids:
        small, _ = thumbnail(array[i], str(d.PhotometricInterpretation))
        with Image.open(BytesIO(base64.b64decode(small))) as img:
            if img.mode != "L" or img.size != (240, 240):
                raise ValueError("Preview dimensions")
            yield img.tobytes()


def slab_spec(ct, pitch):
    # Same physical span and bias as the prior E window; exclude crop corners.
    count = min(len(ct[57]), round(120 / pitch[0]))
    side = min(400, 2 * round(62 / min(pitch[1:])))
    y, x = np.ogrid[:side, :side]
    outside = (y - (side - 1) / 2) ** 2 + (x - (side - 1) / 2) ** 2 > (side / 2) ** 2
    return count, side, outside


def cardiac(ct, pitch):
    count, side, outside = slab_spec(ct, pitch)
    y0 = round(256 - side / 2 - 8 / pitch[1])
    x0 = round(256 - side / 2 - 13 / pitch[2])
    z0 = round((len(ct[57]) - count) / 2)
    if min(y0, x0, z0) < 0:
        raise ValueError("Patch extent")
    for ph in PHASES:
        for path, h in ct[ph][z0 : z0 + count]:
            ds = pixels(path, h)
            if (
                ds.PhotometricInterpretation != "MONOCHROME2"
                or float(ds.RescaleSlope) <= 0
                or str(ds.get("RescaleType", "HU")).upper() != "HU"
            ):
                raise ValueError("Unexpected CT encoding")
            region = ds.pixel_array[y0 : y0 + side, x0 : x0 + side].astype("f")
            val = region * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
            val[outside] = -1024.0
            yield np.rint(np.clip(val, -1024, 2048)).astype("<i2").tobytes()


def send(data):
    print(json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)


def write_bytes(chunks):
    dig = hashlib.sha256()
    for b in chunks:
        sys.stdout.buffer.write(b)
        dig.update(b)
    sys.stdout.buffer.write(dig.digest())
    sys.stdout.buffer.flush()


def meta(ct, cine, pitch, hints):
    shots = {}
    for k, (p, h) in sorted(cine.items()):
        n = int(h.NumberOfFrames)
        shots[k] = dict(
            n=n,
            anchor=round(0.6 * (n - 1)) + 1,
            hw=[int(h.Rows), int(h.Columns)],
            dt=_num(h.get("FrameTime")),
            hint=header_side(h),
        )
    depth, side, _ = slab_spec(ct, pitch)
    return dict(
        phases=list(PHASES),
        levels=len(ct[57]),
        pitch=pitch,
        crop=[depth, side, side],
        xa=shots,
        ecg=hints,
    )


def align(cine, ids):
    result = dict(views=[], pairs=[])
    desc = []
    for k in ids:
        p, h = cine[k]
        frames, _, dt = _load(
            p, dict(n=int(h.NumberOfFrames), angles=view_header(h, {}, 8)["angles_deg"])
        )
        m, _ = motion_summary(frames, [], [])
        d = visible_motion(m)
        desc.append(d)
        result["views"].append(
            dict(
                n=len(frames),
                eligible=len(d[0]),
                dt=dt,
                period=None if d[2] is None else int(d[2]),
                stabilized=bool(m["stabilized"]),
            )
        )
    for i, j in itertools.combinations(range(len(ids)), 2):
        a, b = desc[i], desc[j]

        def pairs(skip):
            if not len(a[0]) or not len(b[0]):
                return []
            return [
                (int(a[0][r]) + 1, int(b[0][s]) + 1)
                for r, s in partial_dtw(a[1], b[1], skip)
            ]

        common = set(pairs(0.34)) & set(pairs(0.25)) & set(pairs(0.45))
        result["pairs"].append(
            dict(index=[i, j], n=len(pairs(0.34)), consensus=sorted(common))
        )
    return result


def run_cli(root, allowed, extended, replay=False):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    ct, cine, pitch, hints = locate(root, allowed, replay)
    if replay and (
        any(len(ct[p]) != 224 for p in PHASES)
        or {k: int(h.NumberOfFrames) for k, (_, h) in cine.items()}
        != {1: 8, 2: 27, 3: 36, 4: 25, 5: 26, 6: 22}
    ):
        raise ValueError("Unexpected replay stack")
    send(meta(ct, cine, pitch, hints))
    while True:
        line = sys.stdin.buffer.readline(128)
        if not line:
            return
        order = json.loads(line)
        cmd = order["cmd"]
        ids = order.get("ids", [])
        if cmd == "finish":
            return
        if not all(type(i) is int and i in cine for i in ids) or len(set(ids)) != len(
            ids
        ):
            raise ValueError("Wrong XA")
        if cmd == "previews" and 1 <= len(ids) <= 16:
            write_bytes(b for k in ids for b in xa_raw(cine[k], k, False))
        elif extended and cmd in ("xa", "review_geometry") and 1 <= len(ids) <= 4:
            cams = []
            for k in ids:
                h = cine[k][1]
                cams.append(
                    dict(
                        angles=view_header(h, {}, 8)["angles_deg"],
                        sid=float(h.DistanceSourceToDetector),
                        sod=float(h.DistanceSourceToPatient),
                        pitch=list(map(float, h.ImagerPixelSpacing)),
                    )
                )
            if cmd == "review_geometry":
                for k, cam in zip(ids, cams):
                    cam["template_digest"] = hashlib.sha256(
                        next(xa_raw(cine[k], k, False))
                    ).hexdigest()
            send(cams)
            if cmd == "xa":
                write_bytes(b for k in ids for b in xa_raw(cine[k], k, True))
        elif extended and cmd == "review_template" and ids == [3]:
            # The only missing reference for the four-pair XA comparison.
            write_bytes(
                [
                    next(
                        frame
                        for i, frame in enumerate(xa_raw(cine[3], 3, True), 1)
                        if i == 25
                    )
                ]
            )
        elif extended and cmd == "ct" and not ids:
            write_bytes(cardiac(ct, pitch))
        elif cmd == "align" and 2 <= len(ids) <= 4:
            send(align(cine, ids))
        else:
            raise ValueError("Invalid command")
