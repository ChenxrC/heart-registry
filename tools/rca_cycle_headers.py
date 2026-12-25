"""Read-only XA/CT timing screen. No path, tag text, identity or position is emitted.

One folder at a time. Cardiac time is measured on a circle; nominal phase
wins over delays and incomplete timing is never imputed. Temporal indices,
number of reconstructions and plausible heart rate alone do not establish
cardiac phase. The volume and coverage thresholds are screening heuristics.
"""

import datetime as _link_dt
import math
import os
import re
import unicodedata
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom


def _cycle_key(ds):
    """Keep component boundaries. No phonetic, substring or transliteration matching."""
    pn = ds.get("PatientName")
    if not isinstance(pn, (str, pydicom.valuerep.PersonName)):
        return None
    name = unicodedata.normalize("NFKC", str(pn)).casefold()
    if any(unicodedata.category(c)[0] == "C" for c in name):
        return None
    name = "^".join(" ".join(part.split()) for part in name.split("^")).rstrip("^")
    compact = "".join(c for c in name if c.isalpha())
    if (
        len(compact) < 2
        or any(c.isdigit() or c in "\ufffd?*\\" for c in name)
        or set(compact) == {"x"}
        or compact
        in {
            "na",
            "none",
            "null",
            "noname",
            "patient",
            "notavailable",
            "johndoe",
            "janedoe",
            "doejohn",
            "doejane",
            "无名",
            "佚名",
        }
        or compact.startswith(
            (
                "unknown",
                "anon",
                "test",
                "dummy",
                "sample",
                "deidentified",
                "未知",
                "不详",
                "匿名",
                "无名氏",
                "测试",
            )
        )
    ):
        return None
    dob = str(ds.get("PatientBirthDate") or "").strip()
    if not re.fullmatch(r"[0-9]{8}", dob) or dob in {
        "19000101",
        "18000101",
        "00010101",
    }:
        return None
    try:
        born = _link_dt.date(int(dob[:4]), int(dob[4:6]), int(dob[6:]))
    except ValueError:
        return None
    if born.year < 1850 or born > _link_dt.date.today():
        return None
    return name, born


_CYCLE_FIELDS = """
Modality StudyInstanceUID SeriesInstanceUID FrameOfReferenceUID SOPInstanceUID
PatientName PatientBirthDate Rows Columns ImagePositionPatient ImageOrientationPatient
PixelSpacing SliceThickness ConvolutionKernel NumberOfFrames ImageType
CardiacSynchronizationTechnique CardiacSignalSource TriggerTime RWaveTimeVector
ReferencedWaveformSequence CardiacNumberOfImages HeartRate NominalInterval
RRIntervalTimeNominal NominalPercentageOfCardiacPhase NominalCardiacTriggerDelayTime
ActualCardiacTriggerDelayTime TemporalPositionIdentifier
SharedFunctionalGroupsSequence PerFrameFunctionalGroupsSequence
ContrastBolusAgent ContrastBolusIngredient ContrastBolusVolume
SeriesDescription ProtocolName StudyDescription
""".split()
_CYCLE_TAGS = [
    k for k in _CYCLE_FIELDS if pydicom.datadict.tag_for_keyword(k) is not None
]
_CYCLE_GROUPS = (
    "PlanePositionSequence",
    "PlaneOrientationSequence",
    "PixelMeasuresSequence",
    "CardiacSynchronizationSequence",
    "FrameContentSequence",
    "CTReconstructionSequence",
)


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _declared(x):
    return str(x or "").strip().upper() not in (
        "",
        "NONE",
        "NO",
        "N",
        "FALSE",
        "0",
        "0.0",
        "NA",
        "N/A",
        "UNKNOWN",
        "UNSPECIFIED",
    )


def _cycle_lookup(ds, fg=None):
    sources = []
    if fg is not None:
        for group in (fg, *(ds.get("SharedFunctionalGroupsSequence") or [])):
            for k in _CYCLE_GROUPS:
                sources.extend(group.get(k) or [])
            sources.append(group)
    sources.append(ds)

    def get(k):
        for item in sources:
            val = item.get(k)
            if val is not None:
                return val
        return None

    return get


def _time(get):
    nominal = _num(get("NominalPercentageOfCardiacPhase"))
    if nominal is not None and 0 <= nominal <= 100:
        return ("nominal", round(nominal, 2) % 100)
    for key in (
        "NominalCardiacTriggerDelayTime",
        "TriggerTime",
        "ActualCardiacTriggerDelayTime",
    ):
        delay = _num(get(key))
        if delay is None:
            continue
        rr = _num(get("RRIntervalTimeNominal")) or _num(get("NominalInterval"))
        if rr and 200 <= rr <= 3000 and 0 <= delay <= rr:
            return ("delay_rr", round(100 * delay / rr, 2) % 100)
        return ("unscaled_delay", round(delay, 2))
    return ("unknown", None)


def _ecg(ds, hints):
    def add(get):
        if get("RWaveTimeVector") is not None:
            hints.add("r_wave")
        if get("ReferencedWaveformSequence"):
            hints.add("waveform_ref")
        if _time(get)[0] != "unknown":
            hints.add("trigger_or_phase")
        if _declared(get("CardiacSynchronizationTechnique")) or _declared(
            get("CardiacSignalSource")
        ):
            hints.add("gating")
        if any(
            (_num(get(k)) or 0) > 0
            for k in ("NominalInterval", "RRIntervalTimeNominal", "HeartRate")
        ):
            hints.add("rate_or_rr")

    add(ds.get)
    for fg in (
        ds.get("PerFrameFunctionalGroupsSequence")
        or ds.get("SharedFunctionalGroupsSequence")
        or []
    ):
        add(_cycle_lookup(ds, fg))


def _ct_rows(ds):
    shared = ds.get("SharedFunctionalGroupsSequence") or []
    frames = ds.get("PerFrameFunctionalGroupsSequence") or (
        [shared[0]] if shared else [None]
    )
    if len(frames) != int(ds.get("NumberOfFrames", 1)):
        raise ValueError("Incomplete functional groups")
    rows = []
    for fg in frames:
        get = _cycle_lookup(ds, fg)
        pos = tuple(round(float(t), 2) for t in get("ImagePositionPatient"))
        orientation = tuple(round(float(t), 5) for t in get("ImageOrientationPatient"))
        spacing = tuple(round(float(t), 4) for t in get("PixelSpacing"))
        thick = round(float(get("SliceThickness")), 4)
        if (
            len(pos) != 3
            or len(orientation) != 6
            or len(spacing) != 2
            or not all(map(math.isfinite, (*pos, *orientation, *spacing, thick)))
            or min(*spacing, thick) <= 0
        ):
            raise ValueError("Invalid grid")
        kernel = str(get("ConvolutionKernel") or "")
        geometry = (int(ds.Rows), int(ds.Columns), orientation, spacing, thick, kernel)
        source, val = _time(get)
        rows.append((geometry, pos, source, val))
    return rows


def _volume(rows):
    geometry, _, source, _ = rows[0]
    positions = defaultdict(set)
    unique = set()
    for geo, pos, src, phase in rows:
        if src != source or geo != geometry or pos in positions[phase]:
            return None
        positions[phase].add(pos)
        unique.add(pos)
    if len(unique) < 2 or any(
        len(locations) != len(unique) for locations in positions.values()
    ):
        return None
    orient = np.asarray(geometry[2]).reshape(2, 3)
    if not np.allclose(orient @ orient.T, np.eye(2), atol=0.0002):
        return None
    normal = np.cross(*orient)
    ordered = np.asarray(sorted(unique))
    ordered = ordered[np.argsort(ordered @ normal)]
    delta = np.diff(ordered, axis=0)
    step = float(np.median(delta @ normal))
    if step < 0.05 or not np.allclose(delta, normal * step, atol=0.03, rtol=0.005):
        return None
    return geometry, frozenset(unique), source, set(positions), step


def _cycle_summary(grid, scope, contrast, cardiac):
    geometry, pos, source, times, step = grid
    if source not in ("nominal", "delay_rr") or len(times) < 2:
        return None
    pts = sorted(times)
    gap = round(max(q - p for p, q in zip(pts, pts[1:] + [pts[0] + 100])), 2)
    span = round(100 - gap, 2)
    coverage = round(step * (len(pos) - 1), 2)
    enough = len(pos) >= 64 and coverage >= 70
    return dict(
        source=source,
        scope=scope,
        n=len(pts),
        phase_pct=pts if len(pts) <= 40 else [],
        span_pct=span,
        max_gap_pct=gap,
        levels=len(pos),
        z_mm=coverage,
        thick_mm=geometry[4],
        step_mm=round(step, 4),
        thin=bool(max(geometry[4], step) <= 1.5),
        wide=bool(enough and len(pts) >= 3 and span > 14),
        full=bool(enough and len(pts) >= 8 and gap <= 20),
        contrast_hint=bool(contrast),
        cardiac_hint=bool(cardiac),
    )


def _cycle_scan_headers(headers, keyfun):
    xa = defaultdict(set)
    xa_runs = set()
    hints = defaultdict(set)
    ecg = set()
    batches = {}
    seen = set()
    duplicates = 0
    multi = 0
    skipped = 0
    for ds in headers:
        try:
            modality = str(ds.get("Modality") or "")
            if modality not in ("CT", "XA", "ECG"):
                continue
            who = keyfun(ds)
            study, series = str(ds.StudyInstanceUID), str(ds.SeriesInstanceUID)
            if not study or not series:
                raise ValueError("Missing UID")
            if modality == "ECG":
                ecg.add((who, study))
                continue
            if modality == "XA":
                xa_runs.add((study, series, str(ds.get("SOPInstanceUID") or "")))
                xa[study].add(who)
                _ecg(ds, hints[study])
                continue
            key = (study, series)
            entry = batches.setdefault(
                key,
                dict(
                    ids=set(),
                    frames=set(),
                    rows=[],
                    bad=False,
                    marked=False,
                    contrast=False,
                    cardiac=False,
                ),
            )
            entry["ids"].add(who)
            entry["frames"].add(str(ds.get("FrameOfReferenceUID") or ""))
            try:
                sop = str(ds.SOPInstanceUID)
                if not sop:
                    raise ValueError("Missing UID")
                if sop in seen:
                    duplicates += 1
                    continue
                seen.add(sop)
                if int(ds.get("NumberOfFrames", 1)) > 1:
                    multi += 1
                if not entry["contrast"]:
                    entry["contrast"] = (
                        any(
                            _declared(ds.get(k))
                            for k in ("ContrastBolusAgent", "ContrastBolusIngredient")
                        )
                        or (_num(ds.get("ContrastBolusVolume")) or 0) > 0
                    )
                if not entry["cardiac"]:
                    text = " ".join(
                        str(ds.get(k) or "")
                        for k in (
                            "ProtocolName",
                            "StudyDescription",
                            "SeriesDescription",
                        )
                    )
                    entry["cardiac"] = bool(
                        re.search(
                            "ECG|EKG|GATED|CARDIAC|CORONARY|CCTA|冠脉|心脏|门控",
                            text,
                            re.I,
                        )
                    )
                entry["rows"].extend(_ct_rows(ds))
            except Exception:
                entry["bad"] = True
                skipped += 1
                try:
                    groups = (
                        ds.get("PerFrameFunctionalGroupsSequence")
                        or ds.get("SharedFunctionalGroupsSequence")
                        or [None]
                    )
                    if any(
                        _time(_cycle_lookup(ds, g))[0] in ("nominal", "delay_rr")
                        for g in groups
                    ):
                        entry["marked"] = True
                except Exception:
                    pass
        except Exception:
            skipped += 1

    linked_ids = {
        next(iter(ids)) for ids in xa.values() if len(ids) == 1 and None not in ids
    }
    candidates, unlinked = [], []
    merge = defaultdict(list)
    incomplete = linked = untimed = delay = 0
    timed = linked_timed = incomplete_timed = linked_incomplete_timed = 0
    for (study, _), entry in batches.items():
        match = len(entry["ids"]) == 1 and entry["ids"].issubset(linked_ids)
        linked += int(match)
        rows = entry["rows"]
        marked = entry["marked"] or any(x[2] in ("nominal", "delay_rr") for x in rows)
        timed += int(marked)
        linked_timed += int(match and marked)
        if (
            match
            and rows
            and len({x[1] for x in rows}) < len(rows)
            and not any(x[2] in ("nominal", "delay_rr") for x in rows)
        ):
            untimed += 1
        if match and any(x[2] == "unscaled_delay" for x in rows):
            delay += 1
        grid = (
            None
            if entry["bad"]
            or not rows
            or len(entry["frames"]) != 1
            or len(entry["ids"]) != 1
            else _volume(rows)
        )
        if not grid:
            incomplete += int(match)
            incomplete_timed += int(marked)
            linked_incomplete_timed += int(marked and match)
            continue
        candidate = _cycle_summary(grid, "series", entry["contrast"], entry["cardiac"])
        if candidate:
            (candidates if match else unlinked).append(candidate)
        frame = next(iter(entry["frames"]))
        if frame and grid[2] in ("nominal", "delay_rr"):
            merge[
                match, study, next(iter(entry["ids"])), frame, grid[0], grid[1], grid[2]
            ].append((grid, entry))

    for key, group in merge.items():
        if len(group) < 2:
            continue
        grid = group[0][0]
        phases = set.union(*(g[3] for g, e in group))
        if len(phases) <= max(len(g[3]) for g, e in group):
            continue
        pooled = (*grid[:3], phases, grid[4])
        candidate = _cycle_summary(
            pooled,
            "same_grid",
            all(e["contrast"] for g, e in group),
            any(e["cardiac"] for g, e in group),
        )
        if candidate:
            (candidates if key[0] else unlinked).append(candidate)
    candidates.sort(
        key=lambda a: (
            a["full"],
            a["wide"],
            a["z_mm"] >= 70,
            a["span_pct"],
            a["thin"],
            a["n"],
        ),
        reverse=True,
    )
    return dict(
        ct_series=len(batches),
        xa_runs=len(xa_runs),
        xa_studies=len(xa),
        linked_series=linked,
        timed_series=timed,
        linked_timed=linked_timed,
        incomplete_timed=incomplete_timed,
        linked_incomplete_timed=linked_incomplete_timed,
        unlinked_multiphase=bool(unlinked),
        unlinked_wide=any(q["wide"] for q in unlinked),
        unlinked_full=any(q["full"] for q in unlinked),
        xa_ecg=sorted(
            set().union(
                *(hints[k] for k in xa if len(xa[k]) == 1 and None not in xa[k])
            )
        ),
        ecg_object=any(
            study in xa and xa[study] == {identity} and identity is not None
            for identity, study in ecg
        ),
        multiframe_ct=multi,
        repeated_untimed=untimed,
        unscaled_delay=delay,
        incomplete=incomplete,
        skipped=skipped,
        duplicate_ct=duplicates,
        best=candidates[0] if candidates else None,
        candidates=candidates[:6],
    )


def scan(folder, keyfun=None, inspect_header=None, extra_tags=()):
    """Read metadata in memory. Invoke on a selected non-symlink case folder."""
    root = Path(folder)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid study folder")
    counts = dict(read=0, errors=0, other_dicom=0)

    def failed(exc):
        counts["errors"] += 1

    def datasets():
        for base, dirs, names in os.walk(root, followlinks=False, onerror=failed):
            dirs[:] = [n for n in dirs if not (Path(base) / n).is_symlink()]
            for n in names:
                path = Path(base) / n
                if n.upper() == "DICOMDIR" or path.is_symlink() or not path.is_file():
                    continue
                try:
                    if path.suffix.lower() not in ("", ".dcm", ".dicom", ".ima"):
                        with path.open("rb") as stream:
                            stream.seek(128)
                            if stream.read(4) != b"DICM":
                                continue
                        counts["other_dicom"] += 1
                    h = pydicom.dcmread(
                        path,
                        stop_before_pixels=True,
                        specific_tags=_CYCLE_TAGS + list(extra_tags),
                    )
                except Exception as exc:
                    failed(exc)
                    continue
                counts["read"] += 1
                if inspect_header is not None:
                    inspect_header(h)
                yield h

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = _cycle_scan_headers(datasets(), keyfun or _cycle_key)
    out.update(counts)
    return out
