"""Detect other possible phase signals without exporting temporal vectors or identifiers."""

import re
from collections import Counter, defaultdict

import pydicom

if __package__:
    from experiments.heart_mesh_dynamic.probes.shade_rca_screen import (
        TAGS,
        best_three,
        view_header,
    )
    from tools.rca_cycle_headers import _ct_rows, _cycle_key, scan


def extra(folder, training):
    series = defaultdict(list)
    shots = defaultdict(list)
    ids = defaultdict(set)
    failed = Counter()

    def inspect_header(h):
        modality = h.get("Modality")
        if modality not in ("CT", "XA"):
            return
        who = _cycle_key(h)
        study = h.get("StudyInstanceUID")
        if modality == "XA":
            ids[study].add(who)
            try:
                v = view_header(h, {}, 8)
                if not v["flags"]:
                    shots[study].append(v)
            except Exception:
                failed["bad_xa"] += 1
            return
        key = (study, h.get("SeriesInstanceUID"))
        try:
            rows = _ct_rows(h)
        except (KeyError, TypeError, AttributeError, ValueError):
            missing = any(
                h.get(k) is None
                for k in (
                    "SliceThickness",
                    "PixelSpacing",
                    "ImagePositionPatient",
                    "ImageOrientationPatient",
                )
            )
            failed["missing_geometry" if missing else "other_bad_ct"] += 1
            return
        image_type = str(h.get("ImageType") or "").upper()
        text = " ".join(
            str(h.get(k) or "")
            for k in ("SeriesDescription", "ProtocolName", "StudyDescription")
        )
        tokens = set(
            int(q) for q in re.findall(r"(?<![\d.])(100|[0-9]{1,2})\s*[%％]", text)
        )
        for geo, pos, kind, val in rows:
            series[key].append(
                (
                    who,
                    pos,
                    kind,
                    geo,
                    h.get("TemporalPositionIdentifier"),
                    tokens,
                    "DERIVED" in image_type or "LOCALIZER" in image_type,
                    h.get("AcquisitionNumber"),
                )
            )

    tags = [
        k
        for k in TAGS + ["AcquisitionNumber"]
        if k != "WaveformSequence" and pydicom.datadict.tag_for_keyword(k) is not None
    ]
    x = scan(folder, inspect_header=inspect_header, extra_tags=tags)
    xa_ids = {next(iter(v)) for v in ids.values() if len(v) == 1 and None not in v}
    timed_owners = set()
    metrics = Counter(failed)
    for rows in series.values():
        who = {r[0] for r in rows}
        if len(who) != 1 or not who.issubset(xa_ids):
            continue
        if any(r[2] in ("nominal", "delay_rr") for r in rows):
            timed_owners.update(who)
            continue
        if any(r[5] for r in rows):
            metrics["untimed_with_pct"] += 1
        pts = Counter(r[1] for r in rows)
        if len(rows) == len(pts):
            continue
        metrics["repeat_series"] += 1
        metrics["repeat_derived_or_locator"] += int(any(r[6] for r in rows))
        metrics["repeat_temporal_index"] += int(
            len({r[4] for r in rows if r[4] is not None}) > 1
        )
        metrics["repeat_distinct_acq"] += int(
            len({r[7] for r in rows if r[7] is not None}) > 1
        )
        metrics["repeat_partial"] += int(len(set(pts.values())) != 1)
        metrics["repeat_too_few"] += int(len(pts) < 64)
        metrics["repeat_deep_uniform"] += int(
            len(pts) >= 64 and len(set(pts.values())) == 1
        )
        metrics["repeat_at_least_eight"] += int(
            len(pts) >= 64 and min(pts.values()) >= 8
        )
    marker = None
    if x["best"]:
        k = x["best"]
        usable = [
            v
            for study, v in shots.items()
            if ids[study] == timed_owners and len(timed_owners) == 1
        ]
        triple = any(best_three(v, 15) is not None for v in usable)
        marker = (
            k["span_pct"],
            tuple(k["phase_pct"]),
            bool(training),
            triple,
            any(any(q["header_hint"] == "RCA" for q in v) for v in usable),
            bool(k["cardiac_hint"]),
        )
    x.update(extra=metrics, marker=marker)
    return x
