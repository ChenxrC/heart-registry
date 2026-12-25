"""Server-only CT series 4 selection. Name and DOB support research linkage only."""

import datetime as _link_dt
import logging
import os
from pathlib import Path
import re
import unicodedata
import warnings

import pydicom

if __package__:
    from .shade_rca_cine_server import _key


def _link_fields(ds):
    """Keep component boundaries. No phonetic, substring or transliteration matching."""
    pn = ds.get("PatientName")
    if not isinstance(pn, (str, pydicom.valuerep.PersonName)):
        return None
    name = unicodedata.normalize("NFKC", str(pn)).casefold()
    if any(unicodedata.category(c)[0] == "C" for c in name):
        return None
    name = "^".join(" ".join(part.split()) for part in name.split("^")).rstrip("^")
    compact = "".join(c for c in name if c.isalpha())
    if (len(compact) < 2 or any(c.isdigit() or c in "\ufffd?*\\" for c in name)
            or set(compact) == {"x"}
            or compact in {"na", "none", "null", "noname", "patient", "notavailable",
                           "johndoe", "janedoe", "doejohn", "doejane", "无名", "佚名"}
            or compact.startswith(("unknown", "anon", "test", "dummy", "sample", "deidentified",
                                   "未知", "不详", "匿名", "无名氏", "测试"))):
        return None
    dob = str(ds.get("PatientBirthDate") or "").strip()
    if not re.fullmatch(r"[0-9]{8}", dob) or dob in {"19000101", "18000101", "00010101"}:
        return None
    try:
        born = _link_dt.date(int(dob[:4]), int(dob[4:6]), int(dob[6:]))
    except ValueError:
        return None
    if born.year < 1850 or born > _link_dt.date.today():
        return None
    return name, born


def _link_reject(status):
    return dict(status=status, eligible=False), []


def _link_scan(folder, group, paths):
    if (folder.is_symlink() or not folder.is_dir() or not paths
            or paths.keys() != group["runs"].keys()):
        return _link_reject("invalid_selection")
    tags = ["Modality", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID",
            "SeriesNumber", "PatientName", "PatientBirthDate"]
    ct_paths, selected, seen = [], set(), set()
    ct_series, xa_studies, identities = set(), set(), set()

    def fail(exc):
        raise exc

    for base, dirs, names in os.walk(folder, followlinks=False, onerror=fail):
        if any((Path(base) / d).is_symlink() for d in dirs):
            return _link_reject("unsafe_directory")
        for name in names:
            p = Path(base) / name
            if p.suffix.lower() not in (".dcm", ".dicom", ".ima", ""):
                continue
            if p.is_symlink() or not p.is_file():
                return _link_reject("unsafe_file")
            try:
                ds = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=tags)
            except pydicom.errors.InvalidDicomError:
                if not p.suffix and name.upper() == "DICOMDIR":
                    continue
                return _link_reject("unreadable_header")
            modality = ds.get("Modality")
            if modality not in ("CT", "XA"):
                continue
            study = str(ds.get("StudyInstanceUID") or "")
            series = str(ds.get("SeriesInstanceUID") or "")
            sop = str(ds.get("SOPInstanceUID") or "")
            if modality == "XA" and study and _key("xa-study:" + study) != group["study"]:
                continue
            number = str(int(ds.SeriesNumber))
            if modality == "CT" and number != "4":
                continue
            if not (study and series and sop) or sop in seen:
                return _link_reject("ambiguous_instances")
            seen.add(sop)
            if modality == "CT":
                ct_series.add((study, series))
                ct_paths.append(p)
            else:
                xa_studies.add(study)
                if (number in paths and p == paths[number]
                        and _key("xa:" + sop) == group["runs"][number]["key"]):
                    selected.add(number)
            identity = _link_fields(ds)
            if identity is None:
                return _link_reject("invalid_name_or_birth_date")
            identities.add(identity)
    if selected != paths.keys() or len(xa_studies) != 1:
        return _link_reject("missing_selected_xa")
    if len(ct_series) != 1 or len(ct_paths) < 2:
        return _link_reject("missing_or_mixed_ct")
    if group.get("ct_slices", len(ct_paths)) != len(ct_paths):
        return _link_reject("ct_count_mismatch")
    if len(identities) != 1:
        return _link_reject("name_or_birth_date_conflict")
    return dict(status="name_birth_date_research_only", eligible=True), sorted(ct_paths)


def link_ct(folder, group, paths):
    """Only the first return value may be serialized. Paths stay on the server."""
    logger = logging.getLogger("pydicom")
    previous = logger.disabled
    try:
        logger.disabled = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _link_scan(Path(folder), group, paths)
    except Exception:
        # DICOM parser and filesystem exceptions can contain identifiable values.
        return _link_reject("unreadable_header")
    finally:
        logger.disabled = previous
