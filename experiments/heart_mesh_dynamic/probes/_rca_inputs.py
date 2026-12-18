"""Local research inputs. No patient, annotations or pre-approved digest in source."""

from __future__ import annotations

import os
import re
from pathlib import Path

from ctdr_pipeline.heart_mesh_motion.inputs import OUTPUT_ROOT, read_json_snapshot

ROOT = Path(__file__).resolve().parents[3]
WEB = ROOT / "web"


def read_profile(path):
    profile, digest = read_json_snapshot(Path(path))
    if profile.get("schema") != "heart_registry_rca_v1":
        raise ValueError("Unsupported RCA profile. See docs/RCA_WORKFLOW.md")
    if not isinstance(profile.get("case_id"), str) or not re.fullmatch(r"[0-9]+", profile["case_id"]):
        raise ValueError("Set a numeric case_id in the private RCA profile")
    return profile, digest


def _load():
    name = os.environ.get("HEART_RCA_PROFILE")
    if not name:
        return {}, None
    return read_profile(name)


PROFILE, PROFILE_SHA = _load()
CASE = str(PROFILE.get("case_id", ""))


def path(key):
    item = PROFILE.get("paths", {}).get(key)
    if not item:
        raise ValueError(f"Missing local paths.{key} in HEART_RCA_PROFILE")
    result = Path(item).expanduser()
    if not result.is_absolute():
        raise ValueError(f"Expected absolute path for {key}")
    return result


def stage(name):
    """Keep stage directory names configurable for archived and fresh runs."""
    directory = PROFILE.get("stages", {}).get(name, name)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", directory):
        raise ValueError(f"Invalid stage directory {directory!r}")
    return OUTPUT_ROOT / directory


def pin(name):
    value = PROFILE.get("sha256", {}).get(name, "")
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Missing trusted sha256.{name} in HEART_RCA_PROFILE")
    return value


def hint(name):
    """Load research hints only, never infer an affirmative review from an XY pair."""
    value = PROFILE.get("hints", {}).get(name)
    if value is None:
        raise ValueError(f"Missing hints.{name} in HEART_RCA_PROFILE")
    return value


def integer_keys(mapping):
    return {int(k): v for k, v in mapping.items()}


def decisions(name):
    """An optional sidecar can clarify missing choices for one exact review only."""
    info = PROFILE.get("review_decisions", {})
    if not info:
        return set()
    if info.get("review_sha256") != pin("review"):
        raise ValueError("Supplemental decisions belong to a different review")
    if name not in {"same", "upstream"}:
        raise ValueError("Unknown supplemental decision")
    rows = info.get(name, [])
    allowed = {("A", 22, 18), ("B", 22, 18), ("A", 23, 19)}
    result = set()
    for item in rows:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or not isinstance(item[0], str)
            or any(type(t) is not int for t in item[1:])
            or tuple(item) not in allowed
            or tuple(item) in result
        ):
            raise ValueError(f"Invalid {name} review entry")
        result.add(tuple(item))
    return result


def require_profile():
    if not PROFILE:
        raise ValueError("Set HEART_RCA_PROFILE to a private JSON file. See docs/RCA_WORKFLOW.md")
