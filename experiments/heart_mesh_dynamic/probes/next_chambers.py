"""Isolated, local TotalSegmentator process. Uses installed weights and license checks."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(ct, out):
    from totalsegmentator.config import (
        get_config_key,
        get_weights_dir,
        has_valid_license_offline,
    )
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator

    if get_config_key("send_usage_stats") or has_valid_license_offline()[0] != "yes":
        raise ValueError("Use local weights, an active license, and disabled statistics")
    for k in [297, 298, 301]:
        if not list(get_weights_dir().glob(f"Dataset{k}_*/*/fold_0/checkpoint_final.pth")):
            raise ValueError("Expected local models")
    before = sha(ct)
    out.mkdir(parents=True, exist_ok=False)
    f = out / "labels.nii.gz"
    task = "heartchambers_highres"
    totalsegmentator(
        ct,
        f,
        task=task,
        ml=True,
        device="gpu",
        robust_crop=True,
        nr_thr_resamp=1,
        nr_thr_saving=1,
        quiet=True,
    )
    if sha(ct) != before:
        raise ValueError("Changed CT")
    r = dict(
        input_sha256=before,
        output_sha256=sha(f),
        task=task,
        model=301,
        robust_crop=True,
        version=version("TotalSegmentator"),
        labels=class_map[task],
        clinical_use=False,
    )
    (out / "report.json").write_text(json.dumps(r, indent=2), encoding="utf8")
    print("Saved", out.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ct", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.ct.resolve(), a.out.resolve())
