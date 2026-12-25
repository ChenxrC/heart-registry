"""Read the deidentified G preview pair with the original replay checks."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import run_rca_g as client
from rca_g_anatomy import resolve_mount, open_replay


def acquire(args):
    args.extended = True
    code = resolve_mount(client.program(args, replay=True))
    out = args.artifacts / "rca_g_cine_01/input"
    with open_replay(args, code) as s:
        s.update(frames={}, timing={}, matches={}, out=out)
        client.step(s, "xa 2 3")
        client.step(s, "align 2 3")
    for k in (2, 3):
        for i in range(4):
            with Image.open(
                args.artifacts / "rca_g_pose_01" / f"pair_{i}_s{k}.png"
            ) as im:
                if not np.array_equal(
                    s["frames"][k][i + (11 if k == 2 else 18)], np.asarray(im)
                ):
                    raise ValueError("G reviewed frame mismatch")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "xa.npz", s2=s["frames"][2], s3=s["frames"][3])
    meta = dict(
        cams=[s["cams"][k] for k in (2, 3)],
        timing=s["timing"],
        matches=s["matches"][2, 3],
    )
    (out / "setup.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False), encoding="utf8"
    )
    print("Reference and all eight reviewed frames verified", meta["matches"])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root", nargs="?", default="/__matching_g_study__")
    acquire(p.parse_args())
