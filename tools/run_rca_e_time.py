"""Read-only E S4/S5 phase experiment. No image or transform writer."""

import argparse
import getpass
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import rca_e_bone_remote
from PIL import Image
from rca_e_dtw import build_code
from rca_e_short_motion import code_for
from run_rca_cardiac_window import retrieve


def remote(ssh, code, limit):
    inp, out, _ = ssh.exec_command(
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -", timeout=480
    )
    inp.write(code.encode("utf8"))
    inp.channel.shutdown_write()
    raw = out.read(limit + 1)
    if len(raw) > limit or out.channel.recv_exit_status():
        raise ValueError("Wrong remote response")
    return raw


def sequences(ssh, args):
    n = 59 * 240 * 240
    raw = remote(ssh, code_for(args, full=True), n + 32)
    if len(raw) != n + 32 or hashlib.sha256(raw[:n]).digest() != raw[n:]:
        raise ValueError("Incomplete XA thumbnails")
    a = np.frombuffer(raw[:n], np.uint8).reshape(59, 240, 240)
    frames = [a[:27], a[27:]]
    for i, f in enumerate((17, 20)):
        with Image.open(
            args.artifacts / "rca_cta_views_01" / f"E_S{i + 4}_F{f}.png"
        ) as ref:
            if not np.array_equal(frames[i][f - 1], np.asarray(ref)):
                raise ValueError("XA reference mismatch")
    return frames


def alignment(ssh, args):
    data = json.loads(
        remote(
            ssh,
            build_code(
                args.artifacts, args.remote_root, args.ranks, include_pairs=True
            ),
            8000,
        )
    )
    old = json.loads((args.artifacts / "rca_e_cine_61/summary.json").read_bytes())[
        "dtw"
    ]
    tests = [data["baseline"], *data["sensitivity"]]
    pairs = []
    for q in tests:
        p = np.asarray(q.pop("pairs"))
        if (
            p.shape != (q["count"], 2)
            or p.dtype.kind not in "ui"
            or (p < 1).any()
            or (p > [27, 32]).any()
            or (np.diff(p, axis=0) <= 0).any()
        ):
            raise ValueError("Invalid DTW pairs")
        pairs.append([tuple(map(int, a)) for a in p])
    if data != old:
        raise ValueError("DTW changed")
    return pairs


def acquire(s, args):
    import paramiko

    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(
            args.host,
            username=args.user,
            password=getpass.getpass("SSH password: "),
            allow_agent=False,
            look_for_keys=False,
            timeout=12,
            auth_timeout=15,
        )
        if "frames" not in s:
            s["frames"] = sequences(ssh, args)
            print(
                "Two reference images reproduced. 59 cropped frames in RAM.", flush=True
            )
        if "pairs" not in s:
            s["pairs"] = alignment(ssh, args)
            print("DTW reproduced", list(map(len, s["pairs"])), flush=True)
        if "vol" not in s:
            s.update(retrieve(args, client=ssh))
            s.update(cams=[s["cameras"]["E"][str(j)] for j in (4, 5)])
        if "transform" not in s:
            raw = remote(ssh, rca_e_bone_remote.build(args, "fit", "memory"), 80000)
            data = json.loads(raw)
            if set(data) != {"summary", "private"}:
                raise ValueError("Invalid bone assessment")
            prev = json.loads(
                (args.artifacts / "rca_e_bone_01/summary.json").read_bytes()
            )
            for a, b in zip(
                prev["background"]["joint"],
                data["summary"]["background"]["joint"],
                strict=True,
            ):
                if any(abs(a[k] - b[k]) > 0.001 for k in ("held_after", "train_after")):
                    raise ValueError("Prior camera differs")
            s["transform"] = data["private"]["joint"]
            print("Frozen background scores reproduced", flush=True)


def run(s, args, cmd):
    if cmd == "read":
        acquire(s, args)
    elif cmd == "cta":
        import rca_e_phase_paths
        import rca_e_refine

        importlib.reload(rca_e_refine).prepare(s)
        s["paths"], s["arms3"], s["interp"] = importlib.reload(rca_e_phase_paths).build(
            s
        )
        print(s["interp"], flush=True)
    elif cmd == "xa":
        from tools import rca_e_seq_paths as seq

        if "scores" not in s:
            s["scores"] = seq.probabilities(args.artifacts, s["frames"])
            print("Segmentation scores available", flush=True)
        s["seq"] = importlib.reload(seq).extract(s["scores"])
        for i, rows in enumerate(s["seq"]):
            print(
                i + 4,
                "traced / stable",
                sum(bool(r["lines"]) for r in rows),
                sum(r["stable"] for r in rows),
                "reference candidates",
                [
                    (j, len(rows[j - 1]["lines"]), rows[j - 1]["stable"])
                    for j in ((12, 17), (20, 25))[i]
                ],
                flush=True,
            )
    elif cmd in ("track", "fit", "check", "publish"):
        import rca_e_time

        importlib.reload(rca_e_time).run(s, cmd)
    else:
        raise ValueError("Unknown stage")


def main():
    import traceback

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts", type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root")
    p.add_argument("--ranks", nargs=1, type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()
    if (
        args.ranks != [40]
        or args.out.exists()
        or args.out.is_symlink()
        or args.out.resolve().parent != args.artifacts.resolve()
        or not args.out.name.startswith("rca_e_time_")
    ):
        raise ValueError("E only. Fresh output under artifacts required")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    state = dict(artifacts=args.artifacts.resolve(), out=args.out.resolve())
    stages = iter(("read", "cta", "xa", "track", "fit", "check", "publish", "finish"))
    cmd = next(stages)
    try:
        while cmd != "finish":
            try:
                run(state, args, cmd)
            except Exception as exc:
                print(
                    type(exc).__name__,
                    [
                        (q.name, q.lineno)
                        for q in traceback.extract_tb(exc.__traceback__)
                    ][-9:],
                    flush=True,
                )
                if not args.interactive:
                    raise SystemExit(1) from None
            cmd = input("time> ").strip() if args.interactive else next(stages)
    finally:
        state.clear()


if __name__ == "__main__":
    main()
