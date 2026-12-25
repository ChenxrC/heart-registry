"""Held-out 45/57/69 study. Only explicit deidentified thumbnails and QC may be written."""

import argparse
import getpass
import hashlib
import importlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
from rca_e_dtw import _definitions, _IMPORTS


def program(args, *, replay=False):
    tools = Path(__file__).resolve().parent
    probes = tools.parent / "experiments/heart_mesh_dynamic/probes"
    motion = tools.parent / "ctdr_pipeline/heart_mesh_motion"
    train = json.loads(
        (args.artifacts / "rca_server_screen_02/inventory.json").read_bytes()
    )["available"]
    if len(set(train)) != 63:
        raise ValueError("Selection changed")
    # The background runner also consumes the original three-argument call.
    # Only the explicit G replay client supplies the fourth argument.
    extra = ",True" if replay else ""
    text = "\n".join(
        [
            _IMPORTS,
            (probes / "shade_rca_screen.py")
            .read_text(encoding="utf8")
            .split("def scan_case(")[0],
            (tools / "rca_cycle_headers.py").read_text(encoding="utf8"),
            _definitions(probes / "shade_rca_frames.py", "thumbnail"),
            _definitions(probes / "shade_rca_cine_server.py", "_load"),
            _definitions(
                motion / "xa_background_control.py", "_bg_surface", "_bg_vote"
            ),
            _definitions(motion / "xa_landmark_tracker.py", "_xa_dark_motion"),
            _definitions(motion / "xa_cine_signals.py", "_drift", "motion_summary"),
            _definitions(motion / "xa_phase_compare.py", "visible_motion"),
            _definitions(tools / "xa_cardiac_phase.py", "partial_dtw"),
            (tools / "rca_g_source.py").read_text(encoding="utf8"),
            f"try:\n    run_cli({args.remote_root!r},{set(train)!r},{args.extended!r}{extra})",
            "except Exception as exc:\n    send(dict(error=type(exc).__name__,locations=[(x.name,x.lineno) for x in traceback.extract_tb(exc.__traceback__)][-6:]))",
        ]
    )
    compile(text, "<g>", "exec")
    return text.encode("utf8")


def line(stream):
    raw = stream.readline(64000)
    if not raw:
        raise ValueError("Remote stream closed")
    data = json.loads(raw)
    if isinstance(data, dict) and "error" in data:
        print(data["error"], data["locations"], flush=True)
        raise ValueError("Failed")
    return data


def receive(stream, size, dtype, shape):
    length = size * np.dtype(dtype).itemsize
    block = stream.read(length)
    if len(block) < length:
        pos = block.rfind(b'{"error":')
        if pos != -1:
            message = json.loads(block[pos:])
            if set(message) == {"error", "locations"}:
                print(message["error"], message["locations"], flush=True)
        raise ValueError("Incomplete stream")
    if stream.read(32) != hashlib.sha256(block).digest():
        raise ValueError("Bad checksum")
    return np.frombuffer(block, dtype).reshape(shape)


def request(s, cmd, ids=()):
    s["inp"].write((json.dumps(dict(cmd=cmd, ids=ids)) + "\n").encode("utf8"))
    s["inp"].flush()


def step(s, raw):
    cmd, *values = raw.split()
    ids = [int(k) for k in values]
    if s.get("evaluated") and cmd not in {
        "qc",
        "fit",
        "publish",
        "bones",
        "position",
        "pose_report",
        "landmarks",
        "tree",
        "branch",
        "branch_report",
        "joint_check",
        "local_check",
        "local_report",
        "local_control",
    }:
        raise ValueError("Inputs are locked once evaluation starts")
    if cmd in {"mip", "ct", "probe", "review", "compare"} and ids:
        raise ValueError("This command does not take XA series")
    shots = s["meta"]["xa"]
    if any(str(k) not in shots for k in ids) or len(set(ids)) != len(ids):
        raise ValueError("Unknown series")
    stream = s["stream"]
    if (
        cmd in {"local_check", "local_report", "local_control"}
        and s["bone_args"].tree_study
    ):
        if ids or "joint_forks" not in s or not s.get("pose_run"):
            raise ValueError("First complete the blocked joint study")
        import rca_g_local_run

        importlib.reload(rca_g_local_run).run(s, cmd)
    elif (
        cmd in {"tree", "branch", "branch_report", "joint_check"}
        and s.get("pose_run")
        and s["bone_args"].tree_study
    ):
        if ids:
            raise ValueError("Expected fixed G series")
        import rca_g_tree_run

        if cmd in {"branch", "joint_check"}:
            for stage in ("local_main", "local_controls", "local_cache"):
                s.pop(stage, None)
        importlib.reload(rca_g_tree_run).run(s, cmd)
    elif (
        cmd in {"controls", "reproject", "review_inputs"}
        and s.get("pose_run")
        and s["bone_args"].review
    ):
        import rca_g_manual_run as manual

        importlib.reload(manual).run(s, cmd)
    elif cmd in {"bones", "position", "pose_report", "landmarks"} and s.get("pose_run"):
        import rca_g_pose

        importlib.reload(rca_g_pose).run(s, cmd, ids)
    elif cmd == "previews":
        ids = ids or sorted(map(int, shots))
        for a in range(0, len(ids), 16):
            part = ids[a : a + 16]
            request(s, cmd, part)
            data = receive(stream, len(part) * 240**2, np.uint8, (-1, 240, 240))
            for k, arr in zip(part, data, strict=True):
                f = shots[str(k)]["anchor"]
                Image.fromarray(arr).save(s["out"] / f"G_S{k}_F{f}.png")
        print("Processed candidate previews", len(ids), flush=True)
    elif (
        cmd == "review_geometry"
        and ids == [2, 3]
        and s.get("pose_run")
        and s["extended"]
    ):
        request(s, cmd, ids)
        for k, cam in zip(ids, line(stream), strict=True):
            f = shots[str(k)]["anchor"]
            with Image.open(s["preview_source"] / f"G_S{k}_F{f}.png") as img:
                if (
                    shots[str(k)]["hw"] != [512, 512]
                    or img.mode != "L"
                    or img.size != (240, 240)
                    or hashlib.sha256(img.tobytes()).hexdigest()
                    != cam.pop("template_digest")
                ):
                    raise ValueError("Wrong G reference geometry")
            s["cams"][k] = cam
    elif cmd == "xa" and s["extended"] and 1 <= len(ids) <= 4:
        request(s, cmd, ids)
        cams = line(stream)
        counts = [shots[str(k)]["n"] for k in ids]
        frames = receive(stream, sum(counts) * 240**2, np.uint8, (-1, 240, 240))
        for k, cap, seq in zip(
            ids, cams, np.split(frames, np.cumsum(counts)[:-1]), strict=True
        ):
            f = shots[str(k)]["anchor"]
            with Image.open(
                s.get("preview_source", s["out"]) / f"G_S{k}_F{f}.png"
            ) as im:
                if not np.array_equal(np.asarray(im), seq[f - 1]):
                    raise ValueError("Wrong template")
            s["frames"][k] = seq
            s["cams"][k] = cap
        print("Frame stacks verified", counts, flush=True)
    elif cmd == "align" and 2 <= len(ids) <= 4:
        request(s, cmd, ids)
        result = line(stream)
        for k, v in zip(ids, result["views"], strict=True):
            s["timing"][k] = v
        for pair in result["pairs"]:
            a, b = [ids[j] for j in pair["index"]]
            s["matches"][a, b] = pair
        print(
            "XA signals",
            result["views"],
            "DTW",
            [(r["n"], len(r["consensus"])) for r in result["pairs"]],
            flush=True,
        )
    elif cmd == "ct" and s["extended"]:
        request(s, cmd)
        shape = (3, *s["meta"]["crop"])
        a = receive(stream, int(np.prod(shape)), "<i2", shape)
        s["vol"] = dict(zip((45, 57, 69), a))
        s["pitch"] = np.asarray(s["meta"]["pitch"])
        print("Three cardiac windows verified", a.shape, flush=True)
    elif cmd in (
        "process",
        "mip",
        "probe",
        "fit",
        "publish",
        "qc",
        "review",
        "compare",
    ):
        import rca_g_study

        importlib.reload(rca_g_study).run(s, cmd, ids)
    else:
        raise ValueError("Wrong stage")


def main():
    import paramiko

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts", type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extended", action="store_true")
    p.add_argument(
        "--pose-run",
        action="store_true",
        help="Reuse G reference thumbnails, keeping trajectory and pose in memory",
    )
    p.add_argument(
        "--review",
        type=Path,
        help="Local G manual JSON, evaluate selected XA geometry only",
    )
    p.add_argument(
        "--review-study",
        action="store_true",
        help="Interactive sensitivity and projection checks after the primary review",
    )
    p.add_argument(
        "--tree-study",
        action="store_true",
        help="Extend the manual study with CTA-only branches and joint held-pair checks",
    )
    args = p.parse_args()
    if args.tree_study:
        args.review_study = True
    if args.review_study and not args.review:
        p.error("Provide --review for sensitivity tests")
    if args.review is not None and not (args.pose_run and args.extended):
        p.error("Manual review requires --pose-run --extended")
    if (
        args.out.resolve().parent != args.artifacts.resolve()
        or (args.out.exists() and any(args.out.iterdir()))
        or args.out.is_symlink()
        or not args.out.name.startswith("rca_g_")
    ):
        raise ValueError("Fresh research folder required")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    code = program(args, replay=args.tree_study)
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
        ssh.get_transport().set_keepalive(30)
        inp, stream, err = ssh.exec_command(
            "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -u -c 'import sys;exec(sys.stdin.buffer.read("
            + str(len(code))
            + "))'",
            timeout=900,
        )
        inp.write(code)
        inp.flush()
        print("Checking the validation partition, headers only.", flush=True)
        data = line(stream)
        if data["phases"] != [45, 57, 69]:
            raise ValueError("Wrong validation set")
        print(data, flush=True)
        args.out.mkdir(exist_ok=True)
        s = dict(
            meta=data,
            extended=args.extended,
            out=args.out.resolve(),
            artifacts=args.artifacts.resolve(),
            inp=inp,
            stream=stream,
            frames={},
            cams={},
            timing={},
            matches={},
            tracks={},
            scores={},
            tracking={},
            bone_args=args,
            pose_run=args.pose_run,
        )
        try:
            cmd = "previews"
            if args.pose_run:
                if not args.extended:
                    raise ValueError("Pose study requires motion input")
                s["preview_source"] = s["artifacts"] / "rca_g_01"
                cmd = "ct"
                if args.review is not None:
                    step(s, "review_geometry 2 3")
                    step(s, "landmarks")
                    cmd = "controls" if args.review_study else "finish"
            while cmd != "finish":
                try:
                    step(s, cmd)
                except Exception as exc:
                    print(
                        type(exc).__name__,
                        [
                            (x.name, x.lineno)
                            for x in traceback.extract_tb(exc.__traceback__)
                        ][-7:],
                        flush=True,
                    )
                cmd = input("G> ").strip()
            request(s, "finish")
            inp.channel.shutdown_write()
            print("Source closed", stream.channel.recv_exit_status(), flush=True)
        finally:
            s.clear()


if __name__ == "__main__":
    main()
