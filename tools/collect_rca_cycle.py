"""Compute aggregate-only cardiac coverage using DICOM headers on the source host."""

import argparse
import json
from pathlib import Path

if __package__:
    from experiments.heart_mesh_dynamic.probes.shade_rca_screen import case_key
    from tools.rca_cycle_audit import extra


def survey(remote_root, allowed):
    import logging
    import warnings
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    folders = [
        p for p in Path(remote_root).iterdir() if p.is_dir() and not p.is_symlink()
    ]
    totals = Counter()
    timing = Counter()
    markers = Counter()
    quality = Counter()

    def one(p):
        try:
            return extra(p, case_key(p) in allowed)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, x in enumerate(pool.map(one, folders), 1):
            totals["folders"] += 1
            if x is None:
                totals["failed"] += 1
                continue
            quality.update(x["extra"])
            if x["marker"]:
                markers[x["marker"]] += 1
            for k in (
                "read",
                "errors",
                "other_dicom",
                "timed_series",
                "incomplete_timed",
                "linked_timed",
                "linked_incomplete_timed",
                "ct_series",
                "linked_series",
                "unlinked_multiphase",
                "unlinked_wide",
                "unlinked_full",
                "ecg_object",
                "multiframe_ct",
                "repeated_untimed",
                "unscaled_delay",
                "incomplete",
                "skipped",
                "duplicate_ct",
            ):
                totals[k] += int(x[k])
            totals["ct_folders"] += int(x["ct_series"] > 0)
            totals["linked_folders"] += int(x["linked_series"] > 0)
            totals["xa_folders"] += int(x["xa_runs"] > 0)
            totals["ecg_hint_folders"] += int(bool(x["xa_ecg"]))
            for flag in x["xa_ecg"]:
                totals["xa_" + flag] += 1
            if x["best"]:
                a = x["best"]
                totals["linked_multi"] += 1
                for k in ("wide", "full", "thin"):
                    totals["linked_multi_" + k] += int(a[k])
                totals["wide_with_ecg_hint"] += int(a["wide"] and bool(x["xa_ecg"]))
                totals["full_thin"] += int(
                    any(q["full"] and q["thin"] for q in x["candidates"])
                )
                timing[(a["n"], a["span_pct"], a["max_gap_pct"], a["source"])] += 1
            if i % 20 == 0:
                print(json.dumps({"processed": i}), flush=True)
    return dict(
        totals=dict(totals),
        quality=dict(quality),
        cases=[
            dict(
                span=s,
                phases=p,
                training=t,
                three_angles=v,
                rca_header=h,
                cardiac=c,
                count=n,
            )
            for (s, p, t, v, h, c), n in sorted(markers.items())
        ],
        coverage=[
            dict(phases=n, span=s, gap=g, source=k, count=v)
            for (n, s, g, k), v in sorted(timing.items())
        ],
    )


def payload(remote_root, allowed):
    import inspect

    helpers = (
        Path(__file__).with_name("rca_cycle_headers.py").read_text(encoding="utf8")
    )
    screen = (
        Path(__file__).resolve().parents[1]
        / "experiments/heart_mesh_dynamic/probes/shade_rca_screen.py"
    )
    pre = screen.read_text(encoding="utf8").split("def scan_case(")[0]
    audit = Path(__file__).with_name("rca_cycle_audit.py").read_text(encoding="utf8")
    code = "\n".join(
        (
            pre,
            helpers,
            audit,
            inspect.getsource(survey),
            f"print(json.dumps(survey({remote_root!r},{set(allowed)!r}),allow_nan=False),flush=True)",
        )
    )
    compile(code, "<cycle survey>", "exec")
    return code


def execute(args):
    import getpass

    import paramiko

    inv = json.loads(
        (args.artifacts / "rca_server_screen_02/inventory.json").read_bytes()
    )["available"]
    code = payload(args.remote_root, inv)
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
        stdin, stdout, _ = ssh.exec_command(
            "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -", timeout=900
        )
        stdin.write(code.encode("utf8"))
        stdin.channel.shutdown_write()
        result = None
        for line in stdout:
            row = json.loads(line)
            if set(row) == {"processed"}:
                print("Reviewed folder count", int(row["processed"]), flush=True)
            elif set(row) == {"totals", "coverage", "quality", "cases"}:
                result = row
            else:
                raise ValueError("Unexpected summary")
        if result is None or stdout.channel.recv_exit_status():
            raise RuntimeError("Incomplete survey")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts", type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root")
    args = p.parse_args()
    print(json.dumps(execute(args), allow_nan=False), flush=True)
