"""Read only selected, existing training XA cines. Cropped previews only."""
import argparse
import base64
import json
from pathlib import Path
import re


def make_selection(root, specs):
    source = root / "rca_server_screen_02"
    keys = sorted(json.loads((source/"inventory.json").read_bytes())["available"])
    if len(set(keys)) != 63 or len(keys) != 63:
        raise ValueError("Inventory mismatch")
    cases = [c for p in source.glob("headers_*.json") for c in json.loads(p.read_bytes())["cases"]]
    selected, names = {}, {}
    for spec in specs:
        if not re.fullmatch(r"[A-Z][1-9][0-9]?:[0-9]+(,[0-9]+){0,3}", spec):
            raise ValueError("Specify alias, training ordinal and series")
        lab, (rank, numbers) = spec[0], spec[1:].split(":")
        token = keys[int(rank)-1]
        case, = [c for c in cases if c["case_key"] == token]
        study, = case["xa_studies"]
        if token in selected:
            raise ValueError("Repeated candidate")
        wanted = {}
        for number in map(int, numbers.split(",")):
            v, = [r for r in study["runs"] if r["series"] == number and not r["flags"]]
            if not 8 <= v["frames"] <= 300 or v["header_hint"] == "LCA":
                raise ValueError("Unsupported clip")
            name = f"{lab}_S{number}"
            if name in names.values() or v["run_key"] in names:
                raise ValueError("Duplicate name")
            wanted[v["run_key"]] = study["study_key"]
            names[v["run_key"]] = name
        selected[token] = wanted
    if not 1 <= len(selected) <= 3 or not 1 <= len(names) <= 8:
        raise ValueError("Shortlist out of bounds")
    return selected, names


def preview_request(path, selected, ratio):
    if not .25 <= ratio <= .8:
        raise ValueError("Check frame ratio")
    base = Path(__file__).resolve().parents[1]/"experiments/heart_mesh_dynamic/probes"
    screen = (base/"shade_rca_screen.py").read_text(encoding="utf8").split("def scan_case(")[0]
    frames = (base/"shade_rca_frames.py").read_text(encoding="utf8")
    code = screen+"\n"+frames+f"\nroot=Path({path!r})\nreq={dict(cases=selected,ratios=[ratio])!r}\n"
    code += """
try:
    bundle = render_requested(root, req)
    data = {k: v["frames"][0] for k,v in bundle["images"].items() if len(v["frames"]) == 1}
    print(json.dumps(data, separators=(",",":")))
except Exception:
    print("{}")
"""
    compile(code, "<candidate>", "exec")
    return code


def run(root, host, user, remote_root, dest, specs, ratio):
    from collect_rca_bone_preview import _check_png
    from getpass import getpass
    import paramiko
    if (dest.exists() or dest.resolve().parent != root.resolve()
            or not re.fullmatch(r"rca_cta_views_[0-9]+", dest.name)):
        raise ValueError("Expected a new research directory")
    selected, names = make_selection(root, specs)
    code = preview_request(remote_root, selected, ratio)
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home()/".ssh"/"known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(host, username=user, password=getpass("SSH password: "), allow_agent=False,
                    look_for_keys=False, timeout=12, auth_timeout=15)
        print("Checking the candidate XA previews.", flush=True)
        stdin, stdout, _ = ssh.exec_command("OPENBLAS_NUM_THREADS=1 python3 -B -", timeout=180)
        stdin.write(code.encode("utf8"))
        stdin.channel.shutdown_write()
        raw = stdout.read(655360)
        if not raw or len(raw) >= 655360 or stdout.channel.recv_exit_status():
            raise ValueError("Missing or oversized result")
        data = json.loads(raw)
    if not data or not set(data).issubset(names):
        raise ValueError("Unexpected response")
    for frame in data.values():
        if set(frame) != {"png", "index"} or type(frame["index"]) is not int or not 0 <= frame["index"] < 300:
            raise ValueError("Invalid frame")
        _check_png(frame["png"])
    dest.mkdir()
    for token, frame in data.items():
        file = dest / (names[token] + "_F" + str(frame["index"]+1) + ".png")
        with file.open("xb") as f:
            f.write(base64.b64decode(frame["png"], validate=True))
    print(len(data), "validated cropped XA previews of", len(names), "requested")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("dest", type=Path)
    parser.add_argument("specs", nargs="+")
    parser.add_argument("--ratio", default=.6, type=float)
    run(**vars(parser.parse_args()))
