"""Run an in-memory XA comparison on a known SSH host. No cine or track export."""
import ast
import argparse
import getpass
import hashlib
import json
from pathlib import Path
import sys


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def request(root):
    def read(path, expected=None):
        raw = path.read_bytes()
        if expected and digest(raw) != expected:
            raise ValueError("Changed input")
        return json.loads(raw)

    src = root/"rca_dual_result_01"
    check = read(src/"checkpoint.json")["report.json"]
    dual = read(src/"report.json", check)
    base = read(root/"rca_three_view_01/report.json", dual["sha256"]["source"])
    geometry_js = (root/"rca_second_branch_01/geometry.js").read_text(encoding="utf8").strip()
    geometry = json.loads(geometry_js.removeprefix("window.RCA_GEOMETRY=").removesuffix(";"))
    if geometry["source_sha256"] != dual["sha256"]["parent_data"]:
        raise ValueError("Different nominal geometry source")
    records = {g["label"]: g for g in dual["groups"]}
    plan = {}
    for label, batch, reference, controls in [("A", "08", 2, [12, 14, 23]), ("B", "32", 3, [2])]:
        g = records[label]
        case, = [c for c in base["groups"] if g["target_key"] in [r["run_key"] for r in c["views"]]]
        data = read(root/"rca_server_screen_02"/f"headers_{batch}.json")
        study, = [s for c in data["cases"] if c["case_key"] == case["case_key"]
                  for s in c["xa_studies"] if s["study_key"] == case["study_key"]]
        runs = {}
        for p in g["views"]:
            v, = [v for v in case["views"] if v["series"] == p["series"]]
            camera = geometry["groups"][label][v["run_key"]]
            if camera["frame"] != p["frame"] or camera["series"] != p["series"]:
                raise ValueError("Geometry and original frame selection differ")
            runs[str(p["series"])] = dict(key=v["run_key"], angles=v["angles"], n=v["n"], camera=camera,
                                         points=[p["p1"], p["p2"]], frame=p["frame"])
        for s in controls:
            v, = [v for v in study["runs"] if v["series"] == s]
            runs[str(s)] = dict(key=v["run_key"], angles=v["angles_deg"], n=v["frames"])
        split = case["geometry"]["best"]
        keys = [*split["baseline"]["run_keys"], split["holdout_run_key"]]
        order = [geometry["groups"][label][k]["series"] for k in keys]
        plan[case["case_key"]] = dict(label=label, study=case["study_key"], ref=str(reference),
                                      runs=runs, order=order, shift=g["shift_xy"], p1_px=g["before_px"],
                                      frozen_shift_p1_px=g["after_px"])
    return plan, check


def build_code(plan, remote_root, summary=False):
    repo = Path(__file__).resolve().parents[1]
    modules = [repo/"ctdr_pipeline"/"heart_mesh_motion"/(name+".py") for name in
               ("xa_background_control", "xa_landmark_tracker", "xa_cine_signals", "xa_phase_compare",
                "xa_short_tracker", "xa_background_wide")]
    modules.append(repo/"experiments/heart_mesh_dynamic/probes/shade_rca_cine_server.py")
    scripts = {p.name: p.read_bytes() for p in modules}
    src = (repo/"tools/xa_cardiac_phase.py").read_text(encoding="utf8")
    fn, = [f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef) and f.name=="partial_dtw"]
    scripts["partial_dtw"] = ast.get_source_segment(src, fn).encode("utf8")
    code = "\n".join(raw.decode("utf8") for raw in scripts.values())
    code += f"\nplan={plan!r}\nroot={remote_root!r}\nsummary={summary!r}\n"
    code += """
try:
    private = collect_cines(root, plan)
    metrics = {spec["label"]:group_report(private[spec["label"]],spec) for spec in plan.values()}
    del private
    text = json.dumps(metrics, allow_nan=False, separators=(",",":"))
    if summary:
        print(text)
    else:
        print(json.dumps({"completed": True}))
except Exception as e:
    import traceback
    print(json.dumps({"error":type(e).__name__, "location":[(f.name,f.lineno) for f in traceback.extract_tb(e.__traceback__)]}))
"""
    compile(code, "<xa>", "exec")
    return code, {k:digest(v) for k,v in scripts.items()}


def execute_known_host(host, user, code):
    import paramiko

    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home()/".ssh"/"known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        password = getpass.getpass("SSH password: ")
        ssh.connect(host, username=user, password=password, allow_agent=False,
                    look_for_keys=False, timeout=12, auth_timeout=15)
        del password
        print("Connected. Running shortlisted cines in memory.", flush=True)
        stdin, stdout, _ = ssh.exec_command(
            "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -", timeout=300)
        stdin.write(code.encode("utf8"))
        stdin.channel.shutdown_write()
        raw = stdout.read(20000)
        if not raw or len(raw) >= 20000 or stdout.channel.recv_exit_status():
            raise RuntimeError("Remote script did not return measurements")
        data = json.loads(raw)
    if "error" in data:
        print(data["error"], data["location"], file=sys.stderr)
        raise RuntimeError("Remote analysis failed")
    return data


def run(root, host, user, remote_root, dest=None):
    if dest is not None and (dest.exists() or dest.resolve().parent != root.resolve()):
        raise ValueError("Expected a fresh local summary in the research directory")
    plan, source = request(root)
    code, hashes = build_code(plan, remote_root, summary=dest is not None)
    data = execute_known_host(host, user, code)
    if dest is None:
        if data != {"completed": True}:
            raise ValueError("Unexpected completion status")
        print("Remote calculation completed. No measurements returned.")
        return
    if set(data) != {"A", "B"}:
        raise ValueError("Incomplete measurement groups")
    for spec in plan.values():
        lab = spec["label"]
        actual = data[lab]["series"]
        if data[lab]["order"] != spec["order"] or len(actual) != 3:
            raise ValueError("Incomplete cine coverage")
        for s, v in zip(spec["order"], actual):
            r = spec["runs"][str(s)]
            if v["n"] != r["n"]:
                raise ValueError("Frame mismatch")
        print(lab, sum(r["n"] for r in actual), "frames")
    result = dict(schema="xa-motion-summary-v1", parent_sha256=source,
                  code_sha256=hashes, groups=data)
    with dest.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--summary", dest="dest", type=Path,
                        help="Only when an aggregate result export has been authorized")
    run(**vars(parser.parse_args()))
