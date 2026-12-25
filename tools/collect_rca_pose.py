"""Read the verified A/B shortlist remotely. Return aggregate calibration checks only."""
import argparse
import json
from pathlib import Path

if __package__:
    from .collect_rca_cine_signals import digest, request, execute_known_host
else:
    from collect_rca_cine_signals import digest, request, execute_known_host


def pose_code(plan, remote_root):
    repo = Path(__file__).resolve().parents[1]
    src = repo/"ctdr_pipeline/heart_mesh_motion"
    probes = repo/"experiments/heart_mesh_dynamic/probes"
    parts = {}
    for name in ["xa_background_wide", "xa_repeat_pose", "xa_static_pairs", "xa_patch_pairs", "xa_phase_compare", "xa_pose",
                 "xa_epipolar_probe", "shade_rca_cine_server", "shade_rca_pose_server"]:
        p = (probes if name.startswith("shade_") else src)/(name+".py")
        part = p.read_text(encoding="utf8")
        if name == "shade_rca_cine_server":
            part = part[:part.index("def collect_cines(")]
        if name == "xa_phase_compare":
            part = part[part.index("def _project_pair("):part.index("def _metrics(")]
        parts[name] = part
    selected = {k:{f:v[f] for f in ("label","study","runs","ref","order")} for k,v in plan.items()}
    code = "\n".join(parts.values()) + f"\nplan={selected!r}\nroot={remote_root!r}\n"
    code += """
try:
    print(json.dumps(collect_pose(root, plan), separators=(",",":"), allow_nan=False))
except Exception as e:
    import traceback
    print(json.dumps({"error":type(e).__name__, "location":[(f.name,f.lineno) for f in traceback.extract_tb(e.__traceback__)]}))
"""
    compile(code, "<pose>", "exec")
    return code, {name:digest(part.encode("utf8")) for name,part in parts.items()}


def run(root, host, user, remote_root, summary):
    if summary.exists() or summary.resolve().parent != root.resolve() or summary.suffix != ".json":
        raise ValueError("Expected a new summary in the research directory")
    plan, source = request(root)
    code, hashes = pose_code(plan, remote_root)
    data = execute_known_host(host, user, code)
    if set(data) != {"A", "B"}:
        raise ValueError("Missing groups")
    for g in plan.values():
        group = data[g["label"]]
        if (group["order"] != g["order"] or len(group["matches"]) != 3 or
                abs(group["original"][0]["error_px"] - g["p1_px"]) > 1e-5):
            raise ValueError("Original projection did not reproduce")
        print(g["label"], group["fit"]["status"], group["patch_fit"]["status"], group["repeat"]["accepted_pairs"])
    result = dict(schema="xa-pose-summary-v1", parent_sha256=source,
                  code_sha256=hashes, groups=data)
    with summary.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--summary", type=Path, required=True)
    run(**vars(parser.parse_args()))
