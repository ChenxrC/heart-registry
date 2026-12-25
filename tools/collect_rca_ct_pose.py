"""Check A/B pairing and optional CT projection scores in server memory only."""
import argparse
import json
from pathlib import Path

if __package__:
    from .collect_rca_cine_signals import digest, request, execute_known_host
else:
    from collect_rca_cine_signals import digest, request, execute_known_host


def ct_code(plan, remote_root, project=False):
    repo = Path(__file__).resolve().parents[1]
    probes = repo/"experiments/heart_mesh_dynamic/probes"
    src = repo/"ctdr_pipeline/heart_mesh_motion"
    parts = {}
    names = ["shade_rca_cine_server", "shade_rca_ct_link"]
    if project:
        names += ["xa_ct_project", "xa_ct_joint", "xa_background_wide", "xa_repeat_pose",
                  "xa_phase_compare", "xa_pose", "shade_rca_ct_grid", "shade_rca_ct_server"]
    for name in names:
        p = (probes if name.startswith("shade_") else src)/(name+".py")
        part = p.read_text(encoding="utf8")
        if name == "shade_rca_cine_server":
            part = part[:part.index("def collect_cines(")]
        if name == "xa_phase_compare":
            part = part[part.index("def _project_pair("):part.index("def _metrics(")]
        parts[name] = part
    selected = {}
    for key, g in plan.items():
        runs = {s:{k:v for k,v in r.items() if project or k != "points"} for s,r in g["runs"].items()}
        selected[key] = dict(label=g["label"], study=g["study"], order=g["order"], runs=runs,
                             ct_slices={"A":331,"B":317}[g["label"]])
    code = "\n".join(parts.values()) + f"\nplan={selected!r}\nroot={remote_root!r}\nproject={project!r}\n"
    code += """
def ct_groups():
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    result = {}
    for folder in Path(root).iterdir():
        prefix = re.match(r"^[0-9]+", folder.name)
        if not prefix or folder.is_symlink() or not folder.is_dir():
            continue
        g = plan.get(_key("registry-research-v1:"+prefix[0]))
        if not g:
            continue
        label = g["label"]
        if label in result:
            raise ValueError("Repeated group")
        paths = _locate(folder, g)
        status, files = link_ct(folder, g, paths)
        result[label] = dict(eligible=bool(status["eligible"]), status=status["status"])
        if project and status["eligible"]:
            result[label]["projection"] = ct_experiment(files, paths, g)
    return result

try:
    print(json.dumps(ct_groups(), separators=(",",":"), allow_nan=False))
except Exception as e:
    import traceback
    print(json.dumps({"error":type(e).__name__, "location":[(f.name,f.lineno) for f in traceback.extract_tb(e.__traceback__)]}))
"""
    compile(code, "<ct>", "exec")
    return code, {name:digest(part.encode("utf8")) for name,part in parts.items()}


def run(root, host, user, remote_root, summary, project=False):
    if summary.exists() or summary.resolve().parent != root.resolve() or summary.suffix != ".json":
        raise ValueError("Expected a new summary in the research directory")
    plan, source = request(root)
    code, hashes = ct_code(plan, remote_root, project)
    data = execute_known_host(host, user, code)
    if set(data) != {"A", "B"}:
        raise ValueError("Missing groups")
    for label, group in data.items():
        if bool(group["eligible"] and project) != ("projection" in group):
            raise ValueError("Inconsistent projection status")
        print(label, group["status"], "projection" in group)
    result = dict(schema="xa-ct-pose-summary-v1", parent_sha256=source,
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
    parser.add_argument("--project", action="store_true")
    run(**vars(parser.parse_args()))
