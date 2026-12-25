"""Run in-memory CT background checks on selected intermediate XA angles."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .collect_rca_cine_signals import digest, execute_known_host
else:
    from collect_rca_cine_signals import digest, execute_known_host


SERIES = {"A":(2,6,8,9,5,1,3,12,14,23), "B":(4,6,3,5)}


def request(root):
    # Read no previews or annotations. Select the study using the frozen
    # three-view acquisition screening report and its header inventory.
    base = root/"rca_three_view_01"
    raw = (base/"report.json").read_bytes()
    source = digest(raw)
    if json.loads((base/"checkpoint.json").read_bytes())["report.json"] != source:
        raise ValueError("Changed screening report")
    groups = json.loads(raw)["groups"]
    plan = {}
    for label,batch,count in [("A","08",331),("B","32",317)]:
        data = json.loads((root/"rca_server_screen_02"/f"headers_{batch}.json").read_bytes())
        selected,study = next_unique([(g,s) for g in groups for c in data["cases"]
            if c["case_key"] == g["case_key"] for s in c["xa_studies"] if s["study_key"] == g["study_key"]])
        runs = {}
        for series in SERIES[label]:
            v = next_unique([r for r in study["runs"] if r["series"] == series])
            if (v["flags"] or not 8 <= v["frames"] <= 150 or len(v["angles_deg"]) != 2
                    or not all(-180 <= angle <= 180 for angle in v["angles_deg"])):
                raise ValueError("Unexpected bridge acquisition")
            runs[str(series)] = dict(key=v["run_key"], n=v["frames"], angles=v["angles_deg"])
        anchor = next_unique([v for v in selected["views"] if v["series"] == SERIES[label][0]])
        if anchor["run_key"] != runs[str(anchor["series"])]["key"]:
            raise ValueError("Different reference run")
        plan[selected["case_key"]] = dict(label=label, study=selected["study_key"],
                                          ct_slices=count, runs=runs)
    if len(plan) != 2:
        raise ValueError("Expected two separate study groups")
    return plan,source


def next_unique(rows):
    if len(rows) != 1:
        raise ValueError("Ambiguous or missing shortlist entry")
    return rows[0]


def bridge_code(plan,remote_root):
    repo = Path(__file__).resolve().parents[1]
    probes = repo/"experiments/heart_mesh_dynamic/probes"
    parts = {}
    for name in ("shade_rca_cine_server","shade_rca_ct_link","shade_rca_ct_grid",
                 "xa_ct_project","xa_bone_landmarks","shade_rca_ct_server","shade_rca_bridge_server"):
        folder = probes if name.startswith("shade_") else repo/"ctdr_pipeline/heart_mesh_motion"
        part = (folder/(name+".py")).read_text(encoding="utf8")
        if name == "shade_rca_cine_server":
            part = part[:part.index("def collect_cines(")]
        if name == "shade_rca_ct_server":
            part = part[part.index("def _ct_camera("):part.index("def ct_experiment(")]
        parts[name] = part
    code = "\n".join(parts.values()) + f"\nplan={plan!r}\nroot={remote_root!r}\n"
    code += """
try:
    print(json.dumps(bridge_groups(root,plan),separators=(",",":"),allow_nan=False))
except Exception:
    print(json.dumps({k:{"status":"group_read_failed"} for k in ("A","B")}))
"""
    compile(code,"<bridge>","exec")
    return code,{name:digest(part.encode("utf8")) for name,part in parts.items()}


def validate(data):
    if set(data) != set(SERIES):
        raise ValueError("Missing study")
    for label,g in data.items():
        if g.get("status") in {"missing_xa","pairing_rejected","ct_grid_rejected",
                                "missing_or_ambiguous_group","group_read_failed"} and len(g)==1:
            continue
        if set(g) != {"status","views"} or g["status"] != "completed":
            raise ValueError("Unexpected group result")
        if tuple(row["series"] for row in g["views"]) != SERIES[label]:
            raise ValueError("Different views")
        for row in g["views"]:
            if set(row)=={"series","status"} and row["status"] in {
                    "missing_xa","invalid_camera","invalid_cine","unsupported_sod","projection_failed"}:
                continue
            numbers = {"held_before","held_after","split_lateral_mm","split_axial_mm"}
            marks = row.get("landmarks", {})
            if (set(marks) != set("corners candidates temporal verified fit held fit_quadrants held_quadrants inliers shift_px held_before_px held_after_px held_p90_px supported passed status".split())
                    or marks.get("status") not in {"insufficient_fit","unstable_fit","insufficient_holdout",
                                                    "inconsistent_holdout","no_clear_gain","shift_supported"}
                    or any(x is not None and (type(x) not in (int,float,bool) or not math.isfinite(x))
                           for k,x in marks.items() if k!="status")):
                raise ValueError("Unexpected landmark result")
            if (set(row) != numbers|{"series","status","passed","boundary","landmarks"}
                    or row["status"] != "completed" or type(row["passed"]) is not bool
                    or type(row["boundary"]) is not bool
                    or not all(type(row[k]) in (float,int) and math.isfinite(row[k]) for k in numbers)):
                raise ValueError("Unexpected view result")


def run(root,host,user,remote_root,summary):
    if summary.exists() or summary.resolve().parent != root.resolve() or summary.suffix != ".json":
        raise ValueError("Expected a fresh result in the local research directory")
    plan,source = request(root)
    code,hashes = bridge_code(plan,remote_root)
    data = execute_known_host(host,user,code)
    validate(data)
    for lab,g in data.items():
        print(lab,g["status"],sum(row.get("passed",False) for row in g.get("views",[])))
    with summary.open("x",encoding="utf8") as f:
        json.dump(dict(schema="xa-bridge-summary-v1",parent_sha256=source,
                       code_sha256=hashes,groups=data),f,allow_nan=False,indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--summary",type=Path,required=True)
    run(**vars(parser.parse_args()))
