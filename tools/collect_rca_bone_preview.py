"""Export only the six approved CT projection thumbnails for a local review."""
import argparse
import base64
import getpass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import struct
from PIL import Image

if __package__:
    from .collect_rca_bridge import request as _bridge_request
else:
    from collect_rca_bridge import request as _bridge_request


SERIES = {"A":("1","2","3"), "B":("3","4","5")}
SCHEMA = "xa-bone-preview-v1"
PREFIX = "window.RCA_BONE="
LIMIT = 500000


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def request(root):
    plan, source = _bridge_request(root)
    base = (root/"rca_three_view_01/report.json").read_bytes()
    reference = root/"rca_ct_pose_summary_05.json"
    checks = json.loads((root/"rca_ct_pose_01/checkpoint.json").read_bytes())["files"]
    raw = reference.read_bytes()
    if _sha(base)!=source or _sha(raw)!=checks[reference.name]:
        raise ValueError("Changed calibration inputs")
    prior = json.loads(raw)
    if prior["schema"]!="xa-ct-pose-summary-v1":
        raise ValueError("Different calibration schema")
    result = {}
    for k,g in plan.items():
        lab = g["label"]
        original, = [x for x in json.loads(base)["groups"] if
                     x["case_key"]==k and x["study_key"]==g["study"]]
        keys = {str(v["series"]):v["run_key"] for v in original["views"]}
        if set(keys)!=set(SERIES[lab]) or any(v["crop"]!=[62,62,450,450] for v in original["views"]):
            raise ValueError("Different thumbnail selection")
        p = prior["groups"][lab]
        if not p["eligible"] or p["projection"]["status"]!="completed":
            raise ValueError("Missing CT fit")
        views = {str(v["series"]):v for v in p["projection"]["views"]}
        runs,ref = {},{}
        for s in SERIES[lab]:
            run,v = g["runs"][s],views[s]
            if keys[s]!=run["key"] or type(v["passed"]) is not bool or not math.isfinite(v["held_after"]):
                raise ValueError("Mismatched prior view")
            # Do not transmit review files, coordinates, identities or camera fits.
            runs[s] = {name:run[name] for name in ("key","angles","n")}
            ref[s] = dict(passed=v["passed"],held_after=v["held_after"])
        result[k] = dict(label=lab,study=g["study"],ct_slices=g["ct_slices"],
                         runs=runs,reference=ref)
    return result, prior["code_sha256"]


def preview_code(plan, remote_root, prior_hashes):
    repo = Path(__file__).resolve().parents[1]
    probes = repo/"experiments/heart_mesh_dynamic/probes"
    parts = []
    for name in ("shade_rca_cine_server", "shade_rca_ct_link", "shade_rca_ct_grid",
                 "xa_ct_project","shade_rca_ct_server","shade_rca_bone_preview_server"):
        folder = probes if name.startswith("shade_") else repo/"ctdr_pipeline/heart_mesh_motion"
        part = (folder/(name+".py")).read_text(encoding="utf8")
        if name=="shade_rca_cine_server":
            part = part[:part.index("def collect_cines(")]
        if name!="shade_rca_bone_preview_server" and _sha(part.encode("utf8"))!=prior_hashes[name]:
            raise ValueError("CT implementation differs from the frozen fit")
        if name=="shade_rca_ct_server":
            part = part[part.index("def _ct_camera("):part.index("def ct_experiment(")]
        parts.append(part)
    code = "\n".join(parts)+f"\nplan={plan!r}\nroot={str(remote_root)!r}\n"
    code += """
try:
    reply = bone_previews(root,plan)
    print(json.dumps(reply,separators=(",",":"),allow_nan=False))
except Exception:
    print("{}")
"""
    compile(code,"<approved-projections>","exec")
    return code


def _fetch(host,user,code):
    import paramiko
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home()/".ssh"/"known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        password = getpass.getpass("SSH password: ")
        try:
            ssh.connect(host,username=user,password=password,allow_agent=False,
                        look_for_keys=False,timeout=12,auth_timeout=15)
        finally:
            del password
        print("Connected. Reproducing six CT projection candidates in memory.",flush=True)
        stdin,stdout,_ = ssh.exec_command(
            "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -",
            timeout=300)
        stdin.write(code.encode("utf8"))
        stdin.channel.shutdown_write()
        raw = stdout.read(LIMIT)
        if not raw or len(raw)>=LIMIT or stdout.channel.recv_exit_status():
            raise RuntimeError("Missing or oversized result")
    return json.loads(raw)


def _check_png(encoded):
    if type(encoded) is not str or not 80<=len(encoded)<80000:
        raise ValueError("Unexpected preview size")
    raw = base64.b64decode(encoded,validate=True)
    if (raw[:8]!=b"\x89PNG\r\n\x1a\n" or raw[8:16]!=b"\x00\x00\x00\rIHDR" or
            raw[16:29]!=struct.pack(">IIBBBBB",240,240,8,0,0,0,0)):
        raise ValueError("Expected 240 square grayscale PNG")
    # Require a plain raster only. Reject ancillary chunks and trailing bytes.
    pos = 33
    while raw[pos+4:pos+8]==b"IDAT":
        pos += 12 + int.from_bytes(raw[pos:pos+4],"big")
    if pos==33 or raw[pos:]!=b"\x00\x00\x00\x00IEND\xaeB\x60\x82":
        raise ValueError("Unexpected PNG payload")
    with Image.open(BytesIO(raw)) as img:
        img.verify()
    with Image.open(BytesIO(raw)) as img:
        img.load()
        if img.info or img.getextrema()[0]==img.getextrema()[1]:
            raise ValueError("Unexpected metadata or blank image")


def validate(data):
    if (not isinstance(data,dict) or set(data)!={"schema","groups"} or
            data["schema"]!=SCHEMA or set(data["groups"])!=set(SERIES)):
        raise ValueError("Invalid result or fit not reproduced")
    for lab,series in SERIES.items():
        items = data["groups"][lab]
        if not isinstance(items,dict) or set(items)!=set(series):
            raise ValueError("Invalid series")
        for s in series:
            _check_png(items[s])


def _serialize(data,suffix):
    validate(data)
    text = json.dumps(data,separators=(",",":"),allow_nan=False)
    if suffix==".js":
        return PREFIX+text+";"
    if suffix==".json":
        return text
    raise ValueError("Unexpected bundle extension")


def read_bundle(path):
    """Validate the exact stored syntax without evaluating any JavaScript."""
    path = Path(path)
    if not 0<path.stat().st_size<LIMIT:
        raise ValueError("Invalid bundle size")
    text = path.read_text(encoding="ascii")
    if path.suffix==".js":
        if not text.startswith(PREFIX) or not text.endswith(";"):
            raise ValueError("Invalid script envelope")
        data = json.loads(text[len(PREFIX):-1])
    else:
        data = json.loads(text)
    if text!=_serialize(data,path.suffix):
        raise ValueError("Unexpected serialization")
    return data


def run(root,host,user,remote_root,summary):
    if (summary.exists() or summary.is_symlink() or summary.resolve().parent!=root.resolve()
            or summary.suffix not in (".js",".json")):
        raise ValueError("Expected a new bundle inside the research directory")
    plan,hashes = request(root)
    code = preview_code(plan,remote_root,hashes)
    data = _fetch(host,user,code)
    text = _serialize(data,summary.suffix)
    with summary.open("x",encoding="ascii") as f:
        f.write(text)
    if read_bundle(summary)!=data:
        raise ValueError("Verification failed")
    print("Verified six 240 x 240 CT preview projections. SHA256",_sha(text.encode("ascii")))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--summary",type=Path,required=True)
    try:
        run(**vars(parser.parse_args()))
    except Exception as exc:
        raise SystemExit("No verified preview bundle: "+type(exc).__name__) from None
