"""E only: offline, in-memory CTA window with aggregate E/F camera checks.
No CT volumes, masks, grid origins or 3-D points are serialized to disk.
"""
from pathlib import Path
import argparse
import getpass
import hashlib
import json
import os
import sys
import numpy as np


def display_offsets(center, extend=False):
    """The two authorized display requests are disjoint. Never resend the central nine."""
    if type(extend) is not bool or type(center) is not int:
        raise ValueError("Invalid display selection")
    radius=30 if extend else 4
    if not radius<=center<192-radius:
        raise ValueError("Outside the verified cardiac crop")
    return tuple(k for k in range(-radius,radius+1) if not extend or abs(k)>4)


def validated_selection(root, plan):
    from collections import defaultdict
    import logging
    import warnings
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    tags = """PatientName PatientBirthDate Modality StudyInstanceUID SeriesInstanceUID SOPInstanceUID
    SliceThickness ImagePositionPatient ImageOrientationPatient PixelSpacing NominalPercentageOfCardiacPhase
    SeriesNumber Rows Columns PositionerPrimaryAngle PositionerSecondaryAngle NumberOfFrames
    DistanceSourceToDetector DistanceSourceToPatient ImagerPixelSpacing FrameTime
    BurnedInAnnotation RecognizableVisualFeatures FrameOfReferenceUID""".split()
    result, ct, xa_files = {}, {}, {}
    for folder in Path(root).iterdir():
        if folder.is_symlink() or not folder.is_dir() or case_key(folder) not in plan:
            continue
        label, study, shots = plan[case_key(folder)]
        if label in result:
            raise ValueError("Ambiguous")
        found, identities, stacks = {}, set(), defaultdict(list)
        for base, _, names in os.walk(folder, followlinks=False):
            for n in names:
                path = Path(base)/n
                if path.is_symlink() or n.upper()=="DICOMDIR" or path.suffix.lower() not in (".dcm",".dicom",".ima",""):
                    continue
                h = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
                if h.get("Modality") == "XA" and key("xa-study:"+str(h.StudyInstanceUID)) == study:
                    identities.add(_link_fields(h))
                    s = int(h.SeriesNumber)
                    if s not in shots:
                        continue
                    if key("xa:"+str(h.SOPInstanceUID)) != shots[s] or s in found:
                        raise ValueError("Wrong series")
                    if label=="E":
                        xa_files[s]=path
                    found[s] = dict(hw=[int(h.Rows),int(h.Columns)], n=int(h.NumberOfFrames),
                                    sid=float(h.DistanceSourceToDetector), sod=float(h.DistanceSourceToPatient),
                                    pitch=list(map(float,h.ImagerPixelSpacing)), dt=float(h.FrameTime),
                                    angles=[float(h.PositionerPrimaryAngle),float(h.PositionerSecondaryAngle)])
                if (label == "E" and h.get("Modality")=="CT" and float(h.get("SliceThickness") or 0)==.625
                    and h.get("NominalPercentageOfCardiacPhase") is not None):
                    stacks[h.SeriesInstanceUID].append((path,h))
        if set(found)!=set(shots) or None in identities or len(identities)!=1:
            raise ValueError("Unverified XA")
        result[label] = found
        if label != "E":
            continue
        stack, = [rows for rows in stacks.values() if len(rows)==768]
        if (len({ds.SOPInstanceUID for _,ds in stack})!=768
            or len({ds.get("FrameOfReferenceUID") for _,ds in stack})!=1
            or not stack[0][1].get("FrameOfReferenceUID")
            or {_link_fields(ds) for _,ds in stack}!=identities):
            raise ValueError("Unverified CT")
        origin = None
        pitch = float(stack[0][1].PixelSpacing[0])
        if not .337 <= pitch <= .339:
            raise ValueError("Unexpected pitch")
        for phase in (67,74,81):
            rows = sorted([(p,h) for p,h in stack if float(h.NominalPercentageOfCardiacPhase)==phase],
                          key=lambda v: float(v[1].ImagePositionPatient[2]))
            if len(rows)!=256:
                raise ValueError("Unexpected phase")
            if origin is None:
                origin = np.asarray(rows[0][1].ImagePositionPatient,float)
            for j, (_,h) in enumerate(rows):
                if (not np.allclose(h.ImageOrientationPatient,[1,0,0,0,1,0],atol=1.e-4)
                    or not np.allclose(h.PixelSpacing,[pitch,pitch],atol=.0001)
                    or not np.allclose(h.ImagePositionPatient,origin+[0,0,.625*j],atol=.05,rtol=0)
                    or (h.Rows,h.Columns)!=(512,512)
                    or any(str(h.get(t,"")).strip().upper() not in {"NO",""}
                           for t in ("BurnedInAnnotation","RecognizableVisualFeatures"))):
                    raise ValueError("Grid or privacy")
            ct[phase] = rows
    if set(result)!={item[0] for item in plan.values()} or len(ct)!=3:
        raise ValueError("Selection missing")
    return result,ct,pitch,xa_files


def cardiac_window(root, plan, phases=(74,67,81), display_center=None, extend=False):
    result,ct,pitch,_=validated_selection(root,plan)
    # Window in canonical axial order. 124 x 125 x 120 mm, right-biased,
    # excluding the peripheral field and corners on the source host.
    yy,xx=np.ogrid[:368,:368]
    outside=((yy-183.5)/184)**2+((xx-183.5)/184)**2>1.
    def stream():
        if display_center is not None:
            if set(result)!={"E"} or phases!=(74,67,81):
                raise ValueError("E display window required")
            offsets=display_offsets(display_center,extend)
            for phase in phases:
                for offset in offsets:
                    path,h=ct[phase][32+display_center+offset]
                    ds=pydicom.dcmread(path)
                    if (ds.SOPInstanceUID!=h.SOPInstanceUID or ds.pixel_array.shape!=(512,512)
                        or str(ds.get("RescaleType","HU")).upper()!="HU" or not float(ds.RescaleSlope)>0
                        or ds.PhotometricInterpretation!="MONOCHROME2" or int(ds.SamplesPerPixel)!=1):
                        raise ValueError("Unexpected display geometry")
                    hu=np.rint(ds.pixel_array.astype(np.float32)*float(ds.RescaleSlope)+float(ds.RescaleIntercept))
                    yield np.clip((hu+120.)*(255./850.),0,255).astype("uint8").tobytes()
            return
        for phase in phases:
            for path,h in ct[phase][32:224]:
                ds=pydicom.dcmread(path)
                if (ds.SOPInstanceUID!=h.SOPInstanceUID or str(ds.get("RescaleType","HU")).upper()!="HU"
                        or ds.pixel_array.shape!=(512,512) or not float(ds.RescaleSlope)>0):
                    raise ValueError("Unsupported pixels")
                hu=ds.pixel_array[48:416,34:402].astype(np.float32)*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
                hu[outside]=-1024
                yield np.rint(hu.clip(-1024,2048)).astype("<i2").tobytes()
    return dict(cameras=result, spacing=[.625,pitch,pitch]), stream


def payload(artifacts, remote_root, ranks, phases=(74,67,81), *, display_center=None, extend=False,
            selection_only=False):
    if phases not in ((74,),(74,67,81)):
        raise ValueError("Unknown crop protocol")
    if display_center is not None or extend:
        if list(ranks)!=[40] or phases!=(74,67,81):
            raise ValueError("Invalid display window")
        display_offsets(display_center,extend)
    probes=Path(__file__).resolve().parents[1]/"experiments/heart_mesh_dynamic/probes"
    src=(probes/"shade_rca_screen.py").read_text(encoding="utf8").split("def scan_case(")[0]
    src+="\n"+(probes/"shade_rca_ct_link.py").read_text(encoding="utf8").split("def _link_reject(")[0]
    src+="\n"+Path(__file__).read_text(encoding="utf8").split("def payload(")[0]
    source=artifacts/"rca_server_screen_02"
    allowed=sorted(json.loads((source/"inventory.json").read_bytes())["available"])
    cases=[c for p in source.glob("headers_*.json") for c in json.loads(p.read_bytes())["cases"]]
    plan={}
    if len(ranks) not in (1,2):
        raise ValueError("Expected E or E and F")
    for index,(label,shots,frames) in zip(ranks,(("E",(4,5),(27,32)),("F",(1,2,3),(35,34,37)))):
        token=allowed[index-1]
        study,=[s for c in cases if c["case_key"]==token for s in c["xa_studies"]]
        selected={}
        for s,n in zip(shots,frames):
            v,=[v for v in study["runs"] if v["series"]==s and not v["flags"] and v["frames"]==n]
            selected[s]=v["run_key"]
        plan[token]=(label,study["study_key"],selected)
    src+=f"\nroot={remote_root!r}\nplan={plan!r}\nphases={phases!r}\ndisplay_center={display_center!r}\nextend={extend!r}\n"
    if selection_only:
        return src
    src+="""
try:
    meta,stream=cardiac_window(root,plan,phases,display_center,extend)
    print(json.dumps(meta,allow_nan=False),flush=True)
    digest=hashlib.sha256()
    for raw in stream():
        digest.update(raw)
        sys.stdout.buffer.write(raw)
    sys.stdout.buffer.write(digest.digest())
    sys.stdout.buffer.flush()
except Exception as exc:
    import traceback
    print(json.dumps(dict(error=type(exc).__name__,lineno=traceback.extract_tb(exc.__traceback__)[-1].lineno)))
"""
    compile(src,"<heart-crop>","exec")
    return src


def retrieve(args, *, phases=(74,67,81), client=None):
    from contextlib import nullcontext
    import paramiko
    code=payload(args.artifacts,args.remote_root,args.ranks,phases)
    with (paramiko.SSHClient() if client is None else nullcontext(client)) as ssh:
        if client is None:
            ssh.load_system_host_keys(str(Path.home()/".ssh"/"known_hosts"))
            ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
            ssh.connect(args.host,username=args.user,password=getpass.getpass("SSH password: "),
                        allow_agent=False,look_for_keys=False,timeout=12,auth_timeout=15)
        stdin,stdout,_=ssh.exec_command("OPENBLAS_NUM_THREADS=1 python3 -B -",timeout=180)
        stdin.write(code.encode("utf8"))
        stdin.channel.shutdown_write()
        meta=json.loads(stdout.readline(3000))
        if "error" in meta:
            raise ValueError((meta["error"],meta["lineno"]))
        for label,shots in meta["cameras"].items():
            for s,row in shots.items():
                if row["hw"]!=[512,512] or not row["sid"]>row["sod"]>0:
                    raise ValueError("Invalid detection geometry")
                print(label,s,"geometry validated",flush=True)
        digest=hashlib.sha256()
        volumes={}
        for phase in phases:
            vol=np.empty((192,368,368),"<i2")
            for layer in vol:
                data=stdout.read(layer.nbytes)
                if len(data)!=layer.nbytes:
                    raise ValueError("Short crop")
                digest.update(data)
                layer[:]=np.frombuffer(data,"<i2").reshape(layer.shape)
            volumes[phase]=vol
            print("Received cardiac window",phase,flush=True)
        if stdout.read(33)!=digest.digest() or stdout.channel.recv_exit_status()!=0:
            raise ValueError("Incomplete transfer")
    return dict(vol=volumes,pitch=np.array(meta["spacing"]),cameras=meta["cameras"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts",type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--ranks",type=int,nargs=2,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--recheck",action="store_true",help="Recompute from ephemeral prompts, omit diagnostic sheets")
    args=parser.parse_args()
    if args.out.resolve().parent!=args.artifacts.resolve() or args.out.is_symlink():
        raise ValueError("Research output required")
    if args.recheck:
        if (args.out.name!="rca_e_study_01" or
            json.loads((args.out/"summary.json").read_bytes())["schema"]!="rca-e-window-v1"):
            raise ValueError("Only an existing E analysis can be rechecked")
    elif args.out.exists():
        raise ValueError("Fresh research folder required")
    else:
        args.out.mkdir()
    state=retrieve(args)
    state["out"]=args.out.resolve()
    state["artifacts"]=args.artifacts.resolve()
    # No eval or shell; only the fixed local study module handles operations.
    import rca_window_study as study
    if args.recheck:
        state["diagnostic_sheets"]=False
        study.probe(state)
        command="recompute"
    else:
        command="overview"
    while command!="finish":
        try:
            if command=="recompute":
                for task in ("compact","propagate","fix","audit"):
                    study.process(state,task)
            else:
                study.process(state,command)
        except Exception as exc:
            import traceback
            print(type(exc).__name__,[(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-5:])
        command=input("study> ").strip()
    state.clear()


if __name__=="__main__":
    main()
