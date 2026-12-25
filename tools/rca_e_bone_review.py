"""Local memory-only projection checks for independently fitted E bone poses."""
import base64
import getpass
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
import rca_e_projection as proj
from rca_e_bone_remote import build


def collect(args):
    import paramiko
    code=build(args,"fit","overlay")
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home()/".ssh"/"known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(args.host,username=args.user,password=getpass.getpass("Bone SSH password: "),
                    allow_agent=False,look_for_keys=False,timeout=12,auth_timeout=15)
        inp,out,_=ssh.exec_command("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -",timeout=360)
        inp.write(code.encode("utf8"))
        inp.channel.shutdown_write()
        raw=out.read(190000)
        if not raw or len(raw)>=190000 or out.channel.recv_exit_status():
            raise ValueError("Unexpected response")
        info=json.loads(raw)
    if "error" in info:
        print(info["error"],info["location"])
        raise ValueError("Remote error")
    if set(info)!={"private","layers","summary"} or set(info["summary"])!={"bone","background","passed"}:
        raise ValueError("Unknown study structure")
    if len(info["layers"])!=2 or any(len(base64.b64decode(v,validate=True))!=240**2 for v in info["layers"]):
        raise ValueError("Unexpected layer")
    print("Test NCC", {k:[round(q["held_after"],3) for q in r] for k,r in info["summary"]["background"].items()},flush=True)
    print("Cross check",[(q["same_area_later_ncc"],q["other_area_early_ncc"])
                          for q in info["summary"]["background"]["joint"]],flush=True)
    print("Table tags",info["summary"]["bone"]["table_fields_present_both"],flush=True)
    return info


def process(s,args,command):
    if command in ("fit","all"):
        import rca_e_bone_remote as remote,importlib
        importlib.reload(remote)
        s["experiment"]=collect(args)
    if command in ("evaluate","all"):
        evaluate(s)
    if command in ("publish","all"):
        publish(s)


def from_ct_center(s):
    # Inverse of native 74% crop [32:224,48:416,34:402], plus the local
    # millimetre origin removed by reproduce(). Shape is z,y,x. Axes are LPS.
    offset=np.array([32,48,34])-(np.array([256,512,512])-1)/2
    return (np.asarray(s["origin"])+offset*np.asarray(s["pitch"]))[::-1]


def projector(s,params):
    shifts=np.asarray(params,float)
    if (shifts.shape not in ((2,3),(2,6)) or not np.isfinite(shifts).all()
        or np.max(abs(shifts[:,:3]))>120 or (shifts.shape[1]==6 and np.max(abs(shifts[:,3:]))>.12)):
        raise ValueError("Invalid relative transform")
    offset=from_ct_center(s)
    rot=[Rotation.from_rotvec(a[3:]) if len(a)==6 else Rotation.identity() for a in shifts]
    def fn(line):
        world=line+offset
        return [proj.project(r.apply(world)-p[:3],c) for r,p,c in zip(rot,shifts,s["cams"])]
    return fn


def evaluate(s):
    import rca_e_frozen_eval as frozen
    data=s["experiment"]
    if set(data["private"])!={"individual","joint","rigid","lateral"}:
        raise ValueError("Incomplete comparison")
    models={key:projector(s,p) for key,p in data["private"].items()}
    models["centered"]=projector(s,np.zeros((2,3)))
    models.update({key:s["models"][key] for key in ("adjusted","shared")})
    results={}
    for key,fn in models.items():
        res=frozen.evaluate(s,fn)
        if key in ("adjusted","shared"):
            prior=s["prior"]["projection"]["trials"][key]["phases"]
            for ph,views in prior.items():
                for name,row in zip(("S4","S5"),views):
                    if any(res["trunk"][ph][name][k]!=v for k,v in row.items()):
                        raise ValueError("Prior score mismatch")
        results[key]=res
        print(key,"mean,visible,xa->full",[(v["mean_px"],v["in_preview_fraction"],v["xa_to_full_px"])
              for v in res["trunk"]["74"].values()],"forks",[(v["status"],v["best_error_px"])
              for v in res["forks"].values()],flush=True)
    s["result"]=dict(schema="rca-e-bone-check-v1",detector_pixels=512,calibration_applied=False,
                    confirmed_forks=0,patient_tre_mm=None,primary="joint",prior_projection_verified=True,
                    **data["summary"],evaluation=results)


def overlay(layer,main,arm):
    # Save a single, transparent CT overlay aligned to the existing 240 x 240 XA.
    edge=np.frombuffer(base64.b64decode(layer),np.uint8).reshape(240,240)
    rgba=np.zeros((240,240,4),np.uint8)
    rgba[:,:,:3]=[181,141,255]
    rgba[:,:,3]=edge
    base=Image.fromarray(rgba)
    trace=Image.new("RGBA",(720,720))
    draw=ImageDraw.Draw(trace)
    for q,c in ((main,"#37f5d4"),(arm,"#ffb538")):
        pts=[tuple(p) for p in proj.canvas(q)]
        draw.line(pts,fill=(4,17,29,175),width=9,joint="curve")
        draw.line(pts,fill=c,width=5,joint="curve")
    if proj.visible(arm)[0]:
        x,y=proj.canvas(arm)[0]
        for r,c,t in [(17,"#071c30",7),(16,"white",4)]:
            draw.ellipse((x-r,y-r,x+r,y+r),outline=c,width=t)
    return Image.alpha_composite(base,trace.resize((240,240),Image.Resampling.LANCZOS))


def publish(s):
    from rca_e_bone_html import report
    data=s["experiment"]
    result=s["result"]
    fn=projector(s,data["private"]["joint"])
    trunk=fn(s["xyz"][74])
    arm=fn((s["side"][74]-s["origin"])[:,::-1])
    page=report(result)
    for i in (0,1):
        overlay(data["layers"][i],trunk[i],arm[i]).save(s["out"]/f"check_S{i+4}.png")
    (s["out"]/"summary.json").write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf8")
    (s["out"]/"index.html").write_text(page,encoding="utf8")
    print("Published two overlays and summary",flush=True)
