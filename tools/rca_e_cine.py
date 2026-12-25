"""E only. Nine display levels or a disjoint extension to 61. No CT data persisted."""
from pathlib import Path
import json
import hashlib
import getpass
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from rca_e_lumen import vessel_sample
from rca_e_branch_check import arc
from rca_e_phase import warp_probe

ORDER=(67,74,81)


def series(s):
    if "side" in s:
        return
    ref=s["arms"][0]
    i=int(np.argmin(np.linalg.norm(s["line"][74]-ref[0],axis=1)))
    s["side"]={74:ref}
    s["check"]={}
    for p in (67,81):
        raw,cycle=warp_probe(s["vol"][74],s["vol"][p],ref,s["pitch"])
        delta=s["line"][p][i]-raw[0]
        side=raw+np.exp(-arc(ref)[:,None]/4.)*delta
        hu=ndi.map_coordinates(s["vol"][p],(side/s["pitch"]).T,order=1)
        s["side"][p]=side
        s["check"][p]=dict(signal_fraction=round(float((hu>=150).mean()),3),
                           pre_join_cycle_p95_mm=round(float(np.percentile(cycle,95)),3),
                           displacement_median_mm=round(float(np.median(np.linalg.norm(side-ref,axis=1))),3),
                           displacement_root_mm=round(float(np.linalg.norm(side[0]-ref[0])),3))
    s["center"]=int(np.rint(ref[0,0]/s["pitch"][0]))
    s["levels"]=[4+int(np.rint(s["side"][p][0,0]/s["pitch"][0]))-s["center"] for p in ORDER]
    if min(s["levels"])<0 or max(s["levels"])>8 or s["levels"][1]!=4:
        raise ValueError("Root outside display")
    print("Phase checks",s["check"],"relative levels",[z-4 for z in s["levels"]],flush=True)


def read_exact(stream,size):
    raw=stream.read(size)
    if len(raw)!=size:
        raise ValueError("Incomplete study")
    return raw


def reuse_center(s):
    """Verify the old raster grid and phase results before any additional remote display request."""
    root=s["artifacts"]/"rca_e_cine_01"
    old=json.loads((root/"summary.json").read_bytes())
    if (old["schema"]!="rca-e-cine-v1" or old["layers"]!=9 or old["phases"]!=list(ORDER)
        or old["display_WL_HU"]!=[850,305] or old["spacing_mm"]!=.625 or
        not old["crop_pixels_verified"] or old["side"]!=json.loads(json.dumps(s["check"]))):
        raise ValueError("Different nine-level reference")
    for phase in ORDER:
        imgs=[]
        for j in range(9):
            with Image.open(root/f"p{phase}_{j}.png") as im:
                if im.mode!="L" or im.size!=(512,512):
                    raise ValueError("Unexpected central image")
                imgs.append(np.array(im))
        compare_crop(np.stack(imgs),s["vol"][phase][s["center"]-4:s["center"]+5])
    s.update(dtw=old["dtw"],motion_summary=old["motion"],reuse=root)
    print("Verified existing nine slices in all phases",flush=True)


def fetch_display(s,args):
    import paramiko
    import run_rca_cardiac_window as window
    if args.interactive:
        import importlib
        importlib.reload(window)
    extended=s.get("radius",4)==30
    if extended:
        reuse_center(s)
    offsets=window.display_offsets(s["center"],extended)
    n=len(offsets)
    code=window.payload(args.artifacts,args.remote_root,args.ranks,display_center=s["center"],extend=extended)
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home()/".ssh"/"known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(args.host,username=args.user,password=getpass.getpass("Display SSH password: "),
                    allow_agent=False,look_for_keys=False,timeout=12,auth_timeout=15)
        stdin,stdout,_=ssh.exec_command("OPENBLAS_NUM_THREADS=1 python3 -B -",timeout=180)
        stdin.write(code.encode("utf8"))
        stdin.channel.shutdown_write()
        meta=json.loads(stdout.readline(3000))
        if "error" in meta:
            print("Display error",meta["error"],meta["lineno"])
            raise ValueError("Display error")
        if meta["cameras"]!=s["cameras"] or not np.allclose(s["pitch"],meta["spacing"]):
            raise ValueError("Changed study")
        digest=hashlib.sha256()
        rasters={}
        for phase in (74,67,81):
            raw=read_exact(stdout,n*512*512)
            digest.update(raw)
            rasters[phase]=np.frombuffer(raw,dtype="uint8").reshape(n,512,512)
        if stdout.read(33)!=digest.digest() or stdout.channel.recv_exit_status()!=0:
            raise ValueError("Display checksum mismatch")
    for p,stack in rasters.items():
        compare_crop(stack,s["vol"][p][s["center"]+np.array(offsets)])
    s["rasters"]=rasters
    s["offsets"]=offsets
    print(3*n,"full display frames verified against the masked crops",flush=True)


def compare_crop(stack,crop):
    y,x=np.ogrid[:368,:368]
    inside=(y-183.5)**2+(x-183.5)**2<=184**2
    src=np.clip((crop.astype("f")+120.)*(255./850.),0,255).astype("uint8")
    if (len(crop) not in (9,52) or stack.shape!=(len(crop),512,512) or stack.dtype!=np.uint8 or
        not np.array_equal(src[:,inside],stack[:,48:416,34:402][:,inside])):
        raise ValueError("Changed slice or detector origin")


def marks(points,side,start,root,idx):
    zyx=np.asarray(points,int)
    image=np.zeros((512,512,4),np.uint8)
    for selector,color in ((~side,[32,221,198]),(side,[255,165,34])):
        label=np.zeros((512,512),bool)
        p=zyx[(zyx[:,0]==start+idx)&selector]
        if len(p):
            label[p[:,1]+48,p[:,2]+34]=True
            # Keep central intensity visible. Outline actual axial support, no slab overlay.
            edge=ndi.binary_dilation(label)&~label
            image[edge]=[*color,240]
    im=Image.fromarray(image)
    if int(np.rint(root[0]))==start+idx:
        y,x=root[1:]+[48,34]
        draw=ImageDraw.Draw(im)
        for j in range(4):
            for r,w,c in [(13,4,"#142432"),(12,2,"white")]:
                draw.arc((x-r,y-r,x+r,y+r),90*j+10,90*j+80,fill=c,width=w)
    return im


def export(s):
    series(s)
    radius=s.get("radius",4)
    layers=2*radius+1
    indices={k+radius:i for i,k in enumerate(s["offsets"])}
    counts={}
    for p in ORDER:
        side=s["side"][p]
        loc,branch,_=vessel_sample(s["vol"][p],s["pitch"],s["line"][p][s["selected"]],side)
        pts=np.rint(loc/s["pitch"]).astype(int)
        start=s["center"]-radius
        counts[p]={"arm_slices":len(np.unique(pts[branch&(pts[:,0]>=start)&(pts[:,0]<start+layers),0])),
                   "main_slices":len(np.unique(pts[(~branch)&(pts[:,0]>=start)&(pts[:,0]<start+layers),0]))}
        for j in range(layers):
            name=f"p{p}_{j}.png"
            overlay=marks(pts,branch,start,side[0]/s["pitch"],j)
            if j not in indices:
                with Image.open(s["reuse"]/f"mark_p{p}_{j-radius+4}.png") as old:
                    if not np.array_equal(np.asarray(old),np.asarray(overlay)):
                        raise ValueError("Central overlays changed")
                continue
            im=Image.fromarray(s["rasters"][p][indices[j]])
            im.save(s["out"]/name)
            overlay.save(s["out"]/("mark_"+name))
    s["counts"]=counts
    print("Local E displays only",counts,flush=True)


def dtw(s,args):
    from rca_e_dtw import build_code
    from collect_rca_cine_signals import execute_known_host
    info=execute_known_host(args.host,args.user,build_code(args.artifacts,args.remote_root,args.ranks))
    if info.get("schema")!="rca-e-dtw-v1":
        raise ValueError("Incomplete E comparison")
    print(info,flush=True)
    s["dtw"]=info


def process(s,args,command):
    extended=args.out.name=="rca_e_cine_61"
    s["radius"]=30 if extended else 4
    if command in ("run","display","motion"):
        series(s)
    if command in ("run","display"):
        if "rasters" not in s:
            fetch_display(s,args)
        export(s)
    if not extended and command in ("run","dtw"):
        dtw(s,args)
    if not extended and (command=="xa" or (command=="run" and args.short_xa)):
        import rca_e_short_motion as short,importlib
        importlib.reload(short)
        if "short_frames" not in s:
            s["short_frames"]=short.obtain(args)
        if hasattr(short,"measure"):
            s["motion_summary"]=short.measure(s)
    if command in ("run","publish"):
        publish(s)


def publish(s):
    import rca_e_report_cine as report
    import importlib
    importlib.reload(report).create(s)
