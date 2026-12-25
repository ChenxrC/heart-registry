"""E S4/S5. Five-frame windows by default. Full de-identified crops only on explicit request."""
from pathlib import Path
import getpass
import hashlib
import numpy as np
from PIL import Image

FRAMES=(17,20)


def code_for(args, *, full=False):
    from rca_e_dtw import _definitions,_plan,_IMPORTS
    plan=_plan(args.artifacts,args.ranks)
    probes=Path(__file__).resolve().parents[1]/"experiments/heart_mesh_dynamic/probes"
    code="\n".join([_IMPORTS,"import sys,base64\nfrom PIL import Image\nfrom io import BytesIO",
         _definitions(probes/"shade_rca_cine_server.py","_key","_locate"),
         _definitions(probes/"shade_rca_frames.py","thumbnail"),
         f"root={args.remote_root!r}\nplan={plan!r}\nfull={bool(full)!r}"])
    code+="""
logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
def check(folder):
    prefix=re.match(r"^[0-9]+",folder.name)
    return prefix and _key("registry-research-v1:"+prefix[0])==plan["case"]
folder,=[p for p in Path(root).iterdir() if not p.is_symlink() and p.is_dir() and check(p)]
files=_locate(folder,plan)
digest=hashlib.sha256()
for sid,ref in [("4",17),("5",20)]:
    ds=pydicom.dcmread(files[sid])
    if (ds.Modality!="XA" or ds.SamplesPerPixel!=1 or int(ds.NumberOfFrames)!=plan['runs'][sid]['n']
        or ds.Rows!=512 or ds.Columns!=512 or str(ds.PositionerMotion).upper()!="STATIC"
        or any(str(ds.get(k,"")).strip().upper() not in {"NO",""}
               for k in ("BurnedInAnnotation","RecognizableVisualFeatures"))):
        raise ValueError("Unexpected XA series")
    pixels=ds.pixel_array
    indices=range(len(pixels)) if full else range(ref-3,ref+2)
    for i in indices:
        small,rect=thumbnail(pixels[i],str(ds.PhotometricInterpretation))
        if rect!=[62,62,450,450]:
            raise ValueError("Wrong XA crop")
        with Image.open(BytesIO(base64.b64decode(small))) as im:
            if im.mode!="L" or im.size!=(240,240):
                raise ValueError("Wrong size")
            raw=im.tobytes()
        digest.update(raw)
        sys.stdout.buffer.write(raw)
sys.stdout.buffer.write(digest.digest())
sys.stdout.buffer.flush()
"""
    compile(code,"<e-short>","exec")
    return code


def obtain(args):
    import paramiko
    code=code_for(args)
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home()/".ssh"/"known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(args.host,username=args.user,password=getpass.getpass("Short-window SSH password: "),
                    allow_agent=False,look_for_keys=False,timeout=12,auth_timeout=15)
        stdin,stdout,_=ssh.exec_command("OPENBLAS_NUM_THREADS=1 python3 -B -",timeout=180)
        stdin.write(code.encode("utf8"))
        stdin.channel.shutdown_write()
        data=stdout.read(10*240*240)
        if (len(data)!=10*240*240 or stdout.read(33)!=hashlib.sha256(data).digest()
                or stdout.channel.recv_exit_status()!=0):
            raise ValueError("Incomplete 2 x 5")
    frames=np.frombuffer(data,np.uint8).reshape(2,5,240,240)
    for i,f in enumerate(FRAMES):
        with Image.open(args.artifacts/"rca_cta_views_01"/f"E_S{i+4}_F{f}.png") as ref:
            if not np.array_equal(np.asarray(ref),frames[i,2]):
                print("Reference mismatch",i+4,flush=True)
                raise ValueError("Changed XA reference")
    print("Both anchor pixels verified",flush=True)
    return frames


def track(img,target,points,win=17):
    import cv2
    kw=dict(winSize=(win,win),maxLevel=3,minEigThreshold=.0001,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,35,.01))
    a=np.ascontiguousarray(points,np.float32).reshape(-1,1,2)
    b,ok,e=cv2.calcOpticalFlowPyrLK(img,target,a,None,**kw)
    back,rok,_=cv2.calcOpticalFlowPyrLK(target,img,b,None,**kw)
    residual=np.linalg.norm(back-a,axis=2).ravel()
    good=(ok.ravel()>0)&(rok.ravel()>0)&(e.ravel()<25)&(residual<1.5)
    good&=np.all((b[:,0]>5)&(b[:,0]<234),axis=1)
    return (b-a)[:,0,:],good


def displacement(frames,points,lines,win):
    import cv2
    from scipy.spatial import cKDTree
    tree=cKDTree(lines)
    background=cv2.goodFeaturesToTrack(frames[2],maxCorners=300,qualityLevel=.012,minDistance=8,blockSize=7)
    if background is None:
        return None
    bg=background[:,0,:]
    bg=bg[(tree.query(bg)[0]>22)&np.all((bg>=10)&(bg<230),axis=1)]
    if len(bg)<12:
        return None
    shifts=[]
    for j in (0,1,3,4):
        if win=="ncc":
            motion,ok=wide_track(frames[2],frames[j],points)
        else:
            motion,ok=track(frames[2],frames[j],points,win)
        bgmotion,stable=track(frames[2],frames[j],bg,21)
        if stable.sum()<10:
            return None
        median=np.median(bgmotion[stable],axis=0)
        support=stable&(np.linalg.norm(bgmotion-median,axis=1)<2.5)
        if support.sum()<8:
            return None
        drift=np.median(bgmotion[support],axis=0)
        shifts.append((motion-drift,ok,float(support.sum()/len(bg))))
    return shifts


def compare(q,delta):
    return dict(estimate_mae_px=round(float(np.mean(np.abs(q-delta))),3),
                static_mae_px=round(float(np.mean(np.abs(q))),3),
                reversed_mae_px=round(float(np.mean(np.abs(q+delta))),3),
                predicted_median_px=round(float(np.median(abs(delta))),3),
                measured_median_px=round(float(np.median(abs(q))),3))


def evaluate(tracks,normals,delta,span):
    if tracks is None:
        return dict(status="insufficient_background")
    # Central finite difference about the view's own reference. No temporal fitting.
    # A change of 14% of one 7-frame recurrence spans just under one frame.
    valid=tracks[1][1]&tracks[2][1]
    info=dict(samples=len(valid),supported=int(valid.sum()),fraction=round(float(valid.mean()),3),
              background_fraction=round(min(t[2] for t in tracks),3))
    if valid.sum()<8:
        return dict(**info,status="insufficient_tracks")
    def estimate(half):
        l,r=(1,2) if half==1 else (0,3)
        return np.sum((tracks[r][0]-tracks[l][0])*normals,axis=1)*span*(388/240)/(2*half)
    q=estimate(1)
    info.update(compare(q[valid],delta[valid]))
    both=valid&tracks[0][1]&tracks[3][1]
    info.update(outer_supported=int(both.sum()),outer=None)
    if both.sum()>=8:
        info["outer"]=compare(estimate(2)[both],delta[both])
    return dict(**info,status="exploratory")


def measure(s):
    from rca_e_lumen import preview
    import rca_e_projection as proj
    from scipy.spatial import cKDTree
    import cv2
    cv2.setNumThreads(1)
    timing=s["dtw"]["views"]["S5"]
    lag=timing["recurrence_frames"]
    if lag is None:
        return {"status":"no_period"}
    fn=s["models"]["adjusted"]
    table={}
    for i,frames in enumerate(s["short_frames"]):
        lines=np.vstack([proj.dense(x,.4) for x in s["xa"][0][i]])
        pred=[fn(s["xyz"][ph])[i] for ph in (67,74,81)]
        # Reference correspondences use only the 74% trunk pose. Sample every other
        # location and retain points near the XA line, away from crop boundaries.
        centers=preview(pred[1])
        dist,j=cKDTree(lines).query(centers)
        good=(dist<=4.)&np.all((centers>=9)&(centers<231),axis=1)&(np.arange(len(dist))%2==0)
        if good.sum()<8:
            table[f"S{i+4}"]=dict(status="insufficient_coverage")
            continue
        axis=np.gradient(centers,axis=0)
        norm=axis[:,::-1]*[1,-1]
        norm=norm/np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1.e-6)
        delta=np.sum((pred[2]-pred[0])*norm,axis=1)[good]
        span=.14*lag*timing["frame_ms"]/s["dtw"]["views"][f"S{i+4}"]["frame_ms"]
        points=lines[j[good]]
        trials={}
        for win in (17,13,23,"ncc"):
            tracks=displacement(frames,points,lines,win)
            trials[str(win)]=evaluate(tracks,norm[good],delta,span)
        table[f"S{i+4}"]=trials
        print("NCC",i+4,trials["ncc"],flush=True)
        print("Motion",i+4,trials["17"],"sensitivity",[(w,v.get("estimate_mae_px"),v.get("static_mae_px")) for w,v in trials.items()],flush=True)
    return table


def wide_track(img,target,points):
    """Independent broad translation search with a peak-margin and reverse check."""
    import cv2
    h=11
    radius=46
    def feature(a):
        a=a.astype(np.float32)
        return cv2.GaussianBlur(a,(0,0),.8)-cv2.GaussianBlur(a,(0,0),6.)
    a,b=feature(img),feature(target)
    def one(src,dst,x,y):
        if min(x,y,239-x,239-y)<h:
            return None
        window=src[y-h:y+h+1,x-h:x+h+1]
        if window.std()<4.:
            return None
        left=max(x-radius-h,0)
        top=max(y-radius-h,0)
        tile=dst[top:y+radius+h+1,left:x+radius+h+1]
        cc=cv2.matchTemplate(tile,window,cv2.TM_CCOEFF_NORMED)
        _,v,_,(i,j)=cv2.minMaxLoc(cc)
        if v<.70:
            return None
        cc[max(0,j-5):j+6,max(0,i-5):i+6]=-1
        if v-cc.max()<.04:
            return None
        return i+left+h,j+top+h
    motion=np.zeros_like(points,float)
    ok=np.zeros(len(points),bool)
    for k,(x,y) in enumerate(np.rint(points).astype(int)):
        point=one(a,b,x,y)
        if point is None:
            continue
        back=one(b,a,*point)
        if back is not None and np.linalg.norm(np.array(back)-[x,y])<=1.5:
            motion[k]=np.array(point)-[x,y]
            ok[k]=True
    return motion,ok
