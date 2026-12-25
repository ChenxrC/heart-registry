"""Build a read-only remote E CTA/XA fit. Do not transmit files, masks or CT origins."""
from pathlib import Path
import json
from rca_e_dtw import _plan,_definitions
from run_rca_cardiac_window import payload


def server_inputs(root,plan,spec):
    cams,ct,pitch,paths=validated_selection(root,plan)
    if set(cams)!={"E"} or set(paths)!={4,5} or set(ct)!={67,74,81}:
        raise ValueError("Wrong selection")
    hu=np.empty((256,512,512),dtype=np.int16)
    for i,(path,header) in enumerate(ct[74]):
        ds=pydicom.dcmread(path)
        if (ds.SOPInstanceUID!=header.SOPInstanceUID or ds.pixel_array.shape!=(512,512)
            or str(ds.get("RescaleType","HU")).upper()!="HU" or not float(ds.RescaleSlope)>0
            or ds.PhotometricInterpretation!="MONOCHROME2" or int(ds.SamplesPerPixel)!=1):
            raise ValueError("Invalid CT")
        val=ds.pixel_array.astype("f")*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
        hu[i]=np.rint(np.clip(val,-1024,3500))
    cloud,w,stats=bone_cloud(hu,np.array([.625,pitch,pitch]))
    del hu
    if len(cloud)<100:
        raise ValueError("No stable bone candidates")
    views=[]
    # Only report whether both headers contain usable table information.
    tables=[]
    for series in (4,5):
        path=paths[series]
        header=pydicom.dcmread(path,stop_before_pixels=True)
        tables.append(header)
        cam=_ct_camera(path)
        _ct_basis(cam)
        cine,_,_= _load(path,spec["runs"][str(series)])
        views.append((cam,cine))
    fields=["TableHeight","TableTraverse","TableHorizontalRotationAngle",
            "TableTopVerticalPosition","TableTopLongitudinalPosition","TableTopLateralPosition",
            "TableTopEccentricAngle","TableTopRollAngle","TableTopPitchAngle",
            "TableVerticalIncrement","TableLateralIncrement","TableLongitudinalIncrement"]
    stats["table_fields_present_both"]=[f for f in fields if all(f in h and h.get(f) is not None for h in tables)]
    stats["same_frame_of_reference"]=bool(tables[0].get("FrameOfReferenceUID") and
       tables[0].get("FrameOfReferenceUID")==tables[1].get("FrameOfReferenceUID")==ct[74][0][1].get("FrameOfReferenceUID"))
    return cloud,w,stats,views


def scout(cloud,w,stats,views):
    result=dict(bone=stats,studies=[])
    for cam,cine in views:
        a,b=_ct_reference(cine)
        corr=_ct_score(a,b,_ct_mask(0)|_ct_mask(1))
        diag,_=ct_view(cloud,w,np.zeros(3),cam,cine)
        result["studies"].append(dict(series=cam["series"],repeat_ncc=corr,**diag))
    return {"summary":result}


def build(args,stage="scout",mode="stats"):
    if stage not in ("scout","fit") or mode not in ("stats","memory","overlay"):
        raise ValueError("Invalid assessment")
    spec=_plan(args.artifacts,args.ranks)
    tools=Path(__file__).resolve().parent
    motion=tools.parent/"ctdr_pipeline/heart_mesh_motion"
    probes=tools.parent/"experiments/heart_mesh_dynamic/probes"
    parts=[payload(args.artifacts,args.remote_root,args.ranks,selection_only=True),
           _definitions(probes/"shade_rca_ct_server.py","_ct_camera"),
           _definitions(probes/"shade_rca_cine_server.py","_load"),
           (motion/"xa_ct_project.py").read_text(encoding="utf8"),
           (tools/"rca_e_bone_cloud.py").read_text(encoding="utf8"),
           _definitions(Path(__file__),"server_inputs","scout")]
    if stage=="fit":
        parts.append((tools/"rca_e_bone_fit.py").read_text(encoding="utf8"))
    call="scout(*inputs)" if stage=="scout" else f"evaluate_bone(*inputs,mode={mode!r})"
    parts.append(f"""
try:
    inputs=server_inputs(root,plan,{spec!r})
    result={call}
    print(json.dumps(result,allow_nan=False,separators=(',',':')))
except Exception as exc:
    import traceback
    print(json.dumps(dict(error=type(exc).__name__,location=[(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)])))
""")
    code="\n\n".join(parts)
    compile(code,"<bone-assessment>","exec")
    return code


if __name__=="__main__":
    import argparse
    from collect_rca_cine_signals import execute_known_host
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root")
    p.add_argument("--ranks",nargs=1,type=int,required=True)
    args=p.parse_args()
    data=execute_known_host(args.host,args.user,build(args))
    print(json.dumps(data["summary"],allow_nan=False))
