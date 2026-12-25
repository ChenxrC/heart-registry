"""Rebuild the previously reviewed E interval without storing volumes or spatial points."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def support(image, prior):
    # render() resized the binary quality stripe bilinearly from N to 240.
    # Decode the entire stripe, then require pixel-perfect re-encoding.
    n = prior["track"]["74"]["sections"]
    with Image.open(image) as im:
        if im.size != (240,184) or im.mode != "RGB":
            raise ValueError("Unexpected support image")
        stripe = np.asarray(im)[176]
    matrix = np.asarray(Image.fromarray(np.eye(n,dtype="f")).resize((240,n),Image.Resampling.BILINEAR)).T
    ok = np.linalg.lstsq(matrix,stripe[:,0],rcond=None)[0] < 146
    code = np.where(ok[:,None], [37,238,187], [255,170,68]).astype("uint8")
    check = np.asarray(Image.fromarray(code[None]).resize((240,1),Image.Resampling.BILINEAR))[0]
    k = np.flatnonzero(np.convolve(ok.astype(int),np.ones(9),mode="same")>=6)
    if not np.array_equal(check,stripe) or ok.sum()!=prior["track"]["74"]["supported"] or len(k)<30:
        raise ValueError("Cannot reproduce reviewed stripe")
    sl = slice(k[0],k[-1]+1)
    if (len(ok[sl])!=prior["projection"]["track_samples"] or
            (~ok[sl]).sum()!=prior["projection"]["count_without_support"]):
        raise ValueError("Changed reviewed interval")
    return ok, sl


def main():
    from run_rca_cardiac_window import retrieve
    import rca_window_study as study
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts",type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--ranks",type=int,nargs=1,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--review",type=Path)
    parser.add_argument("--interactive",action="store_true")
    args=parser.parse_args()
    base=args.artifacts.resolve()
    if args.out.resolve().parent!=base or args.out.is_symlink() or args.out.exists():
        raise ValueError("Fresh local research folder required")
    src=base/"rca_e_study_01"
    prev=json.loads((src/"summary.json").read_bytes())
    if prev["schema"]!="rca-e-window-v1" or not prev["projection"]["pixel_center_mapping"]:
        raise ValueError("Prior study mismatch")
    ok,sl=support(src/"segments_74.png",prev)
    s=retrieve(args)
    args.out.mkdir()
    s.update(prior=prev,selected=sl,accepted={74:ok},out=args.out.resolve(),artifacts=base,
             diagnostic_sheets=False,review_file=args.review)
    study.probe(s)
    if len(s["line"][74])!=len(ok):
        raise ValueError("Changed reference length")
    study.motion(s)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import rca_e_xa_paths, rca_e_arms
    from tools.rca_e_xa_arms import candidates
    s["xa"]=rca_e_xa_paths.assess(base)
    s["forks"]=candidates(base)
    s["branches"],s["arms"]=rca_e_arms.assess(s)
    if json.loads(json.dumps(s["branches"]))!=prev["branches"] or len(s["arms"])!=1:
        raise ValueError("Cannot reproduce reference side track")
    print("Verified reference stripe and side track",flush=True)
    command="prepare" if args.interactive else "run"
    try:
        while command!="finish":
            try:
                if command in ("prepare","run","render","analyze"):
                    import rca_e_branch_check as check
                    importlib.reload(check).process(s,command)
            except Exception as exc:
                if not args.interactive:
                    raise
                import traceback
                print(type(exc).__name__,[(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-6:])
            if not args.interactive:
                break
            command=input("review> ").strip()
    finally:
        s.clear()


if __name__=="__main__":
    main()
