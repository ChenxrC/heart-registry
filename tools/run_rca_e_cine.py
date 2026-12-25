"""E CTA cine. Use output folder rca_e_cine_61 for the 52 additional levels per phase.

The 61-level viewer references the prior rca_e_cine_01 folder for its central nine
levels and reuses the verified XA timing summary. Other fresh folders use nine levels.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys

from run_rca_cardiac_window import retrieve
from run_rca_e_review import support
from rca_window_study import probe,motion
import rca_e_arms
from rca_e_branch_check import reproduce


def prepare(args):
    base=args.artifacts.resolve()
    src=base/"rca_e_study_01"
    prior=json.loads((src/"summary.json").read_bytes())
    if prior["schema"]!="rca-e-window-v1" or not prior["projection"]["pixel_center_mapping"]:
        raise ValueError("Prior E study required")
    ok,sl=support(src/"segments_74.png",prior)
    s=retrieve(args)
    s.update(artifacts=base,prior=prior,out=args.out.resolve(),diagnostic_sheets=False,
             accepted={74:ok},selected=sl)
    probe(s)
    motion(s)
    if len(s["line"][74])!=len(ok):
        raise ValueError("Changed reference")
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import rca_e_xa_paths
    s["xa"]=rca_e_xa_paths.assess(base)
    reproduce(s)
    stats,s["arms"]=rca_e_arms.assess(s)
    if json.loads(json.dumps(stats))!=prior["branches"] or len(s["arms"])!=1:
        raise ValueError("Changed reference branch")
    print("E cine reference and branch verified",flush=True)
    return s


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root")
    p.add_argument("--ranks",type=int,nargs=1,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--interactive",action="store_true")
    p.add_argument("--short-xa",action="store_true")
    args=p.parse_args()
    if args.out.name=="rca_e_cine_61" and args.short_xa:
        p.error("The 61-level extension reuses existing XA measurements.")
    if args.out.exists() or args.out.is_symlink() or args.out.resolve().parent!=args.artifacts.resolve():
        raise ValueError("Fresh local research directory required")
    s=prepare(args)
    args.out.mkdir()
    try:
        command="wait" if args.interactive else "run"
        while command!="finish":
            try:
                if command in ("run","display","xa","motion","publish","dtw"):
                    import rca_e_cine
                    importlib.reload(rca_e_cine).process(s,args,command)
            except Exception as exc:
                if not args.interactive:
                    raise
                import traceback
                print(type(exc).__name__,[(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-7:])
            if not args.interactive:
                break
            command=input("cine> ").strip()
    finally:
        s.clear()


if __name__=="__main__":
    main()
