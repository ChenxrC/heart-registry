"""Independent E bone fit. Private data are transient; output two local overlays and aggregate QC."""
import argparse
import importlib
import json
from pathlib import Path
from run_rca_e_cine import prepare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root")
    p.add_argument("--ranks",nargs=1,type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--interactive",action="store_true")
    args=p.parse_args()
    if (args.ranks!=[40] or args.out.exists() or args.out.is_symlink()
            or args.out.resolve().parent!=args.artifacts.resolve()):
        raise ValueError("E only; fresh output directory required")
    s=prepare(args)
    try:
        from tools.rca_e_xa_arms import candidates
        import rca_e_cine
        rca_e_cine.series(s)
        s["forks"]=candidates(s["artifacts"])
        s["dtw"]=json.loads((s["artifacts"]/"rca_e_cine_01/summary.json").read_bytes())["dtw"]
        args.out.mkdir()
        command="short"
        while command!="finish":
            try:
                if command=="short":
                    import rca_e_short_motion as short
                    s["short_frames"]=short.obtain(args)
                if command in ("fit","evaluate","publish","all"):
                    import rca_e_bone_review as review
                    importlib.reload(review).process(s,args,command)
            except Exception as exc:
                if not args.interactive:
                    raise
                import traceback
                print(type(exc).__name__,[(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-6:])
            if args.interactive:
                command=input("bone> ").strip()
            else:
                command="all" if command=="short" else "finish"
    finally:
        s.clear()


if __name__=="__main__":
    main()
