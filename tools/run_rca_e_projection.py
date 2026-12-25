"""E only, phase 74 only. No landmarks, fitted poses or volumes stored."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from run_rca_cardiac_window import retrieve
from run_rca_e_review import support
from rca_e_arms import propose
from rca_e_projection import fit, native, scores
from rca_e_xa_paths import assess
from rca_window_study import probe


def restore(s, prior, sl, ok):
    """Freeze the same main-trunk pose as the previous report, before using the side branch."""
    main = s["line"][74]
    if len(main) != len(ok):
        raise ValueError("Unexpected trace length")
    trunk = main[sl]
    origin = trunk.mean(0)
    xyz = (trunk-origin)[:, ::-1]
    obs = [[native(x) for x in group] for group in assess(s["artifacts"])[0]]
    cams = [s["cameras"]["E"][str(i)] for i in (4, 5)]
    fn, info = fit(xyz, obs, cams, [0, 1], True)
    old = prior["projection"]["trials"]["adjusted"]
    metrics = [scores(a,b) for a,b in zip(fn(xyz),obs)]
    if metrics != old["phases"]["74"] or any(old[k] != v for k,v in info.items()):
        raise ValueError("Different 74% pose")
    (idx, branch), = propose(s["vol"][74],s["pitch"],main,160)
    length = float(np.linalg.norm(np.diff(branch,axis=0),axis=1).sum())
    if (not ok[idx] or not sl.start <= idx < sl.stop or
        round(length,2) != prior["branches"]["repeated"][0]["length_mm"] or
        not np.allclose(branch[0],main[idx])):
        raise ValueError("Unexpected branch")
    s.update(origin=origin, trunk=trunk, branch=branch, pose=fn,
             fit_metrics=metrics, fit_info=info, cams=cams)
    print("Reproduced branch and both main-trunk fits",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root")
    p.add_argument("--ranks",type=int,nargs=1,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--interactive",action="store_true")
    args = p.parse_args()
    base = args.artifacts.resolve()
    if args.out.exists() or args.out.is_symlink() or args.out.resolve().parent != base:
        raise ValueError("Choose a fresh research folder")
    src = base/"rca_e_study_01"
    prior = json.loads((src/"summary.json").read_bytes())
    if prior["schema"]!="rca-e-window-v1" or not prior["projection"]["pixel_center_mapping"]:
        raise ValueError("Invalid prior")
    ok, sl = support(src/"segments_74.png",prior)
    s = retrieve(args, phases=(74,))
    try:
        s.update(artifacts=base, out=args.out.resolve(), diagnostic_sheets=False)
        probe(s)
        restore(s,prior,sl,ok)
        args.out.mkdir()
        action = "wait" if args.interactive else "render"
        while action!="finish":
            if action=="render":
                try:
                    import rca_e_lumen
                    importlib.reload(rca_e_lumen).render(s)
                except Exception as exc:
                    if not args.interactive:
                        raise
                    import traceback
                    print(type(exc).__name__,[(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-6:])
            if not args.interactive:
                break
            action=input("projection> ").strip()
    finally:
        s.clear()


if __name__=="__main__":
    main()
