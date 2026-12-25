"""In-memory CTA source for the G tree. Persist only deidentified display products."""

import argparse
import importlib
from pathlib import Path
import sys
import traceback

import numpy as np
from threadpoolctl import threadpool_limits
import rca_g_4d_source as origin


def load(args):
    import rca_g_4d_modes as ref
    from rca_g_cine_geometry import load_geometry

    ct, pitch = origin.frames(args)
    mask = origin.predict(ct[57], pitch)
    s = dict(ct=ct, pitch=pitch, masks={57: mask}, artifacts=args.artifacts.resolve())
    geo = load_geometry(s["artifacts"] / "rca_route_01")
    line, organs, qc = ref.align(s, geo)
    assert np.allclose(geo.xyz_mm, (line - line.mean(0))[:, ::-1], atol=0.001)
    s.update(line=line, organs=organs, geo=geo, grid=qc)
    return s


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root", nargs="?", default="/__matching_g_study__")
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        s = load(args)
        print("Ready. Reference trunk restored.", flush=True)
        if not args.interactive:
            import rca_g_arms as arms

            arms.run(s, "build")
            return
        while True:
            try:
                op = input("G branches> ").strip()
                if op == "finish":
                    break
                import rca_g_arms

                importlib.reload(rca_g_arms).run(s, op)
            except EOFError:
                break
            except Exception:
                traceback.print_exc()


if __name__ == "__main__":
    main()
