"""Repeat E study with independent XA controls. Never write images, paths or poses."""

import argparse
import importlib
import sys
import traceback
from pathlib import Path

from run_rca_e_time import run as baseline


def stage(s, args, cmd):
    if cmd in ("read", "cta", "xa", "track"):
        baseline(s, args, cmd)
    elif cmd in ("control", "refine", "compare", "publish"):
        import rca_e_s5_study as study

        importlib.reload(study).run(s, cmd)
    else:
        raise ValueError("Unknown stage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("host")
    parser.add_argument("user")
    parser.add_argument("remote_root")
    parser.add_argument("--ranks", nargs=1, type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    if (
        args.ranks != [40]
        or args.out.exists()
        or args.out.is_symlink()
        or args.out.resolve().parent != args.artifacts.resolve()
        or not args.out.name.startswith("rca_e_s5_")
    ):
        raise ValueError("Fresh E research folder required")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    s = {"artifacts": args.artifacts.resolve(), "out": args.out.resolve()}
    try:
        commands = iter(
            ("initial", "control", "refine", "compare", "publish", "finish")
        )
        cmd = next(commands)
        while cmd != "finish":
            try:
                if cmd == "initial":
                    for step in ("read", "cta", "xa", "track"):
                        stage(s, args, step)
                else:
                    stage(s, args, cmd)
            except Exception as exc:
                print(
                    type(exc).__name__,
                    [
                        (t.name, t.lineno)
                        for t in traceback.extract_tb(exc.__traceback__)
                    ][-8:],
                    flush=True,
                )
                if not args.interactive:
                    raise SystemExit(1) from None
            cmd = input("s5> ").strip() if args.interactive else next(commands)
    finally:
        s.clear()


if __name__ == "__main__":
    main()
