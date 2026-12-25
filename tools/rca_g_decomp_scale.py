"""Fixed-path regularization sensitivity; separate from the primary comparison."""

from pathlib import Path
import argparse
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_decomp_run as run
else:
    import rca_g_decomp_run as run


def compare(root, scale):
    folder = root / "rca_g_decomp_01"
    x, modes, fn, previous, pairs, cases, _, _ = run.read(root)
    problem = run.d.Problem(x, modes, fn, cases)
    for a in (problem.prior, problem.vel, problem.acc):
        a *= scale
    report = dict(scale=scale, summary={}, steps=[dict(models={}) for _ in pairs])
    for name in ("rigid", "rigid_phase", "joint"):
        sol = problem.solve(name)
        run.log_model(name, sol, problem, fn, pairs, cases, report)
    report["focus"] = {}
    for i in [13, 14, 15, 16, 17, 20]:
        report["focus"][i] = {
            name: {k: v for k, v in row.items() if k != "p"}
            for name, row in report["steps"][i - 1]["models"].items()
        }
    if not all(s["success"] for s in report["summary"].values()):
        raise ValueError("Sensitivity run failed to converge")
    run.json_out(folder / f"scale_{scale}.json", report)
    print("Saved", scale)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scale", choices=(2, 4), type=int)
    p.add_argument(
        "artifacts",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    args = p.parse_args()
    with threadpool_limits(limits=1):
        compare(args.artifacts.resolve(), args.scale)
