"""G research. Run local_check, local_control, local_report after joint_check."""

import importlib
import json
import numpy as np
from PIL import Image
import rca_g_local_eval as ev
import rca_g_local_dual as dual
import rca_g_transfer as transfer
from rca_g_manual_run import save


def prior(s):
    old = json.loads((s["artifacts"] / "rca_g_tree_01" / "study.json").read_bytes())
    if old["schema"] != "rca-g-tree-study-v1" or old["tree"] != json.loads(
        json.dumps(s["tree_summary"])
    ):
        raise ValueError("CTA tree changed")
    diffs = []
    for new, before in zip(
        s["joint_report"]["rows"], old["joint"]["rows"], strict=True
    ):
        if tuple(new["frames"]) != tuple(before["frames"]):
            raise ValueError("Different pair")
        for key in ("joint3", "joint25", "joint57"):
            field = "controls_px" if key == "joint3" else "errors_px"
            diffs.extend(abs(np.subtract(new[field][key], before[field][key])))
    delta = round(float(max(diffs)), 6)
    if delta > 0.005:
        raise ValueError("Reproduce original pose and tracking first")
    return delta


def study(s, policy):
    modes = ev.MODES if policy == "measured" else ("base", "rigid", "local")
    cache = {}
    rows = []
    for slot, original in enumerate(s["joint_report"]["rows"]):
        pair = tuple(original["frames"])
        fn, _ = s["joint_poses"][pair]
        obs = s["manual_obs"][pair]
        for source in (0, 1):
            target = 1 - source
            # No target observations, test landmarks or daughter candidates enter single().
            phase, outputs = ev.single(
                s["paths"], lambda p: fn(p)[source], obs[source], policy, modes
            )
            x = s["paths"][phase]
            points = ev.tree.measurements(s, pair)
            row = dict(
                frames=pair, source=source + 2, target=target + 2, phase=phase, modes={}
            )
            for name, (y, info) in outputs.items():
                metrics = ev.evaluate(x, y, fn, obs, points[0], source, info)
                if policy != "dense":
                    moved = ev.daughters(s["tree_arms"], phase, x, y)
                    metrics["forks"] = ev.forks(moved, phase, fn, points, source)
                    if policy == "fixed":
                        # Previously identified exploratory targets, only at measured 57%.
                        tag = "C6" if slot < 2 else "C12"
                        b = next(a for a in moved if a["name"] == tag)
                        check = ev.tree.compare([b], fn, points, phase)["slots"]["B"]
                        metrics["example"] = dict(
                            name=tag,
                            root_px=check["root_px"][target],
                            angle_deg=check["angle_deg"][target],
                            passes_both=check["strict_pass"],
                        )
                row["modes"][name] = metrics
            expected = {
                "fixed": original["errors_px"]["joint57"],
                "measured": original["controls_px"]["joint3"],
                "dense": original["errors_px"]["joint25"],
            }[policy]
            if abs(row["modes"]["base"]["held_px"] - expected[target]) > 0.005:
                raise ValueError("Direction or phase mismatch")
            cache[slot, source] = (x, outputs)
            rows.append(row)
    result = dict(rows=rows, summary=ev.group(rows, modes))
    return cache, result


def display(label, result):
    print(
        label,
        [
            (
                m,
                q["source_px"],
                q["held_px"],
                q["cross_px"],
                q["p95_px"],
                q["improved"],
                q["failed"],
                q["bounds"],
            )
            for m, q in result["summary"].items()
        ],
        flush=True,
    )
    for r in result["rows"]:
        print(
            r["frames"],
            r["target"],
            r["phase"],
            [q["held_px"] for q in r["modes"].values()],
            r["modes"]["local"]["cross_px"],
            flush=True,
        )


def check(s):
    delta = prior(s)
    cache, main = study(s, "measured")
    s.update(local_cache=cache, local_main=main, local_delta=delta)
    display("main", main)
    print("local", main["summary"]["local"], "prior", delta, flush=True)


def shared(s):
    """Both contours used. Manual roots remain unused until evaluation."""
    rows = []
    for k in s["manual_pairs"]:
        fn, _ = s["joint_poses"][k]
        obs = s["manual_obs"][k]

        def loss(p):
            qs = fn(s["paths"][p])
            return sum(ev.score(q, o)["mean_px"] for q, o in zip(qs, obs, strict=True))

        phase = min(ev.MEASURED, key=lambda p: (loss(p), abs(p - 57), p))
        x = s["paths"][phase]
        results = {"base": (x, dict(converged=True, status="baseline", at_bound=False))}
        for mode in ("rigid", "local"):
            results[mode] = dual.fit_pair(x, fn, obs, mode)
        pts = ev.tree.measurements(s, k)
        cases = {}
        for mode, (y, info) in results.items():
            metrics = [ev.evaluate(x, y, fn, obs, pts[0], v, info) for v in (0, 1)]
            screen = ev.tree.support.trunk_screen(fn, y, pts[0])
            moved = ev.daughters(s["tree_arms"], phase, x, y)
            p = ev.tree.compare([a for a in moved if a["primary"]], fn, pts, phase)
            cases[mode] = dict(
                fit_px=[m["source_px"] for m in metrics],
                cross_px=ev.avg([m["cross_px"] for m in metrics]),
                root_minmax_px=[a["minmax_px"] for a in screen],
                hits=sum(a["pass_both"] for a in screen),
                strict=sum(a["strict_pass"] for a in p["slots"].values()),
                qc=metrics[0]["qc"],
            )
        rows.append(dict(frames=k, phase=phase, modes=cases))
    summary = {}
    for m in ("base", "rigid", "local"):
        values = [r["modes"][m] for r in rows]
        summary[m] = dict(
            fit_px=ev.avg([a["fit_px"] for a in values]),
            cross_px=ev.avg([a["cross_px"] for a in values]),
            hits=sum(a["hits"] for a in values),
            strict=sum(a["strict"] for a in values),
            failed=sum(not a["qc"]["converged"] for a in values),
        )
    return dict(rows=rows, summary=summary)


def controls(s):
    _, fixed = study(s, "fixed")
    _, dense = study(s, "dense")
    paired = shared(s)
    # Same phase and frozen camera. Swap only the 3-D residual within
    # one pair of test times. Retain the original order of samples.
    wrong = {}
    for mode in ("shift", "rigid", "local"):
        scores = []
        for slot, k in enumerate(s["manual_pairs"]):
            fn, _ = s["joint_poses"][k]
            for src in (0, 1):
                x, _ = s["local_cache"][slot, src]
                z, other = s["local_cache"][slot ^ 1, src]
                q = fn(x + (other[mode][0] - z))[1 - src]
                scores.append(ev.score(q, s["manual_obs"][k][1 - src])["mean_px"])
        wrong[mode] = ev.avg(scores)
    s["local_controls"] = dict(fixed=fixed, dense=dense, dual=paired, swapped=wrong)
    display("fixed", fixed)
    display("dense", dense)
    print("dual", paired["summary"], "swapped", wrong, flush=True)


def render(s):
    import rca_g_local_visual as vis

    importlib.reload(vis)
    for j, row in enumerate(s["local_main"]["rows"]):
        ix, source = divmod(j, 2)
        v = 1 - source
        k = tuple(row["frames"])
        fn, _ = s["joint_poses"][k]
        x, modes = s["local_cache"][ix, source]
        y = modes["local"][0]
        obs = s["manual_obs"][k][v]
        pts = ev.tree.measurements(s, k)[0][:, v]
        # The two B hypotheses are fixed from the previous review and are
        # never selected by the measured error on this view.
        name = "C6" if ix < 2 else "C12"
        phase = row["phase"]
        moved = ev.daughters(
            [a for a in s["tree_arms"] if a["name"] == name], phase, x, y
        )
        shown = []
        row["example"] = None
        if moved:
            result = ev.tree.compare(moved, fn, ev.tree.measurements(s, k), phase)[
                "slots"
            ]["B"]
            row["example"] = dict(
                name=name,
                errors_px=result["root_px"],
                angles_deg=result["angle_deg"],
                passes=result["strict_pass"],
            )
            shown = [fn(moved[0]["paths"][phase])[v]]
        with Image.open(
            s["artifacts"] / "rca_g_pose_01" / f"pair_{ix}_s{v + 2}.png"
        ) as im:
            pic = vis.render(im, obs, fn(x)[v], fn(y)[v], pts, shown)
            pic.save(s["out"] / f"local_{ix}_s{v + 2}.png")


def run(s, cmd):
    if cmd not in ("local_check", "local_control", "local_report"):
        raise ValueError("Unknown local study command")
    if cmd != "local_check" and "local_main" not in s:
        raise ValueError("Run local_check first")
    if cmd == "local_report" and "local_controls" not in s:
        raise ValueError("Run local_control first")
    importlib.reload(ev)
    with transfer.limit_threads():
        if cmd == "local_check":
            s.pop("local_main", None)
            s.pop("local_cache", None)
            s.pop("local_controls", None)
            check(s)
        elif cmd == "local_control":
            s.pop("local_controls", None)
            controls(s)
        elif cmd == "local_report":
            import rca_g_local_checks as checks

            extra = importlib.reload(checks).run(s)
            report = dict(
                schema="rca-g-local-v1",
                baseline_delta_px=s["local_delta"],
                measured=s["local_main"],
                **s["local_controls"],
                **extra,
            )
            render(s)
            save(s, "study.json", report)
            print("Local study ready", flush=True)
