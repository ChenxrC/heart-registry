"""CTA extraction, projection and time checks on the in-memory G study."""

import importlib
import json
import numpy as np

import rca_g_tree_support as support
import rca_g_branch_match as matcher
import rca_g_manual_projection as ref
import rca_e_projection as proj
import rca_g_transfer as transfer
from rca_e_branch_check import sample
from rca_g_manual_run import save


def build(s):
    if (
        not s["cta"]["geometry_ok"]
        or not s["comparison"]["geometry"]["edge_check_passed"]
    ):
        raise ValueError("Failed CT geometry")
    private = s["private"]
    arms, summary = support.build(
        s["vol"], s["pitch"], private["line_zyx_mm"], private["origin_zyx_mm"]
    )
    s.update(tree_arms=arms, tree_summary=summary, evaluated=True)
    print("CTA only", summary["phases"], "primary", summary["primary"], flush=True)
    print(
        "support",
        [
            (
                a["name"],
                a["votes"],
                list(a["other_votes"].values()),
                a["length_mm"],
                a["signal_fraction"],
            )
            for a in summary["candidates"]
        ],
        flush=True,
    )


def measurements(s, t):
    pair = s["manual_payload"]["pairs"][s["manual_pairs"].index(t)]
    if tuple(pair["frames"]) != t or any(
        b["decision"] != "same" for b in pair["branches"]
    ):
        raise ValueError("Two local decisions required")
    roots = np.stack([s["confirmed"][t][key] for key in matcher.SLOTS])
    dirs = np.stack(
        [
            [
                proj.native(x) if x is not None else np.full(2, np.nan)
                for x in b["directions"]
            ]
            for b in pair["branches"]
        ]
    )
    return roots, dirs


def compare(arms, fn, points, phase=57):
    arms = [a for a in arms if phase in a["paths"]]
    tracks = [a["paths"][phase] for a in arms]
    projected = [np.stack(fn(np.stack([q[0], sample(q, 5.0)]))) for q in tracks]
    private, report = matcher.match(projected, *points)
    names = [a["name"] for a in arms]

    def key(i):
        return None if i is None else names[i]

    for label, row in report["slots"].items():
        row.update(
            nearest=key(private["nearest"][label]),
            assigned_name=key(private["assigned"][label]),
        )
        # Tied candidates can share the same attachment. Keep the minimum
        # two-view RMS even when identity and direction cannot be selected.
        distances = [
            np.linalg.norm(q[:, 0] - points[0][matcher.SLOTS.index(label)], axis=1)
            for q in projected
        ]
        rms = np.sqrt(np.mean(np.square(distances), axis=1)) if distances else []
        row["min_rms_px"] = round(float(min(rms)), 4) if distances else None
        row["closest"] = [
            dict(name=names[i], px=d.round(4).tolist())
            for i, d in enumerate(distances)
            if np.isclose(rms[i], min(rms), rtol=1.0e-12, atol=1.0e-12)
        ]
        for direction, check in row["cross"].items():
            check["chosen"] = key(private["cross"][label][direction])
    return report


def totals(rows):
    slots = [r for q in rows for r in q["slots"].values()]
    cross = [c for r in slots for c in r["cross"].values()]
    errs = [r["min_rms_px"] for r in slots if r["min_rms_px"] is not None]
    return dict(
        n=len(slots),
        both_roots=sum(r["root_pass"] for r in slots),
        with_direction=sum(r["strict_pass"] for r in slots),
        assigned=sum(r["assigned"] for r in slots),
        unique_pairs=sum(r["strict_pair_unique"] for r in rows),
        cross_source=sum(c["source_pass"] for c in cross),
        cross_unique=sum(c["unique_pass"] for c in cross),
        mean_min_rms_px=ref.mean(errs) if errs else None,
    )


def evaluate(s):
    prev = json.loads(
        (s["artifacts"] / "rca_g_manual_01" / "projection.json").read_bytes()
    )["blocked"]["ridge"]
    old = [
        dict(name=f"L{i + 1}", paths=b["paths"])
        for i, b in enumerate(s["private"]["branches"])
    ]
    pools = dict(
        legacy=old,
        primary=[a for a in s["tree_arms"] if a["primary"]],
        expanded=s["tree_arms"],
    )
    cams = [s["cams"][i] for i in (2, 3)]
    models = {}
    rows = []
    deviation = []
    for train, test in ref.folds(s["manual_pairs"], True):
        fn, delta, quality = ref.train(
            cams, s["confirmed"], s["manual_obs"], s["paths"], train, "ridge"
        )
        for t in test:
            info = ref.evaluate_fold(s, cams, fn, delta, t)
            baseline = next(r for r in prev["rows"] if tuple(r["frames"]) == t)
            for key in ("trunk_px", "epipolar_px"):
                deviation.append(
                    float(np.max(abs(np.subtract(info[key], baseline[key]))))
                )
            pts = measurements(s, t)
            row = dict(
                frames=t,
                trunk_px=info["trunk_px"],
                **{k: compare(arms, fn, pts) for k, arms in pools.items()},
            )
            row["screen"] = support.trunk_screen(fn, s["paths"][57], pts[0])
            if info["roots"]["candidate_both"] != [
                slot["root_pass"] for slot in row["legacy"]["slots"].values()
            ]:
                raise ValueError("Legacy branch mismatch")
            rows.append(row)
            models[t] = fn
    if max(deviation) > 0.005:
        raise ValueError("Reference geometry changed")
    results = dict(
        prior_delta_px=round(max(deviation), 5),
        rows=rows,
        summary={k: totals([r[k] for r in rows]) for k in pools},
    )
    results["trunk_hits"] = sum(q["pass_both"] for r in rows for q in r["screen"])
    s.update(tree_models=models, tree_scores=results)
    print(
        "held", results["summary"], "ref delta", results["prior_delta_px"], flush=True
    )
    for row in rows:
        print(
            row["frames"],
            [
                (k, r["nearest"], r["root_px"], r["angle_deg"])
                for k, r in row["expanded"]["slots"].items()
            ],
            flush=True,
        )
        print("best achievable on trunk", row["screen"], flush=True)


def joint_evidence(s):
    report = s["joint_report"]
    data = []
    primary = [a for a in s["tree_arms"] if a["primary"]]
    for r in report["rows"]:
        key = tuple(r["frames"])
        fn, _ = s["joint_poses"][key]
        pts = measurements(s, key)
        modes = transfer.score_curve(s["paths"], fn, s["manual_obs"][key])["modes"]
        row = dict(frames=key, selected=modes["real"]["selected"], by_phase={})
        for p in (45, 57, 69):
            row["by_phase"][p] = dict(
                primary=compare(primary, fn, pts, p),
                expanded=compare(s["tree_arms"], fn, pts, p),
                screen=support.trunk_screen(fn, s["paths"][p], pts[0]),
            )
        data.append(row)
    summary = {}
    for p in (45, 57, 69):
        folded = [r["by_phase"][p] for r in data]
        summary[p] = {
            k: totals([q[k] for q in folded]) for k in ("primary", "expanded")
        }
        summary[p]["trunk_hits"] = sum(
            q["pass_both"] for r in folded for q in r["screen"]
        )
    for label in ("primary", "expanded"):
        trials = [
            r["by_phase"][p][label]["slots"][slot]["cross"][matcher.CROSS[v]]
            for r in data
            for v, p in enumerate(r["selected"])
            for slot in matcher.SLOTS
        ]
        summary[label] = dict(
            n=len(trials),
            sources=sum(q["source_pass"] for q in trials),
            unique=sum(q["unique_pass"] for q in trials),
        )
    print("Joint by phase", summary, flush=True)
    for q, r in zip(data, report["rows"], strict=True):
        brief = q["by_phase"][57]["expanded"]["slots"]
        print(
            "chosen",
            q["selected"],
            r["selected_by_source"],
            r["errors_px"],
            [(v["closest"], v["angle_deg"]) for v in brief.values()],
            flush=True,
        )
    print(
        "joint flags",
        [
            (f["fits"], f["grid_at_bound"], f["grid_unconverged"])
            for f in report["folds"]
        ],
        flush=True,
    )
    s["joint_forks"] = dict(summary=summary, rows=data)


def render(s):
    from PIL import Image
    import rca_g_tree_visual as visual

    importlib.reload(visual)
    selected = set()
    for ix, row in enumerate(s["joint_forks"]["rows"]):
        k = tuple(row["frames"])
        fn, _ = s["joint_poses"][k]
        pts, dirs = measurements(s, k)
        slots = row["by_phase"][57]["expanded"]["slots"]
        visible = {b["name"] for q in slots.values() for b in q["closest"]}
        selected.update(visible)
        shown = [a for a in s["tree_arms"] if a["name"] in visible]
        names = [a["name"] for a in shown]
        tracks = [fn(a["paths"][57]) for a in shown]
        for v, key in enumerate((2, 3)):
            with Image.open(
                s["artifacts"] / "rca_g_pose_01" / f"pair_{ix}_s{key}.png"
            ) as raw:
                img = visual.make_xa(
                    raw,
                    [q[v] for q in tracks],
                    pts[:, v],
                    [d if np.isfinite(d).all() else None for d in dirs[:, v]],
                    None,
                    labels=names,
                    trunk=fn(s["paths"][57])[v],
                )
                img.save(s["out"] / f"joint_{ix}_s{key}.png")
    for arm in s["tree_arms"]:
        if arm["name"] in selected:
            image = visual.make_ct(
                s["vol"][57],
                s["pitch"],
                s["private"]["line_zyx_mm"][57],
                arm["arm"]["line"],
            )
            image.save(s["out"] / f"local_{arm['name']}.png")
    return sorted(selected, key=lambda key: int(key[1:]))


def publish(s):
    import rca_g_tree_checks as checks

    importlib.reload(checks)
    if "arm_signal" not in s:
        s["arm_signal"] = checks.signal_check(s)
    controls = checks.timing(s)
    print("timing", controls["fixed"], controls["control"], flush=True)
    selected = render(s)
    sensitivity = []
    for row in s["joint_forks"]["rows"]:
        t = tuple(row["frames"])
        fn, _ = s["joint_poses"][t]
        pts = measurements(s, t)
        arms = s.get("diagnostic_warps", [])
        warped = {p: compare(arms, fn, pts, p) for p in (45, 57, 69)}
        if warped[57] != row["by_phase"][57]["expanded"]:
            raise ValueError("Transport changed a reference branch")
        cross = [
            warped[p]["slots"][slot]["cross"][matcher.CROSS[v]]
            for v, p in enumerate(row["selected"])
            for slot in matcher.SLOTS
        ]
        sensitivity.append(
            dict(
                frames=t,
                transported={
                    p: {
                        k: dict(
                            candidate=q["assigned_name"],
                            hits=q["strict_count"],
                            nearest=q["nearest"],
                            distances_px=q["root_px"],
                            angle_deg=q["angle_deg"],
                        )
                        for k, q in warped[p]["slots"].items()
                    }
                    for p in (45, 57, 69)
                },
                unique_by_source=sum(q["unique_pass"] for q in cross),
            )
        )
    print("selected", selected, flush=True)
    for key in selected:
        print(
            key,
            [
                (p, v["signal_fraction"], v["median_contrast_hu"], v["cycle_p95_mm"])
                for p, v in s["arm_signal"][key].items()
            ],
            flush=True,
        )
    report = dict(
        schema="rca-g-tree-study-v1",
        tree=s["tree_summary"],
        reference=s["tree_scores"],
        joint=s["joint_report"],
        forks=s["joint_forks"],
        timing=controls,
        support=s["arm_signal"],
        sensitivity=sensitivity,
        pictured=selected,
    )
    save(s, "study.json", report)
    print("Study ready", flush=True)


def run(s, cmd):
    needs = {
        "tree": ("manual_obs", "comparison"),
        "branch": ("tree_arms",),
        "joint_check": ("tree_scores",),
        "branch_report": ("joint_forks",),
    }
    if cmd not in needs or any(k not in s for k in needs[cmd]):
        raise ValueError("Complete the preceding study stage first")
    if cmd == "tree" and s.get("evaluated"):
        raise ValueError("Cannot change candidates after evaluation")
    if cmd in ("branch", "joint_check"):
        s.pop("joint_forks", None)
        s.pop("diagnostic_warps", None)
    if cmd == "branch":
        s.pop("tree_scores", None)
    with transfer.limit_threads():
        if cmd == "tree":
            build(s)
        elif cmd == "branch":
            evaluate(s)
        elif cmd == "joint_check":
            import rca_g_tree_joint as joint

            poses, report = importlib.reload(joint).evaluate(s)
            s.update(joint_poses=poses, joint_report=report)
            s.pop("arm_signal", None)
            print(
                "Joint",
                report["summary"],
                [r["train_phases"] for r in report["folds"]],
                flush=True,
            )
            joint_evidence(s)
        elif cmd == "branch_report":
            publish(s)
