"""Run in-memory CTA branching and motion transfer on G."""

import importlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from PIL import Image

import rca_g_tree_support as ct
import rca_g_ct_tree as tree
import rca_g_arms_extend as ext
import rca_g_model as model


def scan(s):
    line = s["line"]
    print(
        "distance to aorta at ends mm",
        cKDTree(s["organs"][5]).query(line[[0, -1]])[0].round(2),
        flush=True,
    )
    with np.load(s["artifacts"] / "rca_g_4d_01" / "modes.npz") as z:
        delta = s["geo"].physical_delta(z["rca"])
    s["lines"] = {57: line, 45: line + delta[0, :, ::-1], 69: line + delta[1, :, ::-1]}
    if "side" not in s:
        s["side"], s["tree"] = ct.build(s["ct"], s["pitch"], s["lines"], line.mean(0))
    for a, b in zip(s["side"], s["tree"]["candidates"]):
        print(
            a["name"],
            a["arm"]["root"],
            a["primary"],
            b["votes"],
            list(b["other_votes"].values()),
            b["length_mm"],
            b["signal_fraction"],
        )
    print("CTA ready", flush=True)


def extend_check(s):
    importlib.reload(ext)
    for ph in (57, 45, 69):
        paths = ext.extend_many(s["ct"][ph], s["pitch"], s["lines"][ph])
        if paths:
            for _, qc in paths:
                print("D", ph, qc, flush=True)
        else:
            print(
                "D",
                ph,
                ext.extend(s["ct"][ph], s["pitch"], s["lines"][ph])[1],
                flush=True,
            )
    for arm in s["side"]:
        if not arm["primary"]:
            continue
        row = arm["arm"]
        path, qc = ext.extend(s["ct"][57], s["pitch"], row["line"], avoid=s["line"])
        print(arm["name"], qc, flush=True)


def prepare(s):
    import rca_g_4d_source as src
    import rca_g_4d_warp as warp
    import rca_g_coupled_fit as cfit
    import rca_g_arms_evidence as ev
    import rca_g_coupled_path as path
    import rca_g_arms_view as viewer

    s["out"] = s["artifacts"] / "rca_g_arms_01"
    s["out"].mkdir(exist_ok=True)
    if "motion" not in s:
        review = Path.home() / "Downloads/rca_g_fork_review.json"
        e = cfit.Study(s["artifacts"], review)
        e.arm_directions = ev.directions_from_review(e, review)
        _, data = viewer._source(s["out"])
        frames = data["frames"]
        steps = [(int(f["s2"]), int(f["s3"])) for f in frames[::8]]
        anchor = e.train(cfit.CORE)
        traj = path.joint(e, anchor, steps)
        times = 1 + np.arange(len(frames)) / 8
        curves = np.array([traj.at(t)[0] for t in times])
        observed = np.stack([f["delta"] for f in frames]).reshape(curves.shape)
        np.testing.assert_allclose(
            e.geo.physical_delta(observed), curves - e.x, atol=1.0e-4
        )
        projections = np.asarray([traj.project(y) for y in curves])
        for i in range(2):
            np.testing.assert_allclose(
                cfit.fit.preview(projections[:, i]),
                [f[f"p{i + 2}"] for f in frames],
                atol=1.0e-3,
            )
        s["motion"] = (e, traj, steps, times, curves, projections)
        print("Verified all", len(frames), "motion samples and projections", flush=True)
    regs = s.setdefault("warp", {})
    for ph in (45, 69):
        if ph in regs:
            continue
        if ph not in s["masks"]:
            s["masks"][ph] = src.predict(s["ct"][ph], s["pitch"])
        d, q = warp.register(
            s["ct"][57], s["ct"][ph], s["masks"][57], s["masks"][ph], s["pitch"]
        )
        if q["jacobian_min"] <= 0:
            raise ValueError("Invalid CT warp")
        regs[ph] = d
        print("Registered", ph, "dice", round(q["mean_dice_after"], 4), flush=True)


def samples(s, ph, line):
    return map_coordinates(
        s["ct"][ph], (line / s["pitch"]).T, order=1, output=float, cval=-1024
    )


def length(path):
    return float(tree._arc(path)[-1])


def cta_check(s, raw, others):
    hu, ring, dual = ext._profile(s["ct"][57], s["pitch"], raw)
    sel = tree._arc(raw) > 3
    result = dict(
        length=length(raw),
        signal=float(np.mean(hu >= 150)),
        p10_hu=np.percentile(hu, 10),
        ring=float(np.mean((ring[sel] >= 0.6) & (dual[sel] >= 0.25))),
        other={},
    )
    for ph, warp in s["warp"].items():
        moved = raw + warp(raw)
        value = samples(s, ph, moved)
        compare = dict(
            signal=float(np.mean(value >= 150)),
            tail_signal=float(np.mean(value[-12:] >= 150)),
        )
        paths = others.get(ph, [])
        if paths:
            # Compare the same initial extent. Don't use end proximity alone to select a branch.
            def proximal(q):
                d = min(length(q), length(raw), 12.0)
                t = np.linspace(0, d, 24)
                a = tree._sample(moved, tree._arc(raw), t)
                return float(
                    np.linalg.norm(a - tree._sample(q, tree._arc(q), t), axis=1).mean()
                )

            other = min(paths, key=proximal)
            gap = cKDTree(other).query(moved)[0]
            compare.update(
                prox_mm=proximal(other),
                other_length=length(other),
                nearby=float(np.mean(gap <= 2.0)),
                tail_mm=float(gap[-1]),
            )
        result["other"][ph] = compare
    return result


def qualify(s, seed, line, refs):
    # A group is defined near its origin. The longest track may enter a bright pool.
    p = seed["line"]
    base = cta_check(s, p, refs)
    if base["ring"] >= 0.8 and base["signal"] >= 0.8:
        return seed
    arc = tree._arc(line)
    if "proposals" not in s:
        mid = int(np.clip(np.median(samples(s, 57, line)) * 0.32, 115, 170))
        s["proposals"] = list(
            tree._proposals(
                s["ct"][57], s["pitch"], line, arc, [mid - 50, mid - 24, mid, mid + 35]
            )
        )
    near = [q for q in s["proposals"] if tree._same(q, seed, arc)]
    credible = []
    for q in near:
        candidate = q["line"]
        life = cta_check(s, candidate, refs)
        if life["signal"] < 0.8 or life["ring"] < 0.8:
            continue
        proximity = max(
            [a.get("nearby", 0.0) for a in life["other"].values()], default=0.0
        )
        followers = {
            r["cut"]
            for r in near
            if np.mean(cKDTree(r["line"]).query(candidate)[0] <= 1.5) >= 0.85
        }
        if len(followers) < 2 or proximity < 0.6:
            continue
        credible.append((length(candidate) * proximity, q))
    return max(credible, key=lambda r: r[0])[1] if credible else seed


def find(s):
    importlib.reload(ext)
    all_paths = {}
    for ph in (57, 45, 69):
        all_paths[ph] = ext.extend_many(s["ct"][ph], s["pitch"], s["lines"][ph])
        print(
            "Continuation",
            ph,
            [(round(length(p), 1), q["votes"]) for p, q in all_paths[ph]],
            flush=True,
        )
    candidates = []
    for n, (p, q) in enumerate(all_paths[57], 1):
        others = {ph: [k[0] for k in a] for ph, a in all_paths.items() if ph != 57}
        candidates.append(
            dict(
                id=f"D{n}",
                kind="distal",
                root=192,
                line=p,
                base=0.0,
                qc=cta_check(s, p, others),
                extension=q,
                votes=q["votes"],
            )
        )
    for arm, c in zip(s["side"], s["tree"]["candidates"]):
        if not arm["primary"]:
            continue
        options = {}
        extra = {}
        for ph, x in arm["paths"].items():
            seg = x[:, ::-1] + s["line"].mean(0)
            if ph != 57 and c["other_votes"][ph] < 2:
                continue
            paths = ext.extend_many(s["ct"][ph], s["pitch"], seg, avoid=s["lines"][ph])
            if not paths:
                paths = [ext.extend(s["ct"][ph], s["pitch"], seg, avoid=s["lines"][ph])]
            options[ph] = [np.vstack([seg, p[1:]]) for p, _ in paths]
            extra[ph] = [q for _, q in paths]
        chosen = options.pop(57)
        seed = qualify(s, arm["arm"], s["line"], options)
        if seed is not arm["arm"]:
            chunk = seed["line"]
            more, q = ext.extend(s["ct"][57], s["pitch"], chunk, avoid=s["line"])
            chosen = [np.vstack([chunk, more[1:]])]
            extra[57] = [q]
        print(arm["name"], "options", [round(length(p), 1) for p in chosen], flush=True)
        for j, p in enumerate(chosen):
            if j:
                continue
            root = int(seed["root"])
            np.testing.assert_allclose(p[0], s["line"][root], atol=0.001)
            candidates.append(
                dict(
                    id="B"
                    + str(len([a for a in candidates if a["kind"] == "side"]) + 1),
                    kind="side",
                    root=root,
                    line=p,
                    base=length(seed["line"]),
                    qc=cta_check(s, p, options),
                    extension=extra[57][j],
                    votes=arm["arm"]["votes"],
                    other_votes=c["other_votes"],
                    ref=arm["name"],
                )
            )
    s["candidates"] = candidates
    s["distal"] = all_paths
    for i, b in enumerate(candidates):
        p = b["line"]
        r = b["qc"]
        print(
            b["id"],
            "L HU ring",
            round(length(p), 2),
            round(r["signal"], 2),
            round(r["ring"], 2),
            {
                ph: [
                    round(a.get(k, -1), 2)
                    for k in [
                        "signal",
                        "tail_signal",
                        "prox_mm",
                        "nearby",
                        "tail_mm",
                        "other_length",
                    ]
                ]
                for ph, a in r["other"].items()
            },
        )
        for other in [dict(id="main", line=s["line"]), *candidates[:i]]:
            j = ext.near_overlap(p, other["line"])
            if j["overlap"]:
                print("Possible collision", b["id"], other["id"], j)
    print("Examined", len(candidates), "trajectories", flush=True)


def inspect(s):
    vol = s["ct"][57]
    line = s["line"]
    pitch = s["pitch"]
    arc = tree._arc(line)
    raw = list(tree._proposals(vol, pitch, line, arc, [120, 146, 170, 205]))
    for b in s["candidates"]:
        if b["kind"] != "side":
            continue
        seed = next(j["arm"] for j in s["side"] if j["name"] == b["ref"])
        rows = [a for a in raw if tree._same(seed, a, arc)]

        def stats(row):
            p = row["line"]
            hu, r, both = ext._profile(vol, pitch, p)
            return (
                row["cut"],
                row["root"],
                round(length(p), 1),
                round(float((hu >= 150).mean()), 2),
                round(float(np.mean((r >= 0.60) & (both >= 0.25))), 2),
            )

        print(b["id"], list(dict.fromkeys([stats(a) for a in rows]))[:10])
    d = s["distal"][57][0][0]
    for mm in (0, 2, 5, 8, 12, 18, 23):
        prefix = d[tree._arc(d) <= length(d) - mm]
        start = np.vstack([line, prefix[1:]])
        rows = ext.extend_many(vol, pitch, start)
        print(
            "restart",
            round(length(prefix), 1),
            [
                (
                    round(length(p) + length(prefix), 1),
                    round(float(cKDTree(d).query(p[-1])[0]), 1),
                    q["votes"],
                )
                for p, q in rows
            ],
        )
    full = {}
    for ph in (57, 45, 69):
        branch = s["distal"][ph][0][0]
        full[ph] = np.vstack(
            [
                s["lines"][ph],
                tree._sample(
                    branch, tree._arc(branch), np.linspace(0, length(d), 45)[1:]
                ),
            ]
        )
    private, rec = ct.build(s["ct"], pitch, full, line.mean(0))
    for a, b in zip(private, rec["candidates"]):
        if a["arm"]["root"] > 186:
            print("beyond", a["arm"]["root"], b)


def select(s):
    importlib.reload(ext)
    drops = []
    accepted = []
    for c in s["candidates"]:
        q = c["qc"]
        if (
            q["signal"] < 0.8
            or q["ring"] < 0.8
            or min((item.get("prox_mm", 1e6) for item in q["other"].values())) > 2.0
        ):
            drops.append(dict(group=c.get("ref"), reason="contrast_or_phase"))
            continue
        overlap = False
        for other in [dict(id="main", line=s["line"]), *accepted]:
            stat = ext.near_overlap(c["line"], other["line"])
            if stat["overlap"]:
                drops.append(
                    dict(
                        group=c.get("ref"), reason="repeat", with_id=other["id"], **stat
                    )
                )
                overlap = True
                break
        if not overlap:
            name = "D" if c["kind"] == "distal" else "B"
            accepted.append(
                dict(
                    c, id=name + str(1 + sum(a["kind"] == c["kind"] for a in accepted))
                )
            )
    if not accepted:
        raise RuntimeError("No connected branches")
    return accepted, drops


def compute(s):
    import rca_g_arms_motion as transfer
    import rca_g_arms_evidence as ev
    import rca_g_cine_fit as fit

    importlib.reload(transfer)
    importlib.reload(ev)
    e, traj, steps, times, curves, mains = s["motion"]
    accepted, drops = select(s)
    summary = dict(
        grid=s["grid"],
        trunk_mm=length(s["line"]),
        steps=len(steps),
        samples=len(times),
        phases=s["tree"]["phases"],
        initial=s["tree"]["primary"],
        rejected=drops,
        distal_search={
            k: [round(length(p), 3) for p, _ in a] for k, a in s["distal"].items()
        },
        branches=[],
    )
    display = []
    for c in accepted:
        name = c["id"]
        root = c["root"]
        p = c["line"]
        y, proj, xyz, static, geometry = transfer.predict(s, c)
        d = tree._arc(p)
        chord = np.stack([traj.project(tree._sample(q, d, [5.0])) for q in y[::8]])[
            :, :, 0
        ]
        xa = ev.check(e, steps, proj[::8], mains[::8], root, chords=chord)

        def ratio(stat):
            return (
                f"{stat['supported']}/{stat['eligible']}"
                if stat["eligible"]
                else "无可评步"
            )

        def key(i):
            a = xa["rows"][i]
            score = sum(
                (a[k]["fraction"] or 0) for k in ("s2", "s3") if a[k]["eligible"]
            )
            return (a["supported"], a["tail"]["supported"], score, -abs(i - 19))

        review = max(range(len(steps)), key=key) + 1
        image = name + ".png"
        Image.fromarray(model.reform(dict(vol=s["ct"][57], pitch=s["pitch"]), p)).save(
            s["out"] / image
        )
        distal = c["kind"] == "distal"
        label = "远端延长" if distal else "侧支候选 " + str(int(name[1:]))
        confidence = (
            "三期近端相符"
            if all(q.get("prox_mm", 9) < 2.0 for q in c["qc"]["other"].values())
            else "两期近端相符"
        )
        detail = f"XA 双侧支持 {ratio(xa['both'])}，末端 {ratio(xa['tail']['both'])}。"
        if any(drop.get("with_id") == name for drop in drops):
            detail += "另有路径汇入，起点有歧义。"
        display.append(
            dict(
                id=name,
                kind=c["kind"],
                root=root,
                label=label,
                length=length(p),
                radius=0.90 if distal else 0.65,
                confidence=confidence,
                detail=detail,
                image=image,
                reference=static,
                xyz=xyz,
                p2=fit.preview(proj[:, 0]),
                p3=fit.preview(proj[:, 1]),
                review=review,
            )
        )
        rec = {k: v for k, v in c.items() if k not in ("line", "root")}
        rec.update(
            label=label,
            review=review,
            geometry=geometry,
            xa=xa,
            image=image,
            confidence=confidence,
            detail=detail,
            attachment_mm=float(tree._arc(s["line"])[root]),
        )
        summary["branches"].append(rec)
        print(
            name,
            round(length(p), 1),
            confidence,
            "XA",
            *[
                ratio(x)
                for x in [
                    xa["views"]["2"],
                    xa["views"]["3"],
                    xa["both"],
                    xa["tail"]["both"],
                ]
            ],
            "marks",
            xa["manual"]["root_both"],
            xa["manual"]["strict_both"],
            "step",
            review,
            flush=True,
        )
    (s["out"] / "summary.json").write_text(
        json.dumps(
            summary,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            default=lambda a: np.asarray(a).tolist(),
        ),
        encoding="utf8",
    )
    s["display"] = dict(branches=display, default=display[0]["id"])


def run(s, op):
    if op == "scan" or "side" not in s:
        scan(s)
    if op == "check":
        extend_check(s)
    if op in ("prepare", "build"):
        prepare(s)
    if op in ("find", "build"):
        find(s)
    if op == "inspect":
        inspect(s)
    if op in ("compute", "build"):
        compute(s)
    if op in ("view", "compute", "build"):
        import rca_g_arms_view as view

        importlib.reload(view).build(s["out"], s["display"])
        print("Viewer ready", flush=True)
