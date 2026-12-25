"""Local H commands. No persistent CT geometry or per-frame path export."""

import importlib
import numpy as np
from PIL import Image, ImageDraw
import rca_h_ct as ct
import rca_h_xa as xa


def display(w):
    """One short continuous example per fitted sequence. Never combine their clocks."""
    import rca_h_protocol as protocol
    import json

    if not w.locked or not w.submitted:
        raise ValueError("Holdout unopened")
    sheet = {}
    for k in (1, 2):
        spans = protocol.runs(w.model._states[k][0])
        run = max(spans, key=lambda x: (len(x), -x[0]))
        example = Image.new("RGB", (192 * len(run), 192))
        for i, t in enumerate(run):
            im = Image.fromarray(w.images[k][t]).convert("RGB")
            draw(im, w.used[k]["paths"][t], "#15f3e0")
            draw(im, w.model.project(k, int(t)), "#ffd147")
            example.paste(im.resize((192, 192), Image.Resampling.LANCZOS), (192 * i, 0))
        example.save(w.out / f"s{k}_window.png")
        sheet[k] = dict(start=int(run[0] + 1), length=len(run))
    Image.fromarray(w.held[15]).save(w.out / "s3_image.png")
    (w.out / "windows.json").write_text(json.dumps(sheet), encoding="utf8")
    print(sheet)


def directional_audit(pairs):
    """Partition forward error only by closest XA location; no exclusions."""
    from scipy.spatial import cKDTree
    import rca_e_projection as g

    rows = []
    for model, target in pairs:
        if target is None:
            continue
        uv = g.dense(g.native(model), 0.65)
        uv = uv[g.visible(uv)]
        obs = g.dense(g.native(target), 0.65)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(obs, axis=0), axis=1))]
        if len(uv) < 1:
            continue
        dist, i = cKDTree(obs).query(uv)
        end = np.minimum(arc[i], arc[-1] - arc[i]) <= 3
        rows.append([end.mean(), dist.mean(), np.mean(end * dist)])
    if not rows:
        return None
    f, d, e = np.mean(rows, 0)
    return dict(
        frames=len(rows),
        nearest_terminal_fraction=round(f, 4),
        terminal_error_share=round(e / max(d, 1e-9), 4),
        ct_to_xa_px=round(d, 4),
        nonterminal_mean_px=round((d - e) / (1 - f), 4) if f < 1 else None,
    )


def finish(w, args):
    import rca_h_projection as core
    import json

    if not w.locked or not w.submitted:
        raise ValueError("Not frozen")
    audits = {}
    for v, o in w.used.items():
        pairs = [
            (w.model.project(v, i), p)
            for i, p in enumerate(o["paths"])
            if w.model.observed(v, i)
        ]
        audits[v] = directional_audit(pairs)
    rows = {}
    for tag, obs, stats, ordered, ref in [
        ("primary", w.auto3, w.test, w.ordered, 16),
        ("seeded", w.other3, w.alt, w.altorder, 15),
    ]:
        a, b = core.held_preview(w.model, w.cam3, obs["paths"][ref - 1])
        project_review(
            w, 3 if tag == "primary" else "3b", ref - 1, obs, b, a, w.held[ref - 1]
        )
        pairs = [
            (a, p)
            for i, p in enumerate(obs["paths"])
            if p is not None and obs["quality"][i] >= 0.2
        ]
        audits[tag] = directional_audit(pairs)
        print(tag, stats["usable"], ss(stats), ordered["matched_runs"])
        rows[tag] = dict(
            observation=obs["summary"], score=stats, ordered=ordered, preview_frame=ref
        )
    rows["audit"] = audits
    rows["shape_p95_abs"] = {
        k: float(np.percentile(np.abs(states[:, 0]), 95))
        for k, (_, states) in w.model._states.items()
    }
    print(audits)
    (w.out / "test.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False), encoding="utf8"
    )


def publish(w, op, args):
    import rca_h_protocol as protocol
    from rca_h_adjacency import expand
    from rca_h_projection import score

    if op == "report" and args and args[0] == "imageonly":
        # Local only, after lock. Two image endpoints from the historical frame,
        # selected without seeing model projections. Separate from primary results.
        frame = int(args[1])
        if frame != 15 or hasattr(w, "other3"):
            raise ValueError("One independent check on historical frame 15 only")
        seeds = np.array(args[2:], float).reshape(2, 2)
        w.other3 = expand(xa._analyze(w.auto3["probs"], frame=frame, seeds=seeds))
        print("alt", w.other3["summary"])
        xaim(w.held, w.other3, frame - 1).save(w.out / "s3_ref.png")
        w.alt = score(w.model, w.cam3, w.other3)
        w.altorder = protocol.ordered(w.model, w.cam3, w.other3)
    elif op == "report" and args and args[0] == "signal":
        print(
            "series-quality proxy",
            np.round([np.mean(p > 0.35) for p in w.auto3["probs"]], 3),
        )
        for k, (idx, states) in w.model._states.items():
            print(
                k,
                "abs shape coefficient P50,P95",
                np.percentile(np.abs(states[:, 0]), [50, 95]),
            )
    elif op == "report" and args and args[0] == "display":
        display(w)
    elif op == "report" and not args:
        finish(w, args)
    else:
        raise ValueError("Unknown command")


def final_stage(w, op, args):
    import json
    import rca_h_protocol as protocol
    from rca_h_adjacency import expand
    from rca_h_projection import score

    if op == "lock":
        if w.used is not w.extended or w.selected != 0:
            raise ValueError(
                "Expected the first ranked trace and the adjacency comparison"
            )
        w.controls = protocol.training(w)
        print("controls", [(k, ss(r)) for k, r in w.controls.items()])
        w.training = dict(
            phase=w.ctstat,
            branches=w.bstat,
            xa={k: row["summary"] for k, row in w.used.items()},
            first=w.base,
            fit=w.model.summary,
            controls=w.controls,
            locked=True,
            fit_views=[1, 2],
            test_view=3,
            selection="CT-only first-ranked path; S1 and S2 with adjacency; DRR plus shape and motion",
            scoring="Auto S3 independently; static, conditional nearest and monotone consecutive tests. Optional independent image-only manual endpoints kept separate.",
            trajectory_storage=False,
        )
        (w.out / "training.json").write_text(
            json.dumps(w.training, allow_nan=False, indent=2), encoding="utf8"
        )
        for _, state in w.model._states.values():
            state.flags.writeable = False
        w.locked = True
        print("Training frozen, no S3 requested yet.")
    elif op == "score":
        if not hasattr(w, "auto3"):
            w.auto3 = expand(xa.evaluate_view(w.held, w.root))
        print("S3", w.auto3["summary"])
        j = (w.auto3["summary"]["reference"] or 15) - 1
        xaim(w.held, w.auto3, j).save(w.out / "s3_trace.png")
        if j != 14:
            xaim(w.held, w.auto3, 14).save(w.out / "s3_ref.png")
        w.test = score(w.model, w.cam3, w.auto3)
        w.ordered = protocol.ordered(w.model, w.cam3, w.auto3)
        print("scored, preview locked until review")
    elif op == "check":
        if not w.submitted:
            raise ValueError("No holdout")
        print("auto", w.test, "ordered", w.ordered)
    else:
        publish(w, op, args)


def more(w, op, args):
    if op == "expand":
        from rca_h_adjacency import expand

        w.extended = {k: expand(row) for k, row in w.xa.items()}
        for k, row in w.extended.items():
            print(k, row["summary"], flush=True)
        fit_and_show(w, w.extended)
    elif op == "offsets":
        import rca_h_projection as core

        for v, obs in w.used.items():
            j = obs["summary"]["reference"] - 1
            print(
                v,
                "ref px length/ predicted px length",
                round(core._length(obs["paths"][j]), 2),
                round(core._length(w.model.project(v, j)), 2),
            )
            p = w.model.project(v, j)
            print(
                "endpoint gaps in preview",
                np.round(
                    np.linalg.norm(p[[0, -1]] - obs["paths"][j][[0, -1]], axis=1), 1
                ),
            )
        print(
            "ct branches",
            [
                (b["votes"], round(float(b["root"] / len(w.curves[78])), 2))
                for b in w.branches
            ],
        )
    else:
        final_stage(w, op, args)


def hu(a):
    return Image.fromarray(
        np.clip((a.astype(float) + 100) * 255 / 700, 0, 255).astype(np.uint8)
    ).convert("RGB")


def draw(im, line, colour, width=1):
    if line is not None:
        ImageDraw.Draw(im).line([tuple(pt) for pt in line], colour, width=width)


def xaim(img, obs, j):
    im = Image.fromarray(img[j]).convert("RGB")
    if obs["paths"][j] is not None:
        draw(im, obs["paths"][j], "#24f1ef")
        d = ImageDraw.Draw(im)
        for x, y in obs["forks"][j]:
            d.ellipse((x - 3, y - 3, x + 3, y + 3), outline="#ffcf55")
        x, y = obs["paths"][j][0]
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#ef508b")
    return im


def xareview(w):
    for v, ref in [(1, 14), (2, 19)]:
        obs = w.xa[v]
        print(v, obs["summary"], flush=True)
        xaim(w.images[v], obs, ref - 1).save(w.out / f"s{v}_trace.png")


def command(w, op, args):
    v = w.volumes[78]
    if op == "suggest":
        importlib.reload(ct)
        w.proposals = ct.suggest(
            v,
            w.spacing,
            w.labels,
            **({"root_radius_mm": float(args[0])} if args else {}),
        )
        print(
            "proposal lengths mm",
            [
                round(
                    np.linalg.norm(
                        np.diff(line, axis=0) * w.spacing[::-1], axis=1
                    ).sum(),
                    2,
                )
                for line in w.proposals
            ],
        )
    elif op == "xa":
        importlib.reload(xa)
        w.xa = xa.run(w.images, w.root)
        xareview(w)
    elif op == "trace":
        importlib.reload(ct)
        w.selected = int(args[0])
        seeds = w.proposals[w.selected]
        w.curves, w.ctstat = ct.trace(w.volumes, w.spacing, w.labels, seeds)
        print(w.ctstat, flush=True)
        w.branches, w.bstat = ct.branches(v, w.spacing, w.curves[78])
        print(w.bstat)
    else:
        next_command(w, op, args)


def project_review(w, v, j, obs, line, static, image):
    im = Image.fromarray(image).convert("RGB")
    draw(im, static, "#ef8c69")
    draw(im, obs["paths"][j], "#15f3e0")
    draw(im, line, "#ffd147")
    im.save(w.out / f"s{v}_fit.png")


def ss(row):
    return {
        n: row[n].get("mean_px")
        for n in ("static", "conditional", "dynamic")
        if n in row
    }


def centre(w, curves):
    centre = (np.array(w.labels.shape[::-1]) - 1) / 2
    return {p: (line - centre) * w.spacing[::-1] for p, line in curves.items()}


def ct_graph(w):
    import rca_tube_probe as tube

    for p in [70, 78, 86]:
        curve = w.curves[p][:, ::-1] * w.spacing
        section = tube.sections(w.volumes[p], curve, w.spacing, n=79, res=0.14)
        # Curved reformat in two perpendicular local planes.
        a = hu(
            np.vstack([section[:, 36:43, :].max(1).T, section[:, :, 36:43].max(2).T])
        )
        height = round(
            240 * 11 / (np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
        )
        im = a.resize((240, 2 * height), Image.Resampling.LANCZOS)
        if p == 78:
            d = ImageDraw.Draw(im)
            for r in w.branches:
                x = 239 * r["root"] / (len(curve) - 1)
                d.line(
                    (x, 0, x, 6),
                    fill="#ffe587" if r["votes"] >= 2 else "#97a0ab",
                    width=2,
                )
        im.save(w.out / f"curve{p}.png")
    ref = w.volumes[78]
    coords = w.curves[78]
    z = int(round(coords[0, 2]))
    colours = np.array(
        [
            [0, 0, 0],
            [232, 104, 115],
            [140, 159, 239],
            [196, 115, 244],
            [73, 171, 245],
            [62, 219, 189],
            [246, 180, 79],
            [77, 195, 226],
        ]
    )
    ims = []
    for n in (z, z - 45):
        a = np.array(hu(ref[n]))
        seg = w.labels[n]
        b = np.where((seg > 0)[:, :, None], 0.56 * a + 0.44 * colours[seg], a)
        ims.append(
            Image.fromarray(b.astype(np.uint8)).resize(
                (216, 216), Image.Resampling.LANCZOS
            )
        )
    canvas = Image.new("RGB", (432, 216))
    for i, im in enumerate(ims):
        canvas.paste(im, (i * 216, 0))
    canvas.save(w.out / "heart.png")
    print("branches", [(r["votes"], round(r["length_mm"], 2)) for r in w.branches])


def fit_and_show(w, obs):
    import rca_h_projection as core

    w.model = core.fit(centre(w, w.curves), w.cams, obs)
    s = w.model.summary
    print("motion", s["flags"], s["drr_frames"], ss(s["pooled"]))
    for k in (1, 2):
        j = obs[k]["summary"]["reference"] - 1
        project_review(
            w, k, j, obs[k], w.model.project(k, j), w.model.static(k), w.images[k][j]
        )
        print(
            k,
            s["views"][str(k)]["usable"],
            ss(s["views"][str(k)]),
            s["views"][str(k)]["dynamic"]["visible_fraction"],
        )
    w.used = obs


def next_command(w, op, args):
    if op == "fit":
        ct_graph(w)
        fit_and_show(w, w.xa)
        w.base = w.model.summary
    else:
        more(w, op, args)
