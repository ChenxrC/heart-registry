"""G holdout. All raw data, seed geometry and motion tracks are in memory only."""

import importlib
import numpy as np
from PIL import Image, ImageDraw


def mip(s):
    import rca_validation_ct as ct

    v = s["vol"][57]
    n = 12
    edges = np.rint(np.linspace(len(v), 0, n + 1)).astype(int)
    s["panels"] = {}
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:]), 1):
        s["panels"][j] = (b, a)
        if s.get("pose_run"):
            continue
        im = ct.mip(v, b, a)
        im.save(s["out"] / f"ct_view_{j:02}.png")
    print("CTA MIPs", n, flush=True)


def process(s, ids):
    from tools import rca_validation_xa as xa

    if not all(k in s["scores"] for k in ids):
        pred = xa.infer(s["artifacts"], [s["frames"][k] for k in ids])
        s["scores"].update(zip(ids, pred))
        print("Segmented", sum(map(len, pred)), "frames", flush=True)
    private, summary = xa.analyze([s["scores"][k] for k in ids])
    s["tracks"].update(zip(ids, private))
    s["tracking"].update(zip(ids, summary))
    for i, d in zip(ids, summary):
        print("S", i, d, flush=True)
        f = d["anchor"]
        if f and not s.get("pose_run"):
            overlay(s, i, f)


def overlay(s, i, f):
    arr = s["frames"][i][f - 1]
    out = Image.fromarray(arr).convert("RGB").resize((720, 720))
    draw = ImageDraw.Draw(out)
    r = s["tracks"][i][f - 1]
    for a in r["lines"]:
        draw.line([tuple(v) for v in (a + 0.5) * 3 - 0.5], fill="#5ff4cd", width=5)
    for a in r["forks"]:
        if a["votes"] == 3 and not a["terminal"]:
            x, y = (a["root"] + 0.5) * 3 - 0.5
            draw.ellipse([x - 8, y - 8, x + 8, y + 8], outline="#ffc378", width=4)
    out.resize((240, 240), Image.Resampling.LANCZOS).save(s["out"] / f"trace_{i}.png")


def run(s, cmd, ids):
    if cmd == "mip":
        mip(s)
    elif cmd == "process":
        process(s, ids)
    else:
        import rca_g_analysis as g

        importlib.reload(g).run(s, cmd, ids)
