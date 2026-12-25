"""G assessment. Keep the independent CTA review separate from transfer scoring."""

import importlib

import numpy as np
from PIL import Image, ImageDraw
import rca_validation_ct as ct
import rca_validation_fit as fit


def paired(s, ids):
    if len(ids) != 2 or any(s["meta"]["xa"][str(k)]["hw"] != [512, 512] for k in ids):
        raise ValueError("Expected two 512-pixel views")
    ids = tuple(ids)
    match = s["matches"][ids]
    tracks = [s["tracks"][k] for k in ids]
    cams = [s["cams"][k] for k in ids]
    for c in cams:
        if not (
            0 < c["sod"] <= c["sid"]
            and len(c["pitch"]) == 2
            and min(c["pitch"]) > 0
            and np.isfinite([c["sod"], c["sid"], *c["pitch"], *c["angles"]]).all()
        ):
            raise ValueError("Invalid geometry")
    pairs = fit._pair_list(tracks, match["consensus"])
    usable = {}
    for pair in pairs:
        rows = [fit._native(t[j - 1]) for t, j in zip(tracks, pair)]
        if all(rows):
            usable[pair] = rows
    return tracks, cams, pairs, usable


def qc(s, ids):
    _, _, pairs, usable = paired(s, ids)
    print("DTW", pairs, "Usable", list(usable), flush=True)
    print("CTA check", s["cta"]["geometry"], s["cta"]["branches"], flush=True)
    print(
        "Direct support",
        [[i for i, r in enumerate(s["tracks"][k], 1) if r["ok"]] for k in ids],
        flush=True,
    )


def review(s):
    import rca_g_recurrence

    s["recurrence"] = {k: rca_g_recurrence.assess(x) for k, x in s["scores"].items()}
    print("Experimental recurrence", s["recurrence"], flush=True)
    for phase in (57, 69):
        m = Image.new("L", (240, 240))
        for i in range(6):
            lo, hi = s["panels"][i + 5]
            im = ct.mip(s["vol"][phase], lo, hi, (16, 116, 112, 212))
            m.paste(im.resize((80, 80)), ((i % 3) * 80, (i // 3) * 80))
        m = m.crop((0, 0, 240, 160))
        m.save(s["out"] / f"zoom_{phase}.png")
    for j in range(5, 12):
        lo, hi = s["panels"][j]
        img = ct.mip(s["vol"][69], lo, hi).convert("RGB")
        draw = ImageDraw.Draw(img)
        p = s["private"]["line_zyx_mm"][69] / s["pitch"]
        q = p[(p[:, 0] >= lo) & (p[:, 0] < hi)]
        for _, y, x in q:
            draw.point(
                ((x + 0.5) * 240 / 392 - 0.5, (y + 0.5) * 240 / 392 - 0.5),
                fill="#ff425b",
            )
        img.save(s["out"] / f"late_{j:02}.png")


def run(s, cmd, ids):
    if cmd == "review":
        review(s)
    elif cmd == "qc":
        qc(s, ids)
    else:
        import rca_g_transfer

        importlib.reload(rca_g_transfer).run(s, cmd, ids)
