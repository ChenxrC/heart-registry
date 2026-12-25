"""Interactive CTA selection followed by cross-view XA transfer scoring."""

import getpass
import importlib
import numpy as np
import rca_tube_probe as tube
import rca_validation_ct as ct
from PIL import Image


def cpr(s, prefix="curve"):
    for ph, line in s["private"]["line_zyx_mm"].items():
        seq = tube.sections(s["vol"][ph], line, s["pitch"])

        def cut(a):
            v = np.clip((a.astype(float) + 90.0) * 255 / 810.0, 0, 255).astype(np.uint8)
            return Image.fromarray(v).resize((240, 86), Image.Resampling.BILINEAR)

        out = Image.new("L", (240, 180))
        out.paste(cut(seq[:, :, 45:51].max(axis=2).T), (0, 0))
        out.paste(cut(seq[:, 45:51, :].max(axis=1).T), (0, 94))
        out.save(s["out"] / f"{prefix}_{ph}.png")


def probe(s):
    if "evaluated" in s:
        raise ValueError("Selection locked after XA testing")
    entered = getpass.getpass("CTA review hints, RAM only: ")
    points = np.array([list(map(float, part.split(","))) for part in entered.split()])
    if points.shape[1] != 3 or len(points) < 3:
        raise ValueError("Invalid hints")
    vol = s["vol"][57]
    hints = []
    for index, x, y in points:
        lo, hi = s["panels"][int(index)]
        if index != int(index) or not (0 <= x < 240 and 0 <= y < 240):
            raise ValueError("Invalid panel")
        yy, xx = (np.array([y, x]) + 0.5) * np.array(vol.shape[1:]) / 240 - 0.5
        ix, iy = round(xx), round(yy)
        if not (1 <= ix < vol.shape[2] - 1 and 1 <= iy < vol.shape[1] - 1):
            raise ValueError("Hints need a full local neighbourhood")
        t = vol[lo:hi, iy - 1 : iy + 2, ix - 1 : ix + 2].astype(float).mean(axis=(1, 2))
        hints.append([lo + int(np.argmax(t)), yy, xx])
    paths, private, summary = ct.build(s["vol"], s["pitch"], hints)
    for key in ("alternative", "comparison"):
        s.pop(key, None)
    s.update(paths=paths, private=private, cta=summary)
    print(
        "CTA signals",
        summary["phases"],
        summary["midpoint"],
        summary["branches"]["transported"],
        flush=True,
    )
    if not s.get("pose_run"):
        cpr(s)


def run(s, cmd, ids):
    if cmd == "probe":
        probe(s)
    elif cmd == "compare":
        import rca_g_refine

        importlib.reload(rca_g_refine).evaluate(s)
    else:
        import rca_g_result as results

        importlib.reload(results).run(s, cmd, ids)
