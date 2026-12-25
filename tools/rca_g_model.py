"""CTA-only retracing on the exact G reference crop; all positions stay in RAM."""

from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import rca_tube_probe as tube
import rca_validation_ct as ct


def show(image):
    folder = Path(__file__).resolve().parents[2] / "artifacts" / "rca_g_anatomy_qc"
    folder.mkdir(exist_ok=True)
    image.save(folder / "check.png")
    print("QC image ready", flush=True)


def panels(s):
    edges = np.rint(np.linspace(len(s["vol"]), 0, 13)).astype(int)
    return list(zip(edges[1:], edges[:-1]))


def survey(s):
    out = Image.new("RGB", (4 * 240, 3 * 240))
    for i, (a, b) in enumerate(panels(s)):
        tile = ct.mip(s["vol"], a, b).convert("RGB")
        d = ImageDraw.Draw(tile)
        d.text((3, 1), str(i + 1), "yellow")
        for j in range(20, 240, 20):
            for k in range(20, 240, 20):
                d.point((j, k), "#3fdcb0")
        out.paste(tile, ((i % 4) * 240, (i // 4) * 240))
    show(out)


def hints_for(s, values):
    vol = s["vol"]
    hints = []
    for panel, x, y in values:
        a, b = panels(s)[int(panel) - 1]
        yy, xx = (np.array([y, x]) + 0.5) * np.array(vol.shape[1:]) / 240 - 0.5
        ix, iy = round(xx), round(yy)
        t = vol[a:b, iy - 1 : iy + 2, ix - 1 : ix + 2].astype(float).mean(axis=(1, 2))
        hints.append([a + int(np.argmax(t)), yy, xx])
    return np.array(hints) * s["pitch"]


def reform(s, line):
    seq = tube.sections(s["vol"], line, s["pitch"])

    def cut(a):
        return np.asarray(
            Image.fromarray(
                np.clip((a.astype(float) + 90) * 255 / 810, 0, 255).astype("u1")
            ).resize((240, 86), Image.Resampling.BILINEAR)
        )

    im = np.zeros((180, 240), np.uint8)
    im[:86] = cut(seq[:, :, 45:51].max(axis=2).T)
    im[94:] = cut(seq[:, 45:51, :].max(axis=1).T)
    return im


def reference(s):
    return np.asarray(
        Image.open(s["artifacts"] / "rca_g_01" / "curve_57.png").convert("L")
    )


def reconcile(s, seed):
    """Fit small residual shifts to the two archived 57% CPR strips, never to XA.

    This is a re-trace. CPR similarity is an in-sample consistency check.
    """
    from scipy.interpolate import CubicSpline
    from scipy.linalg import solve

    ref = reference(s)
    count = json.loads((s["artifacts"] / "rca_g_01" / "summary.json").read_bytes())[
        "cta"
    ]["phases"]["57"]["samples"]
    interp = CubicSpline(np.linspace(0, 1, len(seed)), seed)
    base = interp(np.linspace(0, 1, count))
    orig = np.array(
        [
            np.asarray(
                Image.fromarray(ref[i : i + 86]).resize(
                    (count, 96), Image.Resampling.BILINEAR
                )
            ).T
            for i in (0, 94)
        ]
    ).astype(float)
    target = orig.transpose(1, 0, 2)
    vol, pitch = s["vol"], s["pitch"]
    axis = (np.arange(96) - 47.5) * 0.16

    def sample(paths, delta):
        xy = (paths + delta) / pitch
        hu = ndi.map_coordinates(
            vol, np.moveaxis(xy, -1, 0), order=1, cval=-1024, output=np.float32
        )
        return np.clip((hu.max(axis=3) + 90) * (255 / 810), 0, 255)

    best = base
    score = np.abs(reform(s, best).astype(float) - ref).mean()
    for step in range(14):
        a, b = tube.bases(best)
        across = np.stack([b, a], axis=1)
        along = np.stack([a, b], axis=1)
        positions = (
            best[:, None, None, None, :]
            + across[:, :, None, None, :] * axis[None, None, :, None, None]
            + along[:, :, None, None, :] * axis[45:51][None, None, None, :, None]
        )
        current = sample(positions, 0.0)
        jac = np.stack(
            [
                (sample(positions, d) - sample(positions, -d)) / 0.2
                for d in 0.1 * np.eye(3)
            ],
            axis=-1,
        ).reshape(count, -1, 3)
        residual = (target - current).reshape(count, -1)
        weight = (1 / (1 + (residual / 30) ** 2))[:, :, None]
        gram = jac.transpose(0, 2, 1) @ (jac * weight)
        rhs = (jac.transpose(0, 2, 1) @ (residual[:, :, None] * weight))[:, :, 0]
        # Smooth the displacement relative to the CTA-only ridge path.
        d = np.diff(np.eye(count), n=2, axis=0)
        reg = (90000 if step < 5 else 20000) * d.T @ d + 180 * np.eye(count)
        lhs = np.kron(reg, np.eye(3))
        ix = np.arange(count)[:, None] * 3 + np.arange(3)
        lhs[ix[:, :, None], ix[:, None, :]] += gram
        rhs -= reg @ (best - base)
        update = solve(lhs, rhs.ravel(), assume_a="pos").reshape(count, 3)
        improved = False
        for strength in (1.0, 0.5, 0.2):
            q = best + strength * update
            if np.linalg.norm(q - base, axis=1).max() > 1.25:
                continue
            err = np.abs(reform(s, q).astype(float) - ref).mean()
            if err < score:
                best = q
                score = err
                improved = True
                break
        if not improved:
            break
    return best, np.linalg.norm(best - base, axis=1)


def report(s, line, display=True):
    a = reference(s)
    b = reform(s, line)
    metrics = ct.phase.metrics(s["vol"], line, s["pitch"])
    diff = np.abs(a.astype(float) - b)
    corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    print(
        "line",
        len(line),
        round(ct._arc(line)[-1], 4),
        metrics,
        "CPR MAE",
        round(diff.mean(), 3),
        "NCC",
        round(corr, 6),
    )
    if display:
        show(Image.fromarray(np.hstack([a, b])))
    return b


def run(s, op):
    cmd, *args = op.split()
    if cmd == "build":
        import importlib
        import rca_organ_viewer as view

        importlib.reload(view)
        mask = s["job"].result()
        line = s["line"]
        origin = s["offset"]
        if mask.shape != s["ct"].shape or "delta" not in s:
            raise ValueError("Need full-grid segmentation and CPR-checked retrace")
        pix = np.rint(line / s["pitch"]).astype(int)
        if not np.array_equal(s["ct"][tuple((pix + origin).T)], s["vol"][tuple(pix.T)]):
            raise ValueError("Mismatch in native/crop sample mapping")
        a = reference(s).astype(float)
        b = reform(s, line)
        stats = json.loads((s["artifacts"] / "rca_g_01" / "summary.json").read_bytes())[
            "cta"
        ]["phases"]["57"]
        quality = ct.phase.metrics(s["vol"], line, s["pitch"])
        length = round(float(ct._arc(line)[-1]), 4)
        info = dict(
            reference_phase=57,
            mode="same_phase_retrace_cpr_assisted",
            label_count=7,
            grid_check_samples=len(pix),
            original_length_mm=stats["length_mm"],
            length_mm=length,
            original_samples=stats["samples"],
            samples=len(line),
            signal_count=quality["core_above_150"],
            cpr_mae_8bit=round(float(abs(a - b).mean()), 4),
            cpr_correlation=round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 6),
            median_adjustment_mm=round(float(np.median(s["delta"])), 4),
            max_adjustment_mm=round(float(np.max(s["delta"])), 4),
            display_radius_mm=1.25,
            independent_validation=False,
            touches_axial_edges=np.unique(mask[[0, -1]])[1:].tolist(),
        )
        if len(line) != stats["samples"] or not np.isfinite(line).all():
            raise ValueError("Review the retraced path before export")
        if "parts" not in s:
            s["parts"] = view.parts_in_reference(mask, s["pitch"], line, origin)
        view.save(s["out"], s["parts"], f"按原展开图辅助重追踪 · {length:.2f} mm。")
        Image.fromarray(b).save(s["out"] / "g57_retrace.png")
        (s["out"] / "g57_qc.json").write_text(
            json.dumps(info, indent=2), encoding="utf8"
        )
        print(info)
        return
    if cmd == "survey":
        return survey(s)
    if cmd == "zoom":
        # Review the anterior heart near the aortic root.
        out = Image.new("RGB", (900, 900))
        for i, (a, b) in enumerate(panels(s)[3:]):
            mm = s["vol"][a:b].max(0).astype(float)
            small = (
                Image.fromarray(np.clip((mm + 10) * 255 / 840, 0, 255).astype("u1"))
                .resize((480, 480), Image.Resampling.LANCZOS)
                .crop((120, 0, 420, 300))
                .convert("RGB")
            )
            d = ImageDraw.Draw(small)
            for x in range(60, 210, 10):
                for y in range(10, 150, 10):
                    d.point(((x - 60) * 2, y * 2), "#57edf7")
                if x % 20 == 0:
                    d.text(((x - 60) * 2, 1), str(x), "#57edf7")
            for y in range(20, 150, 20):
                d.text((0, 2 * y), str(y), "#57edf7")
            d.text((7, 15), str(i + 4), "yellow")
            out.paste(small, ((i % 3) * 300, (i // 3) * 300))
        return show(out)
    if cmd == "trace":
        hints = hints_for(s, [list(map(float, v.split(","))) for v in args])
        line = tube.recenter(
            s["vol"], s["pitch"], tube.ridge_path(s["vol"], s["pitch"], hints)
        )
        for stale in ("parts", "ridge", "delta", "baseline_hints"):
            s.pop(stale, None)
        s.update(line=line, hints=hints)
        return report(s, line)
    if cmd == "qc":
        return report(s, s["line"])
    if cmd == "reconcile":
        if "ridge" not in s:
            s["ridge"] = s["line"].copy()
        line, deltas = reconcile(s, s["ridge"])
        print(
            "CPR constrained correction median/max (mm)",
            np.median(deltas),
            deltas.max(),
        )
        s.pop("parts", None)
        s.update(line=line, delta=deltas)
        return report(s, line)
    if cmd == "endsearch":
        from concurrent.futures import ThreadPoolExecutor

        if "baseline_hints" not in s:
            s["baseline_hints"] = s["hints"].copy()
        original = s["baseline_hints"]
        ref = reference(s).astype(float)
        stats = json.loads((s["artifacts"] / "rca_g_01" / "summary.json").read_bytes())[
            "cta"
        ]["phases"]["57"]

        def evaluate(pair):
            try:
                h = original.copy()
                h[[0, -1]] = hints_for(s, pair)
                rough = tube.ridge_path(s["vol"], s["pitch"], h)
                if abs(len(rough) - stats["samples"]) > 3:
                    return None
                line = tube.recenter(s["vol"], s["pitch"], rough)
                length = float(ct._arc(line)[-1])
                error = float(np.abs(reform(s, line) - ref).mean())
                score = (
                    error
                    + 1.2 * abs(length - stats["length_mm"])
                    + 0.8 * abs(len(line) - stats["samples"])
                )
                return (score, error, h, line)
            except (ValueError, RuntimeError):
                return None

        a, b = args.index("/"), len(args)
        opts = [list(map(float, v.split(","))) if v != "/" else None for v in args]
        pairs = [(i, j) for i in opts[:a] for j in opts[a + 1 : b]]
        with ThreadPoolExecutor(max_workers=3) as workers:
            results = [x for x in workers.map(evaluate, pairs) if x]
        if not results:
            raise ValueError("No viable trace")
        top = min(results, key=lambda x: x[0])
        for stale in ("parts", "ridge", "delta"):
            s.pop(stale, None)
        s.update(
            line=top[-1],
            hints=top[-2],
            trial_count=s.get("trial_count", 0) + len(pairs),
        )
        print("Candidates", len(pairs), "retained", len(results))
        return report(s, s["line"])
    if cmd == "components":
        m = s["job"].result()
        for k, box in enumerate(ndi.find_objects(m), 1):
            labels, n = ndi.label(m[box] == k)
            counts = np.sort(np.bincount(labels.ravel())[1:])[::-1]
            print(k, n, counts[:4], round(counts[0] / counts.sum(), 4))
        return
    if cmd == "overlay":
        mask = s["job"].result()
        pos = s["line"] / s["pitch"] + s["offset"]
        print(
            "Samples inside labels (0 is background):",
            np.bincount(mask[tuple(pos.round().astype(int).T)], minlength=8),
        )
        colors = np.array(
            [
                [0, 0, 0],
                [220, 120, 120],
                [250, 165, 98],
                [255, 90, 80],
                [105, 200, 255],
                [65, 135, 235],
                [255, 60, 82],
                [51, 205, 190],
            ]
        )
        out = Image.new("RGB", (960, 480))
        for i, z in enumerate(np.linspace(pos[:, 0].max(), pos[:, 0].min(), 8)):
            z = int(round(z))
            labels = mask[z]
            base = np.clip((s["ct"][z].astype(float) + 150) * 255 / 1150, 0, 255)
            mix = np.where(
                labels[:, :, None] > 0,
                0.5 * base[:, :, None] + 0.5 * colors[labels],
                base[:, :, None],
            )
            tile = Image.fromarray(mix.astype("u1")).resize((240, 240))
            d = ImageDraw.Draw(tile)
            for zz, y, x in pos:
                if abs(zz - z) <= 1.5:
                    u, v = (np.array([x, y]) + 0.5) * 240 / 512 - 0.5
                    d.ellipse((u - 1.5, v - 1.5, u + 1.5, v + 1.5), fill="yellow")
            out.paste(tile, (i % 4 * 240, i // 4 * 240))
        return show(out)
    if cmd == "ends":
        vol = s["vol"]
        out = Image.new("RGB", (960, 360))
        for i, j in enumerate([4, 5, 6, 9, 10, 11]):
            a, b = panels(s)[j]
            x0, y0 = (100, 35) if i < 3 else (145, 120)
            mm = vol[a:b].max(0).astype("f")
            small = (
                Image.fromarray(np.clip((mm + 5) * 255 / 900, 0, 255).astype("u1"))
                .resize((960, 960), Image.Resampling.LANCZOS)
                .crop((4 * x0, 4 * y0, 4 * x0 + 320, 4 * y0 + 180))
                .convert("RGB")
            )
            d = ImageDraw.Draw(small)
            for x in range(x0, x0 + 80, 5):
                for y in range(y0, y0 + 45, 5):
                    d.point(((x - x0) * 4, (y - y0) * 4), "#01ccd9")
                if x % 10 == 0:
                    d.text(((x - x0) * 4, 0), str(x), "#01ccd9")
            for y in range(y0, y0 + 45, 5):
                d.text((1, 4 * (y - y0)), str(y), "#01ccd9")
            d.text((300, 5), str(j + 1), "yellow")
            out.paste(small, ((i % 3) * 320, (i // 3) * 180))
        return show(out)
    if cmd == "anatomy":
        m = s["job"].result()
        print(
            "label volumes mL",
            (np.bincount(m.ravel())[1:] * np.prod(s["pitch"]) * 0.001).round(2),
        )
        print("border z", np.unique(m[[0, -1]]))
        return
    raise ValueError("Unknown command")
