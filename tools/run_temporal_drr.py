"""Run the controlled XA/CTA experiment and package its offline visualization."""

from pathlib import Path
import argparse
import base64
import json
from shutil import copyfile
import numpy as np
import torch
from PIL import Image
import temporal_drr as d

BASE = 730
SEEDS = range(BASE, BASE + 5)
SPLITS = {
    n: np.flatnonzero(np.isin(np.arange(d.COUNT) % 5, keep))
    for n, keep in [(5, [0]), (10, [0, 3]), (20, [0, 1, 3, 4]), (25, range(5))]
}


def js(file, variable, value):
    payload = json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    file.write_text(f"window.{variable}=" + payload + ";\n", encoding="utf8")


def render(est, v, lag, device):
    _, _, _, sigma, peak = d.phantom(device)
    time = d.T + (lag / d.COUNT if v == 1 else 0.0)
    pos = est(d.exposure(torch.tensor(time), 3).numpy())
    pts = torch.tensor(pos, dtype=torch.float32, device=device).flatten(0, 1)
    raw = d.rays(pts, v, sigma, peak)
    image = d.blur(d.integrate(raw.reshape(len(time), 3, d.SIZE, d.SIZE)), 0.65)
    return image.cpu().numpy()


def export(folder, methods, stats, images, device):
    x, r, paths, _, _ = d.phantom(device)
    seq = {"truth": d.truth(d.DISPLAY, x).round(4).tolist()}
    seq.update(
        {name: est(d.DISPLAY).round(4).tolist() for name, est in methods.items()}
    )
    data = dict(
        paths=paths,
        radius=r.round(4).tolist(),
        seq=seq,
        summary=stats,
        angles=d.ANGLES,
        hold=d.HOLD.tolist(),
        ct=np.rint(d.CT_TIMES * 100).astype(int).tolist(),
    )
    # A/B observed frames have nominal frame numbers. Every method renders B
    # at its own estimated physical timestamp, never at the hidden true shift.
    table = {}
    for v in range(3):
        obs = images[v]
        for method, est in methods.items():
            lag = stats["diag"].get(method, {}).get("lag", 0.0)
            pred = render(est, v, lag, device)

            def norm(a):
                a = a.reshape(len(a), -1)
                a = a - a.mean(1, keepdims=True)
                return a / np.linalg.norm(a, axis=1, keepdims=True)

            ncc = (norm(pred) * norm(obs)).sum(1)
            table[f"{v}_{method}"] = ncc.tolist()
            # Display raw projection and XA with identical log depth window.
            sheet(folder / f"{v}_{method}.png", pred)
        sheet(folder / f"{v}_xa.png", obs)
    data["ncc"] = table
    js(folder / "data.js", "STUDY", data)
    for name in ["three-local.js", "THREE_LICENSE.txt"]:
        library = Path(__file__).resolve().parent.parent / "vendor" / name
        if not library.is_file():
            library = folder.parent / "rca_route_01" / name
        copyfile(library, folder / name)


def sheet(path, stack):
    h = d.SIZE
    tile = stack.reshape(5, 5, h, h).transpose(0, 2, 1, 3).reshape(h * 5, h * 5)
    gray = np.clip(225 - 520 * tile, 8, 250).round().astype(np.uint8)
    Image.fromarray(gray).save(path)


def run(folder, device):
    assert np.array_equal(d.TRAIN, SPLITS[20])
    methods, summary, noisy, _ = d.solve_run(device, BASE, folder)
    export(folder, methods, summary, noisy, device)
    x, _, _, sigma, peak = d.phantom(device)
    ct = d.truth(d.CT_TIMES, x)
    repetitions = []
    density = []
    shifts = []
    for seed in SEEDS:
        if seed == BASE:
            record = summary
        else:
            _, record, _, _ = d.solve_run(device, seed, folder)
        repetitions.append(
            dict(
                seed=seed,
                lag=record["diag"]["joint"]["lag"],
                metrics={
                    k: [
                        v["hold_mm"]["rms"],
                        v["third_px"]["rms"],
                        v["acc_mm_s2"]["rms"],
                    ]
                    for k, v in record["metrics"].items()
                },
            )
        )

    def variant(images, keep):
        est, diag = d.fit(
            images[:2, keep].copy(), d.T[keep], ct, sigma, peak, "joint", device
        )
        # C always held, even for 25 training frames in each of A and B.
        c = d.project(est(d.T), 2) - d.project(d.truth(d.T, x), 2)
        return dict(
            count=len(keep), third=d.distances(c)["rms"], lag=diag["lag"], diag=diag
        )

    for n, ids in SPLITS.items():
        if n == 20:
            diag = summary["diag"]["joint"]
            row = dict(
                count=20,
                third=summary["metrics"]["joint"]["third_px"]["rms"],
                lag=diag["lag"],
                diag=diag,
            )
        else:
            row = variant(noisy, ids)
        print("density", row, flush=True)
        density.append(row)
    for offset in [-0.55, 0.0, d.DELAY, 0.78]:
        if offset == d.DELAY:
            row = density[2].copy()
        else:
            perturbed, _ = d.simulate(device, BASE, true_lag=offset)
            row = variant(perturbed, d.TRAIN)
        row["true"] = offset
        print("shift", row, flush=True)
        shifts.append(row)
    study = dict(repeats=repetitions, density=density, shifts=shifts)
    js(folder / "sensitivity.js", "CHECKS", study)
    (folder / "sensitivity.json").write_text(
        json.dumps(study, allow_nan=False, indent=2), encoding="utf8"
    )
    package(folder)


def package(folder):
    root = Path(__file__).resolve().parent
    # file:// has an opaque origin in Chromium. Keep the comparison canvases
    # readable without weakening browser security or starting a web server.
    sprites = {}
    for n in range(3):
        for method in ("xa", "cta", "frame", "fixed", "joint"):
            key = f"{n}_{method}"
            raw = (folder / f"{key}.png").read_bytes()
            sprites[key] = "data:image/png;base64," + base64.b64encode(raw).decode(
                "ascii"
            )
    js(folder / "images.js", "SPRITES", sprites)
    for name, target in [
        ("temporal_drr_scene.js", "scene.js"),
        ("temporal_drr.html", "index.html"),
        ("temporal_drr_compare.html", "compare.html"),
    ]:
        if (root / name).is_file():
            copyfile(root / name, folder / target)
    design = (root.parent / "docs/TEMPORAL_DRR_DESIGN.md").read_text(encoding="utf8")
    design = design.replace(
        "../tools/temporal_drr.py", "source/tools/temporal_drr.py"
    ).replace("[G 组试验](RCA_G_VALIDATION.md)", "G 组试验")
    (folder / "design.md").write_text(design, encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--page-only", action="store_true")
    p.add_argument("--device", default=d.DEFAULT)
    args = p.parse_args()
    if args.page_only:
        package(args.folder)
    else:
        run(args.folder, args.device)
