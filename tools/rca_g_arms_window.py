"""Right-shifted detector crop to check the continuation without exporting native images."""

import argparse
import base64
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
from types import SimpleNamespace

import run_rca_g as client
from rca_g_anatomy import resolve_mount, open_replay
import rca_g_arms_evidence as ev
from rca_g_cine_fit import preview, proj, sample

OFFSET = 54
VIEWS = (2, 3)


def acquire(args):
    args.extended = True
    code = resolve_mount(client.program(args, replay=True))
    marker = b'        elif extended and cmd == "ct" and not ids:'
    extra = b"""        elif extended and cmd == "arm_window" and ids == [2, 3]:
            def arm_frames():
                for k in (2,3):
                    ds=pixels(*cine[k])
                    arr=ds.pixel_array
                    if arr.shape!=((27 if k==2 else 36),512,512):
                        raise ValueError("Wrong detector")
                    if str(ds.get("BurnedInAnnotation","")).strip().upper() not in ("NO",""):
                        raise ValueError("Burned-in XA")
                    if str(ds.get("RecognizableVisualFeatures","")).strip().upper()=="YES":
                        raise ValueError("Recognizable XA")
                    for frame in arr:
                        # Same windowing as the prior review crop. Keep all four corners out.
                        mono=str(ds.PhotometricInterpretation)
                        if mono not in ("MONOCHROME1","MONOCHROME2"):raise ValueError("Grayscale expected")
                        original=frame.astype(np.float32)*(-1 if mono=="MONOCHROME1" else 1)
                        lo,hi=np.percentile(original[62:450,62:450],[0.4,99.6])
                        if hi-lo<1:raise ValueError("Flat image")
                        crop=np.clip((original[62:450,116:504]-lo)*232/(hi-lo)+10,0,255).astype("uint8")
                        crop[:98,334:]=0
                        crop[358:,334:]=0
                        im=Image.fromarray(crop)
                        im.thumbnail((240,240),Image.Resampling.LANCZOS if hasattr(Image,"Resampling") else Image.LANCZOS)
                        yield im.tobytes()
            write_bytes(arm_frames())
"""
    if code.count(marker) != 1:
        raise ValueError("Protocol mismatch")
    with open_replay(args, code.replace(marker, extra + marker)) as remote:
        client.request(remote, "arm_window", [2, 3])
        frames = client.receive(remote["stream"], 63 * 240 * 240, "u1", (63, 240, 240))
    frames = np.split(frames, [27])
    with np.load(args.artifacts / "rca_g_cine_01/input/xa.npz") as originals:
        for v, x in zip(VIEWS, frames):
            original = originals[f"s{v}"]
            col = np.arange(5, 198)
            ref = np.stack(
                [
                    np.interp(col + OFFSET * 240 / 388, np.arange(240), r)
                    for r in original[:, ::7].reshape(-1, 240)
                ]
            )
            test = x[:, ::7, 5:198].reshape(-1, len(col))
            corr = [
                np.corrcoef(a.ravel(), b.ravel())[0, 1]
                for a, b in zip(test.reshape(len(x), -1), ref.reshape(len(x), -1))
            ]
            print("Window", v, "min correlation", round(min(corr), 4), flush=True)
            if min(corr) < 0.93:
                raise ValueError("Unrelated XA window")
    return frames


def blocked(p):
    """Exclude corner masks and their resampling border in shifted coordinates."""
    return (p[..., 0] >= 450 - OFFSET - 2) & ((p[..., 1] < 162) | (p[..., 1] >= 418))


def projections(out):
    page = (out / "cine.html").read_text(encoding="utf8")
    tag = ",data="
    data, _ = json.JSONDecoder().raw_decode(page, page.index(tag) + len(tag))
    frames = data["frames"][::8]
    steps = [(int(z["s2"]), int(z["s3"])) for z in frames]
    if len(frames) != 36 or data["branches"][0]["root"] != 192:
        raise ValueError("Wrong movie or root")
    keys = ("p2", "p3")
    mains = np.stack(
        [proj.native(np.array([z[k] for z in frames])) for k in keys], axis=1
    )
    arms = {}
    for arm in data["branches"]:
        paths = []
        for key in keys:
            arr = np.frombuffer(base64.b64decode(arm[key]), "<f4").reshape(
                281, arm["n"], 2
            )
            paths.append(proj.native(arr[::8].astype(float)))
        paths = np.stack(paths, axis=1)
        np.testing.assert_allclose(paths[:, :, 0], mains[:, :, arm["root"]], atol=0.2)
        arms[arm["id"]] = (arm["root"], paths)
    return steps, arms, mains


def save_previews(out, frames):
    from rca_g_arms_view import shifted_images, shifted_support

    folder = out / "right"
    folder.mkdir(exist_ok=True)
    for v, a, n in zip(VIEWS, frames, (27, 36), strict=True):
        if a.shape != (n, 240, 240) or a.dtype != np.uint8:
            raise ValueError("Wrong preview dimensions")
        for k, img in enumerate(a, 1):
            Image.fromarray(img).save(folder / f"s{v}_{k}.png")
    # Wire up the optional alternate crop even when the source session is closed.
    page = out / "cine.html"
    t = page.read_text(encoding="utf8")
    start = t.index(",data=") + 6
    data, end = json.JSONDecoder().raw_decode(t, start)
    data["shifted"] = shifted_images(out)
    data["shiftedSupport"] = shifted_support(out)
    payload = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    pending = page.with_suffix(".pending")
    pending.write_text(t[:start] + payload + t[end:], encoding="utf8")
    pending.replace(page)


def render(img, main, path, filename):
    scale = 4
    panel = (
        Image.fromarray(img)
        .convert("RGB")
        .resize((240 * scale, 240 * scale), Image.Resampling.BICUBIC)
    )
    pen = ImageDraw.Draw(panel, "RGBA")
    edge = int((preview(449.5 - OFFSET) + 0.5) * scale)
    for y in range(0, 240, 8):
        pen.line((edge, y * scale, edge, (y + 4) * scale), (99, 242, 212, 200), scale)
    for line, color in ((main, (255, 229, 148, 205)), (path, (255, 127, 52, 220))):
        xy = (preview(line) + 0.5) * scale
        pen.line([tuple(a) for a in xy], color, scale + 1, joint="curve")
    x, y = (preview(path[0]) + 0.5) * scale
    r = scale * 3
    pen.ellipse((x - r, y - r, x + r, y + r), outline="white", width=scale)
    panel.resize((240, 240), Image.Resampling.LANCZOS).save(filename)


def analyze(out, batch, ids, scores):
    steps, arms, mains = projections(out)
    e = SimpleNamespace(segs={}, scores={}, marks={})
    shift = np.array([OFFSET, 0])
    with np.load(out.parent / "rca_g_cine_01/segments/segments.npz") as z:
        for i, v in enumerate(VIEWS):
            for t in set(s[i] for s in steps):
                e.scores[v, t] = np.zeros((240, 240), dtype=np.float32)
            for t, score in zip(ids[i], scores[i], strict=True):
                obs = sample(proj.native(z[f"s{v}_f{t}_line"]))
                e.segs[v, t] = dict(obs=obs - shift)
                e.scores[v, t] = score

    def evaluate(root, paths):
        coverage = {}
        for i, v in enumerate(VIEWS):
            tips = paths[:, i, -1]
            coverage[str(v)] = dict(
                detector=int(np.all((tips >= 0) & (tips <= 511), axis=1).sum()),
                original=int(proj.visible(tips).sum()),
                shifted=int(
                    (proj.visible(tips - shift) & ~blocked(tips - shift)).sum()
                ),
            )
        report = ev.check(e, steps, paths - shift, mains - shift, root, blocked=blocked)
        report.update(coverage=coverage, offset=OFFSET)
        return report

    report = evaluate(*arms["D1"])
    paths = arms["D1"][1]
    report["sides"] = {}
    for name, (root, line) in arms.items():
        if name == "D1":
            continue
        side = evaluate(root, line)
        report["sides"][name] = {
            key: side[key] for key in ("views", "both", "tail", "coverage")
        }
        print(name, side["coverage"], side["both"], side["tail"]["both"])
    # Always show the opening pair in the movie, irrespective of its score.
    j = 19
    for i, v in enumerate(VIEWS):
        image = batch[i][ids[i].index(steps[j][i])]
        render(
            image, mains[j, i] - shift, paths[j, i] - shift, out / f"window_s{v}.png"
        )
    selected = report.pop("rows")[j]
    report.update(example=dict(step=j + 1, **selected))
    (out / "window.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    print(
        "D1",
        report["coverage"],
        report["views"],
        report["both"],
        report["tail"],
        steps[j],
        flush=True,
    )


def run(args):
    import rca_validation_xa as xa

    out = args.artifacts.resolve() / "rca_g_arms_01"
    a = acquire(args)
    qc = json.loads((args.artifacts / "rca_g_cine_01/segments/qc.json").read_bytes())
    ids = [[int(t) for t, r in qc[str(v)].items() if r["ok"]] for v in VIEWS]
    batch = [x[np.asarray(idx) - 1] for x, idx in zip(a, ids)]
    scores = xa.infer(args.artifacts, batch)
    print("DeepSA done", flush=True)
    analyze(out, batch, ids, scores)
    save_previews(out, a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root", nargs="?", default="/__matching_g_study__")
    run(p.parse_args())
