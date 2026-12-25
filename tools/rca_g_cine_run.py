"""Build the local G study, with observed-frame evaluation distinct from the movie."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

import rca_g_cine_fit as fit
from rca_g_cine_geometry import load_geometry
import rca_g_cine_view as viewer
import rca_g_cine_report as report

CORE = [(12 + i, 19 + i) for i in range(4)]
DIV = 8


def read(folder, review):
    cfg = json.loads((folder / "input/setup.json").read_bytes())
    if cfg["matches"]["consensus"][:4] != [list(k) for k in CORE]:
        raise ValueError("Wrong DTW pairing")
    if any(abs(cfg["timing"][str(k)]["dt"] - 133.333) > 0.01 for k in (2, 3)):
        raise ValueError("Unexpected time interval")
    labels = json.loads(review.read_text(encoding="utf-8-sig"))
    confirmed, counts = fit.manual.parse(labels, CORE)
    if counts["same"] != 8:
        raise ValueError("Expected both confirmed forks in each pair")
    roots = {p: np.stack(list(confirmed[p].values())) for p in CORE}
    geo = load_geometry(folder.parent / "rca_route_01")
    raw = np.load(folder / "input/xa.npz")
    segs = {}
    with np.load(folder / "segments/segments.npz", allow_pickle=False) as npz:
        for v, n in [(2, 27), (3, 36)]:
            for t in range(1, n + 1):
                stem = f"s{v}_f{t}_"
                if stem + "ok" not in npz or not bool(npz[stem + "ok"]):
                    continue
                row = {
                    name: npz[stem + name]
                    for name in ("line", "full", "lo", "hi", "valid")
                }
                row["obs"] = fit.sample(fit.proj.native(row["line"]))
                row["full"] = fit.proj.native(row["full"])
                segs[v, t] = row
    return geo, cfg, labels, roots, segs, raw


def frames_for(pairs, segs):
    return {
        p: np.stack([segs[v + 2, t]["obs"] for v, t in enumerate(p)]) for p in pairs
    }


def selection(rows, indices):
    return {k: rows[k] for k in indices}


def stats(rows):
    z = np.asarray(rows, float)
    return dict(
        n=len(z),
        mean=float(z.mean()),
        median=float(np.median(z)),
        p95=float(np.percentile(z, 95)),
        maximum=float(z.max()),
    )


def save_check(checks, kind, k, v, observed, marks, static, predicted):
    """Deidentified preview overlay for a real held image, isolated from fitting."""
    checks.append(
        dict(
            kind=kind,
            pair=k,
            view=v + 2,
            obs=fit.preview(observed).round(3).tolist(),
            forks=fit.preview(marks[:, v]).round(3).tolist(),
            static=fit.preview(static).round(3).tolist(),
            predicted=fit.preview(predicted).round(3).tolist(),
        )
    )


def block_validation(x, cams, obs, forks, checks):
    """Train on one half of the four paired times. Only one side of each test time is visible."""
    rows = []
    for train, test in ((CORE[:2], CORE[2:]), (CORE[2:], CORE[:2])):
        fn, cal = fit.calibrate(x, cams, selection(obs, train), selection(forks, train))
        for v in (0, 1):
            # No held curve, target mark or test-time correspondence enters the model.
            source = {k: [obs[k][v]] for k in test}
            shift, _ = fit.solve(x, fn, source, {}, (v,), "shift")
            local, diagnostic = fit.solve(x, fn, source, {}, (v,))
            for j, k in enumerate(test):
                row = dict(
                    pair=k,
                    source=v + 2,
                    target=3 - v,
                    train=train,
                    calibration=cal,
                    flags=diagnostic["at_bound"],
                )
                for name, xyz in [
                    ("static", x),
                    ("shift", shift[j]),
                    ("local", local[j]),
                ]:
                    q = fn(xyz)
                    row[name] = dict(
                        fit=fit.score(q[v], obs[k][v]),
                        held=fit.score(q[1 - v], obs[k][1 - v]),
                        fork_transfer=fit.root_transfer(q, forks[k], v),
                    )
                save_check(
                    checks,
                    "opposite",
                    k,
                    1 - v,
                    obs[k][1 - v],
                    forks[k],
                    fn(x)[1 - v],
                    fn(local[j])[1 - v],
                )
                rows.append(row)

    def summary(name):
        scores = [row[name]["held"] for row in rows]
        return dict(
            held=stats([r["mean"] for r in scores]),
            by_target={
                str(side): stats(
                    [r[name]["held"]["mean"] for r in rows if r["target"] == side]
                )
                for side in [2, 3]
            },
            fit=stats([r[name]["fit"]["mean"] for r in rows]),
            fork_transfer=stats([e for r in rows for e in r[name]["fork_transfer"]]),
            min_visible=min(r["visible"] for r in scores),
            mean_point_p95=float(np.mean([r["p95"] for r in scores])),
        )

    return dict(
        rows=rows, **{name: summary(name) for name in ("static", "shift", "local")}
    )


def temporal_validation(x, cams, obs, forks, test_times, checks):
    """Omit both images and both roots, then interpolate 3D at their missing time."""
    rows = []
    for k in test_times:
        train = {p: lines for p, lines in obs.items() if p != k}
        anchors = {p: marks for p, marks in forks.items() if p in train}
        fn, cal = fit.calibrate(x, cams, selection(train, anchors), anchors)
        curves, diag = fit.solve(x, fn, train, anchors)
        shift, _ = fit.solve(x, fn, train, anchors, mode="shift")
        times = [t[0] for t in train]
        y = fit.interpolate(times, curves, k[0])
        before = curves[times.index(k[0] - 1)]
        after = curves[times.index(k[0] + 1)]
        for v in (0, 1):
            row = dict(
                pair=k,
                view=2 + v,
                train=list(train),
                calibration=cal,
                flags=diag["at_bound"],
            )
            for name, xyz in [
                ("static", x),
                ("previous", before),
                ("linear", 0.5 * (before + after)),
                ("shift", fit.interpolate(times, shift, k[0])),
                ("motion", y),
            ]:
                row[name] = fit.score(fn(xyz)[v], obs[k][v])
            save_check(
                checks, "temporal", k, v, obs[k][v], forks[k], fn(x)[v], fn(y)[v]
            )
            rows.append(row)
    return dict(
        rows=rows,
        **{
            name: stats([r[name]["mean"] for r in rows])
            for name in ("static", "previous", "linear", "shift", "motion")
        },
    )


def phase_at(knots, times, segs, v):
    """Map each observed path to a common template coordinate before PCHIP.

    Keep point identity in the shared trunk, adjust the two end stretches
    to reach the visible endpoints of each frame. Never sample a missing end.
    """
    rows = [segs[v + 2, k[v]] for k in knots]
    lo = max(float(r["lo"]) for r in rows) + 0.035
    hi = min(float(r["hi"]) for r in rows) - 0.035
    if hi - lo < 0.48:
        raise ValueError("Insufficient common template support")
    pts = []
    for r in rows:
        grid = np.r_[
            np.linspace(float(r["lo"]), lo, 18, endpoint=False),
            np.linspace(lo, hi, 157),
            np.linspace(hi, float(r["hi"]), 19)[1:],
        ]
        uv = np.column_stack(
            [np.interp(grid, np.linspace(0, 1, len(col)), col) for col in r["full"].T]
        )
        pts.append(uv)
    blend = fit.interpolate([k[0] for k in knots], pts, times)
    out = np.stack([fit.sample(line) for line in blend])
    # Measured moments always display and score exactly the original XA path.
    for i, t in enumerate(times):
        if t == round(t):
            out[i] = segs[v + 2, int(t) + v * 7]["obs"]
    return out


def measure(q, observations):
    return [fit.score(qv, line) for qv, line in zip(q, observations, strict=True)]


def mean_pair(row):
    return sum(r["mean"] for r in row) * 0.5


def phase_search(x, fn, knots, segs):
    ts = np.arange(knots[0][0] * DIV, knots[-1][0] * DIV + 1) / DIV
    q = fn(x)
    blend = np.stack([phase_at(knots, ts, segs, v) for v in range(2)], axis=1)
    plain = fit.interpolate(
        [k[0] for k in knots], list(frames_for(knots, segs).values()), ts
    )
    search = []
    for t, obs, alt in zip(ts, blend, plain, strict=True):
        sc = measure(q, obs)
        search.append(
            dict(
                s2=t,
                s3=t + 7,
                mean=mean_pair(sc),
                s2_px=sc[0]["mean"],
                s3_px=sc[1]["mean"],
                simple_arc_px=mean_pair(measure(q, alt)),
            )
        )
    best = min(range(len(ts)), key=lambda i: search[i]["mean"])
    nearest = min(search[::DIV], key=lambda r: r["mean"])
    alt = min(search, key=lambda r: r["simple_arc_px"])
    # Sensitivity only. Never shift a test curve to improve its reported residual.
    lag = []
    for offset in (-DIV // 2, 0, DIV // 2):
        valid = [i for i in range(len(ts)) if 0 <= i + offset < len(ts)]
        k = min(valid, key=lambda i: search[i]["s2_px"] + search[i + offset]["s3_px"])
        lag.append(
            dict(
                s2=ts[k],
                s3=ts[k + offset] + 7,
                offset=offset / DIV,
                mean=(search[k]["s2_px"] + search[k + offset]["s3_px"]) * 0.5,
            )
        )
    return (
        ts,
        blend,
        best,
        dict(grid=search, best=search[best], observed=nearest, simple=alt, lag=lag),
    )


def motion_clip(x, fn, obs, marks, segs, geo):
    pairs = list(obs)
    ts, obs_t, best, search = phase_search(x, fn, pairs, segs)
    curves, flags = fit.solve(x, fn, obs, marks)
    dense = fit.interpolate([p[0] for p in pairs], curves, ts)
    quality = fit.audit(x, dense)
    if quality["max_mm"] > 8 or quality["length_change_pct"] > 8:
        raise ValueError("Check interpolated 3D constraints")
    frames = []
    measured = []
    for i, (t, y, curves_t) in enumerate(zip(ts, dense, obs_t, strict=True)):
        q = fn(y)
        scores = measure(q, curves_t)
        frame = dict(delta=geo.display_delta(y - x), measured=t == round(t))
        key = (int(t), int(t + 7))
        for v in range(2):
            k = str(v + 2)
            frame["s" + k] = float(t + v * 7)
            frame["p" + k] = fit.preview(q[v])
            frame["c" + k] = fit.preview(curves_t[v])
            frame["e" + k] = scores[v]["mean"]
            if frame["measured"] and key in marks:
                frame["f" + k] = fit.preview(marks[key][:, v])
        frames.append(frame)
        search["grid"][i]["post"] = mean_pair(scores)
        if not frame["measured"]:
            continue
        baseline = measure(fn(x), curves_t)
        for v in range(2):
            measured.append(
                dict(
                    pair=key,
                    view=v + 2,
                    static=baseline[v],
                    fit=scores[v],
                    supported=float(segs[v + 2, key[v]]["valid"].mean()),
                )
            )
    return (
        frames,
        best,
        dict(
            rows=measured,
            search=search,
            static=stats([r["static"]["mean"] for r in measured]),
            fitted=stats([r["fit"]["mean"] for r in measured]),
            mean_point_p95=float(np.mean([r["fit"]["p95"] for r in measured])),
            min_visible=min(r["fit"]["visible"] for r in measured),
            geometry=quality,
            measured=flags,
        ),
    )


def extended_pairs(segs):
    # Check neighbours with the same lag. Never join the late washout to these clips.
    left, right = 12, 15

    def available(t):
        return (2, t) in segs and (3, t + 7) in segs

    while left > 8 and available(left - 1):
        left -= 1
    while right < 16 and available(right + 1):
        right += 1
    return [(t, t + 7) for t in range(left, right + 1)]


def run(folder, review):
    start = perf_counter()
    geo, cfg, labels, marks, segs, raw = read(folder, review)
    x = geo.xyz_mm
    obs = frames_for(CORE, segs)
    cams = cfg["cams"]
    fn, cal = fit.calibrate(x, cams, obs, marks)
    frames, best, primary = motion_clip(x, fn, obs, marks, segs, geo)
    summary = dict(
        primary=primary,
        calibration=cal,
        epipolar=fit.manual.report(labels, CORE, cams),
        n_images=[len(a) for a in [raw["s2"], raw["s3"]]],
        dt_ms=cfg["timing"]["2"]["dt"],
        consensus=cfg["matches"]["consensus"],
        n_valid=[sum(k == v for k, _ in segs) for v in (2, 3)],
    )
    print("Core", primary["search"]["best"], primary["fitted"], flush=True)
    windows = [dict(start=0, end=len(frames) - 1, label="人工分叉段")]
    extra = extended_pairs(segs)
    if len(extra) > len(CORE):
        additional = frames_for(extra, segs)
        wide, _, summary["extension"] = motion_clip(x, fn, additional, marks, segs, geo)
        windows.append(
            dict(
                start=len(frames),
                end=len(frames) + len(wide) - 1,
                label="扩展段 · 待核对",
            )
        )
        frames.extend(wide)
    files = {"2": {}, "3": {}}
    (folder / "images").mkdir(exist_ok=True)
    for pair in extra:
        for v, t in zip(("2", "3"), pair, strict=True):
            path = f"images/s{v}_{t}.png"
            Image.fromarray(raw["s" + v][t - 1]).save(folder / path)
            files[v][t] = path
    q2, q3 = fn(x)
    sel = primary["search"]["best"]
    data = dict(
        frames=frames,
        best=best,
        clips=windows,
        images=files,
        report="index.html",
        fps=DIV * 1000 / cfg["timing"]["2"]["dt"],
        q2=fit.preview(q2),
        q3=fit.preview(q3),
        bestLabel="人工段 · CTA 最接近时刻",
        bestText=f"S2 {sel['s2']:g} / S3 {sel['s3']:g} · 静态 {sel['mean']:.2f} px",
        note="器官固定，黄色右冠随双视角拟合运动。扩展段沿用帧差，未经人工确认。往返慢放不代表完整心动周期。",
    )
    viewer.build(folder, data)
    print(
        "Cine built", len(frames), windows, round(perf_counter() - start, 1), flush=True
    )
    checks = []
    summary["blocked"] = block_validation(x, cams, obs, marks, checks)
    print("Held", summary["blocked"]["local"]["held"], flush=True)
    summary["temporal"] = temporal_validation(x, cams, obs, marks, CORE[1:-1], checks)
    print("Time", summary["temporal"]["motion"], flush=True)
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf8",
    )
    (folder / "checks.json").write_text(
        json.dumps(checks, allow_nan=False, separators=(",", ":")), encoding="utf8"
    )
    report.build(folder)
    print("Done", round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.folder, args.review)
