"""Replay all 63 local previews, the 972 candidates and the paired 3D clips."""

from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

import rca_g_coupled_fit as m
import rca_g_coupled_path as scan
import rca_g_coupled_view as viewer
import rca_g_coupled_all as allpage
from rca_g_coupled_validation import export

fit = m.fit


def long_clip(e, sol, pairs, view=None):
    # For paired display, use DTW steps, not milliseconds. For single-view
    # display, time is the specified acquisition's own frame number.
    sr = np.arange(8 * (len(pairs) - 1) + 1) / 8.0
    times = sr + 1 - (7 if view == 1 else 0)
    stamps = np.column_stack(
        [np.interp(sr, np.arange(len(pairs)), col) for col in np.asarray(pairs).T]
    )
    frames = []
    for i, (t, pair) in enumerate(zip(times, stamps)):
        r = {}
        y, w, shift, _ = sol.at(t)
        q = sol.project(y)
        r.update(
            delta=e.geo.display_delta(y - e.x),
            weights=w,
            organShift=e.geo.display_delta(shift),
        )
        weak = []
        for v, frame in enumerate(pair):
            s = str(2 + v)
            real = i % 8 == 0 and frame == round(frame)
            r["s" + s] = float(frame)
            r["p" + s] = fit.preview(q[v])
            r["measured" + s] = real
            t0 = int(np.floor(frame + 0.5))
            if (v + 2, t0) not in e.segs:
                weak.append("S" + s)
            elif real:
                r["c" + s] = fit.preview(e.segs[v + 2, t0]["obs"])
                r["e" + s] = scan.metric(e, v, t0, q[v])
                key = m.key(v, t0)
                if key in e.marks:
                    r["f" + s] = fit.preview(e.marks[key][:, v])
        tag = "双侧联合" if view is None else f"S{view + 2} 单侧驱动"
        r["status"] = tag + (
            " · " + " / ".join(weak) + " 主干未通过" if weak else " · 两侧主干通过"
        )
        frames.append(r)
    e.elastic_frames(sol, frames, times)
    return frames


def movie(e, a, wide, one, paired, data):
    core, info = e.summarize(a, m.CORE)
    extra, ext = e.summarize(wide, e.wide)
    for sol, clip in [(a, core), (wide, extra)]:
        e.elastic_frames(sol, clip, np.array([f["s2"] + sol.lag / 2 for f in clip]))
    ref = wide.project(e.x)
    for row in extra:
        row["q2"], row["q3"] = map(fit.preview, ref)
    groups = [("核心 · 4 对", core), ("扩展 · 9 对", extra)]
    for v, s in enumerate(("2", "3")):
        pairs = [
            (r["frame"], r["matched"]) if not v else (r["matched"], r["frame"])
            for r in data["views"][s]
        ]
        groups.append((f"S{s} · {len(pairs)} 帧", long_clip(e, one[v], pairs, v)))
    groups.append(("全帧联合 · DTW", long_clip(e, paired, data["path"])))
    frames = []
    clips = []
    for name, clip in groups:
        clips.append(
            dict(start=len(frames), end=len(frames) + len(clip) - 1, label=name)
        )
        frames.extend(clip)
    files = {s: {r["frame"]: r["image"] for r in data["views"][s]} for s in ("2", "3")}
    sel = info["best"]
    display = dict(
        frames=frames,
        best=sel["sample"],
        clips=clips,
        images=files,
        fps=8000 / e.dt,
        q2=data["static"]["2"],
        q3=data["static"]["3"],
        organModes={str(i): e.fields[f"organ{i}"] for i in range(1, 8)},
        rcaModes=e.fields["rca"],
        elasticModes=e.solid.modes,
        wallProbes=e.solid.probes,
        bestLabel="核心段 · 静态 CTA 最近",
        bestText=f"{sel['phase']}% · S2 {sel['s2']:g} / S3 {sel['s3']:g} · {sel['mean']:.2f} px",
        note="全帧路径强制覆盖两路 XA，包含重复帧和弱信号。三维心脏运动来自模型推断，未用 ECG 验证。",
    )
    viewer.build(e.out, display)
    print("Built movie", clips, flush=True)
    return info, ext


def checks(e, a, wide, one, paired, data, stats, info, ext):
    physical = {}
    for name, sol, t in [
        ("core", a, np.arange(12.0, 15.01, 0.125)),
        ("extended", wide, np.arange(8.0, 16.01, 0.125)),
        ("joint", paired, np.arange(1, len(data["path"]) + 1)),
        ("s2", one[0], np.arange(1, 28)),
        ("s3", one[1], np.arange(1, 37) - 7),
    ]:
        physical[name] = e.physical(sol, t)
        print(
            name,
            physical[name]["residual_det"],
            physical[name]["normal_reversals"],
            flush=True,
        )
    stats.update(
        geometry=physical,
        core=info,
        extended=ext,
        solvers=[x.stats for x in [a, wide, *one, paired]],
    )
    export(e.out / "sequence.json", stats)


def run(e):
    a = e.train(m.CORE, check=True)
    wide = e.train(e.wide)
    one = [e.full(v, a) for v in (0, 1)]
    paired, data, stats = scan.projection_table(e, a, wide, one)
    allpage.build(e.out, data)
    info, ext = movie(e, a, wide, one, paired, data)
    checks(e, a, wide, one, paired, data, stats, info, ext)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(
            m.Study(
                Path(__file__).resolve().parents[2] / "artifacts",
                Path.home() / "Downloads/rca_g_fork_review.json",
            )
        )
