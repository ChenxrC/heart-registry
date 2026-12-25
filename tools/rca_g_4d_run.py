"""Run the local G4D experiment from deidentified research artifacts."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import rca_g_cine_run as old
import rca_g_4d_fit as model
import rca_g_4d_view as viewer
import rca_g_4d_report as report

fit = model.fit
CORE = old.CORE
BOTH = (0, 1)


class Experiment:
    def __init__(self, artifacts, review):
        path = artifacts / "rca_g_cine_01"
        self.out = artifacts / "rca_g_4d_01"
        self.geo, cfg, _, self.marks, self.segs, data = old.read(path, review)
        self.x = self.geo.xyz_mm
        self.cams = cfg["cams"]
        self.dt = cfg["timing"]["2"]["dt"]
        self.prev = json.loads((path / "summary.json").read_bytes())
        if self.prev["n_images"] != [len(data["s2"]), len(data["s3"])]:
            raise ValueError("XA input changed")
        data.close()
        with np.load(self.out / "modes.npz") as z:
            self.fields = dict(z)
        self.modes = self.geo.physical_delta(self.fields["rca"])
        self.wall = self.geo.physical_delta(self.fields["wall"])
        with np.load(path / "segments/segments.npz") as z:
            self.scores = {(v, t): z[f"s{v}_f{t}_score"] for v, t in self.segs}

    def train(self, keys, weight, views=BOTH, frozen=None, check=False, lock_lag=False):
        items = {
            (k, v): (self.segs[v + 2, k[v]]["obs"], self.scores[v + 2, k[v]])
            for k in keys
            for v in views
        }
        marks = {k: self.marks[k] for k in keys if k in self.marks and len(views) == 2}
        if frozen is None:
            # Same confirmed inputs as old calibration, including in the extension.
            fn, cal = fit.calibrate(
                self.x, self.cams, old.frames_for(list(marks), self.segs), marks
            )
        else:
            fn, cal = frozen.fn, None
        sol = model.solve(
            self.x,
            self.modes,
            fn,
            items,
            marks,
            weight,
            frozen,
            check=check,
            lock_lag=lock_lag,
        )
        sol.stats.update(
            calibration=cal, train_pairs=keys, views=[v + 2 for v in views]
        )
        return sol

    def overlay(self, a):
        k = CORE[1]
        for v in BOTH:
            line = self.segs[2 + v, k[v]]["obs"]
            loss = model.drr.build(self.x, a.fn, v, self.scores[2 + v, k[v]], line)
            y = a.at(a.time(k, v))[0]
            for suffix, xyz in [("before", self.x), ("after", y)]:
                pred = loss.render(a.world(xyz))
                target = loss.target
                cyan = np.array([0.12, 0.90, 1.0])
                orange = np.array([1.0, 0.52, 0.14])
                rgb = target[:, :, None] * cyan + pred[:, :, None] * orange
                pixels = np.clip(255 * rgb, 0, 255).astype("u1")
                Image.fromarray(pixels).save(self.out / f"drr{v + 2}_{suffix}.png")

    def summarize(self, a, keys):
        lo = max(keys[0][0], keys[0][0] - a.lag)
        hi = min(keys[-1][0], keys[-1][0] - a.lag)
        steps = np.arange(round(8 * lo), round(8 * hi) + 1) / 8.0
        observations = [
            old.phase_at(keys, steps + v * a.lag, self.segs, v) for v in BOTH
        ]
        choices = []
        for ph, line in zip(
            (45, 57, 69), (self.x + self.modes[0], self.x, self.x + self.modes[1])
        ):
            static = a.project(line)
            errors = [
                old.mean_pair(
                    old.measure(static, (observations[0][i], observations[1][i]))
                )
                for i in range(len(steps))
            ]
            j = int(np.argmin(errors))
            choices.append(
                dict(
                    phase=ph,
                    s2=steps[j],
                    s3=steps[j] + 7 + a.lag,
                    mean=errors[j],
                    sample=j,
                )
            )
        best = min(choices, key=lambda s: s["mean"])
        frames = []
        for i, step in enumerate(steps):
            y, w, shift, _ = a.at(step + a.lag / 2)
            proj = a.project(y)
            frame = dict(
                delta=self.geo.display_delta(y - self.x),
                weights=w,
                organShift=self.geo.display_delta(shift),
            )
            for v in BOTH:
                side = str(v + 2)
                source = step + v * (7 + a.lag)
                frame["s" + side] = source
                frame["p" + side] = fit.preview(proj[v])
                line = observations[v][i]
                frame["c" + side] = fit.preview(line)
                if source == round(source):
                    frame["e" + side] = fit.score(proj[v], line)["mean"]
                    key = (round(source) - v * 7, round(source) + (1 - v) * 7)
                    if key in self.marks:
                        frame["f" + side] = fit.preview(self.marks[key][:, v])
            frames.append(frame)
        # Include all measurements for fit reporting. The movie covers only common support.
        rows = []
        weights = []
        for k in keys:
            weights.append(a.at(a.time(k, 0))[1].tolist())
            for v in BOTH:
                y = a.at(a.time(k, v))[0]
                obs = self.segs[v + 2, k[v]]
                sc = fit.score(a.project(y)[v], obs["obs"])
                rows.append(
                    dict(pair=k, view=v + 2, valid=float(obs["valid"].mean()), **sc)
                )
        times = np.arange(keys[0][0] * 8, keys[-1][0] * 8 + 1) / 8.0
        times = np.unique(np.r_[times, [a.time(k, v) for k in keys for v in BOTH]])
        y, w, shift, local = map(np.stack, zip(*(a.at(t) for t in times)))
        wall = self.x + np.einsum("ti,ijk->tjk", w, self.wall) + shift[:, None, :]
        qc = fit.audit(self.x, y)
        if qc["max_mm"] > 8 or qc["length_change_pct"] > 8:
            raise ValueError(f"Unsafe display bounds: {qc}")
        info = dict(
            n=len(keys),
            lag=a.lag,
            best=best,
            discrete_search=choices,
            fit=np.mean([r["mean"] for r in rows]),
            weights=weights,
            rows=rows,
            local_p95_mm=np.percentile(np.linalg.norm(y - wall, axis=2), 95),
            residual_p95_mm=np.percentile(np.linalg.norm(local, axis=2), 95),
            solver=a.stats,
            **qc,
        )
        print(
            "Clip",
            len(keys),
            best,
            "fit",
            info["fit"],
            "lag",
            a.lag,
            "limits",
            a.stats["at_bound"],
            flush=True,
        )
        return frames, info

    def movie(self, a, ext):
        wide = old.extended_pairs(self.segs)
        frames, core = self.summarize(a, CORE)
        extended, other = self.summarize(ext, wide)
        files = {
            str(v + 2): {
                k[v]: f"../rca_g_cine_01/images/s{v + 2}_{k[v]}.png" for k in wide
            }
            for v in BOTH
        }
        sel = core["best"]
        clips = [
            dict(start=0, end=len(frames) - 1, label="人工分叉段"),
            dict(
                start=len(frames),
                end=len(frames) + len(extended) - 1,
                label="扩展段 · 待核对",
            ),
        ]
        q2, q3 = map(fit.preview, a.project(self.x))
        for r in extended:
            r["q2"], r["q3"] = map(fit.preview, ext.project(self.x))
        data = dict(
            frames=frames + extended,
            best=sel["sample"],
            clips=clips,
            images=files,
            fps=8000 / self.dt,
            q2=q2,
            q3=q3,
            organModes={str(i): self.fields[f"organ{i}"] for i in range(1, 8)},
            rcaModes=self.fields["rca"],
            bestLabel="人工段 · 静态 CTA 最近",
            bestText=f"{sel['phase']}% · S2 {sel['s2']:g} / S3 {sel['s3']:g} · {sel['mean']:.2f} px",
            note="器官随三期 CTA 形变和整体位移运动，右冠另有局部修正。扩展段为候选匹配。往返慢放仅展示共同可见区间。",
        )
        viewer.build(self.out, data)
        self.overlay(a)
        return core, other


def validate(exp, main, weight, lock_lag=False):
    results = {k: [] for k in ("fit", "temporal", "opposite")}
    splits = []

    def collect(kind, a, k, v, t, clip=False):
        y = a.at(t)[0]
        p = a.project(y)
        obs = exp.segs[2 + v, k[v]]["obs"]
        scores = fit.score(p[v], obs)
        row = dict(
            s2=k[0],
            s3=k[1],
            view=v + 2,
            current=scores["mean"],
            p95=scores["p95"],
            visible=scores["visible"],
            lag=a.lag,
            clamped=bool(clip),
        )
        if kind == "opposite":
            pair = list(p)
            pair[1 - v] = a.project(a.at(k[0])[0])[1 - v]
            row["fork_px"] = fit.root_transfer(pair, exp.marks[k], 1 - v)
        static = fit.score(a.fn(exp.x)[v], obs)["mean"]
        row["static"] = static
        results[kind].append(row)

    for k in CORE:
        for v in BOTH:
            collect("fit", main, k, v, main.time(k, v))
    for k in CORE[1:-1]:
        train = [p for p in CORE if p != k]
        a = exp.train(train, weight, lock_lag=lock_lag)
        splits.append(a.stats)
        for v in BOTH:
            collect("temporal", a, k, v, a.time(k, v))
    for train, test in ((CORE[:2], CORE[2:]), (CORE[2:], CORE[:2])):
        anchor = exp.train(train, weight, lock_lag=lock_lag)
        splits.append(anchor.stats)
        for v in BOTH:
            a = exp.train(test, weight, views=(v,), frozen=anchor)
            splits.append(a.stats)
            for k in test:
                # Only source data available. Hold the nearest endpoint beyond support.
                observed_time = k[0] + (2 * v - 1) * a.lag
                t = np.clip(observed_time, test[0][0], test[-1][0])
                collect("opposite", a, k, 1 - v, t, t != observed_time)
    results["solvers"] = splits
    return results


def comparison(prev, res, control, fixed):
    table = {}
    for kind, source, name in [
        ("fit", "primary", "fit"),
        ("temporal", "temporal", "motion"),
        ("opposite", "blocked", "local"),
    ]:
        rows = res[kind]
        baseline = prev[source]["rows"]
        assert len(rows) == len(control[kind]) == len(baseline)
        for r, c, b, f in zip(rows, control[kind], baseline, fixed[kind], strict=True):
            target = b["target"] if kind == "opposite" else b["view"]
            assert (
                (r["s2"], r["s3"], r["view"])
                == (*b["pair"], target)
                == (c["s2"], c["s3"], c["view"])
            )

            def old_score(key):
                return b[key]["held"]["mean"] if kind == "opposite" else b[key]["mean"]

            if abs(r["static"] - old_score("static")) > 1.0e-3:
                raise ValueError("Different baseline camera or data")
            r.update(
                previous=old_score(name), no_drr=c["current"], fixed_lag=f["current"]
            )
        table[kind] = dict(
            rows=rows,
            **{
                key: float(np.mean([r[key] for r in rows]))
                for key in ("previous", "static", "current", "no_drr", "fixed_lag")
            },
        )
        if kind == "opposite":
            table[kind]["fork_mean"] = float(np.mean([r["fork_px"] for r in rows]))
        print(kind, {k: v for k, v in table[kind].items() if k != "rows"}, flush=True)
    return table


def excursion(exp, a, keys):
    """Maximum pairwise change over S2 measurements, excluding the camera correction."""
    fields = np.concatenate([exp.fields[f"organ{i}"] for i in range(1, 8)], axis=1)
    y, w, shift, _ = map(np.stack, zip(*(a.at(a.time(k, 0)) for k in keys)))
    stretch = np.zeros(fields.shape[1])
    move = 0.0
    for i in range(1, len(keys)):
        for j in range(i):
            diff = np.einsum("i,ijk->jk", w[i] - w[j], fields)
            stretch = np.maximum(
                stretch, np.linalg.norm(diff, axis=1) * exp.geo.scale_mm
            )
            move = max(move, float(np.linalg.norm(shift[i] - shift[j])))
    return dict(
        translation_range_mm=move,
        shape_p95_mm=np.percentile(stretch, 95),
        shape_max_mm=stretch.max(),
        shape_median_mm=np.median(stretch),
        second_difference_p95_mm=np.percentile(
            np.linalg.norm(np.diff(y, n=2, axis=0), axis=2), 95
        ),
    )


def stability(exp, main, expanded):
    """Exploratory results only. Keep the previously selected XA templates and pairs."""
    keys = old.extended_pairs(exp.segs)
    # Compare both solutions at identical acquisition indices in the CTA frame,
    # excluding the two shared-pose corrections. Compare vertex displacements too.
    vessel, organ, organ_only = [], [], []
    delta = np.concatenate([exp.fields[f"organ{i}"] for i in range(1, 8)], axis=1)
    for k in CORE:
        for v in BOTH:
            y, w, shift, _ = main.at(main.time(k, v))
            q, w2, shift2, _ = expanded.at(expanded.time(k, v))
            vessel.extend(np.linalg.norm(y - q, axis=1))
            local = exp.geo.physical_delta(np.einsum("k,knc->nc", w - w2, delta))
            organ.extend(np.linalg.norm(local + shift - shift2, axis=1))
            organ_only.extend(np.linalg.norm(local, axis=1))
    rows = []
    for k in keys[1:-1]:
        train = [p for p in keys if p != k]
        a = exp.train(train, 0.65)
        for v in BOTH:
            t = a.time(k, v)
            y = a.at(t)[0]
            line = exp.segs[v + 2, k[v]]["obs"]
            score = fit.score(a.project(y)[v], line)
            previous = fit.score(a.project(a.at(t - 1)[0])[v], line)
            rows.append(
                dict(
                    s2=k[0],
                    s3=k[1],
                    view=v + 2,
                    lag=a.lag,
                    at_bound=a.stats["at_bound"],
                    current=score["mean"],
                    previous_time=previous["mean"],
                    static=fit.score(a.fn(exp.x)[v], line)["mean"],
                    p95=score["p95"],
                )
            )
        print(
            "Omitted extension pair",
            k,
            [round(r["current"], 2) for r in rows[-2:]],
            flush=True,
        )
    return dict(
        rows=rows,
        core=excursion(exp, main, CORE),
        extended=excursion(exp, expanded, keys),
        vessel_p95_mm=np.percentile(vessel, 95),
        organ_p95_mm=np.percentile(organ, 95),
        shape_only_p95_mm=np.percentile(organ_only, 95),
        **{
            key: np.mean([r[key] for r in rows])
            for key in ("current", "previous_time", "static")
        },
    )


def run(artifacts, review):
    exp = Experiment(artifacts, review)
    a = exp.train(CORE, 0.65, check=True)
    ext = exp.train(old.extended_pairs(exp.segs), 0.65)
    core, extended = exp.movie(a, ext)
    print("Movie ready", flush=True)
    res = validate(exp, a, 0.65)
    null = exp.train(CORE, 0.0)
    control = validate(exp, null, 0.0)
    fixed_main = exp.train(CORE, 0.65, lock_lag=True)
    fixed = validate(exp, fixed_main, 0.65, lock_lag=True)
    table = comparison(exp.prev, res, control, fixed)
    table.update(
        n_images=exp.prev["n_images"],
        n_valid=exp.prev["n_valid"],
        dt_ms=exp.dt,
        core=core,
        extended=extended,
        stability=stability(exp, a, ext),
        solvers=res["solvers"],
        no_drr_solvers=[null.stats] + control["solvers"],
        fixed_lag_solvers=[fixed_main.stats] + fixed["solvers"],
    )
    (exp.out / "summary.json").write_text(
        json.dumps(
            table,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda a: np.asarray(a).tolist(),
        ),
        encoding="utf8",
    )
    report.build(exp.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--artifacts",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    p.add_argument(
        "--review", type=Path, default=Path.home() / "Downloads/rca_g_fork_review.json"
    )
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.artifacts.resolve(), args.review)
