"""Research QC for E interpolation support, recurrence, held-out motion and shared pose."""

import io
import json
from contextlib import redirect_stdout

import numpy as np
import rca_e_projection as pr
import rca_e_refine as ct
from rca_e_time import ANCHOR, CANDIDATES
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits


def projection_check(s):
    """Compare only within the 61-slice slab; surface support is internal."""
    pitch = s["pitch"]
    rows = {}
    for ph in (67, 74, 81):
        masks = ct.raster(s["artifacts"], ph)
        rows[str(ph)] = {}
        for name, path, mask in zip(
            ("trunk", "side"), (s["line"][ph], s["side"][ph]), masks
        ):
            curve = pr.dense(path, 0.18) / pitch
            curve[:, 0] -= s["start"]
            visible = np.all(
                (curve >= 0) & (curve <= np.asarray(mask.shape) - 1), axis=1
            )
            inside = curve[visible]
            if not len(inside):
                raise ValueError("Unverified path")
            support = mask[tuple(np.rint(inside).astype(int).T)]
            axis = ct.axes(mask, pitch)
            delta = cKDTree(inside * pitch).query(axis)[0]
            rows[str(ph)][name] = dict(
                visible=round(float(visible.mean()), 4),
                supported=round(float(support.mean()), 4),
                axis_to_trace_p95_mm=round(float(np.percentile(delta, 95)), 4),
            )
    d = []
    for cut, m in s["proposals"].items():
        if cut == 150:
            continue
        a = s["line"][74]
        alt = ct.tube.recenter(s["vol"][74], pitch, m[: len(a)])
        di = np.r_[cKDTree(alt).query(a)[0], cKDTree(a).query(alt)[0]]
        d.append(float(np.percentile(di, 95)))
    return dict(
        length_mm=round(ct.length(s["line"][74]), 3),
        from_outlines_mm=round(ct.length(s["template"]), 3),
        trunk_alt_cuts=len(d),
        threshold_max_p95_mm=round(max(d), 4),
        raster=rows,
        ct_source="outline_and_cropped_cta_retrace",
    )


def center_distance(a, b):
    x, y = [np.vstack([pr.dense(seg, 1.25) for seg in q]) for q in (a, b)]
    return float((cKDTree(x).query(y)[0].mean() + cKDTree(y).query(x)[0].mean()) / 2)


def test_lag(rows):
    """Compare accepted centre lines at adjacent candidate recurrence lags."""
    result = {}
    for lag in (6, 7, 8):
        d = [
            center_distance(a["native"], b["native"])
            for a, b in zip(rows, rows[lag:])
            if a["ok"] and b["ok"]
        ]
        result[str(lag)] = dict(
            n=len(d), median_px=round(float(np.median(d)), 3) if d else None
        )
    # Paired control has identical starting frames, sometimes very few.
    errors = []
    for j in range(len(rows) - 8):
        if rows[j]["ok"] and all(rows[j + k]["ok"] for k in (6, 7, 8)):
            errors.append(
                [
                    center_distance(rows[j]["native"], rows[j + k]["native"])
                    for k in (6, 7, 8)
                ]
            )
    result["paired"] = dict(
        n=len(errors),
        seven_smallest=sum(a > b < c for a, b, c in errors),
        mean_px=np.round(np.mean(errors, axis=0), 3).tolist() if errors else [],
    )
    return result


def chain(tracks, lag=7):
    """Identify complete three-visit groups by timestamps alone."""
    pairs = set(tracks)
    return [
        [(i + k * lag, j + k * lag) for k in range(3)]
        for i, j in sorted(pairs)
        if (i + lag, j + lag) in pairs and (i + 2 * lag, j + 2 * lag) in pairs
    ]


def train_global(paths, cams, training, allow_offset):
    """One shared pose for repeated XA images at the same hypothesized phase.

    Repeated measurements from each camera receive equal weight. The only
    optional detector correction is one constant S5 translation per experiment.
    """
    if len(training) < 2:
        raise ValueError("Need repeated observations")
    targets = [
        [np.vstack([pr.dense(z, 3.0) for z in parts]) for parts in views]
        for views in training
    ]
    bounds = np.array(
        [85, 85, 90, 0.48, 0.48, 0.48] + ([75, 75] if allow_offset else [])
    )

    def predict(z, line):
        q = Rotation.from_rotvec(z[3:6]).apply(line) + z[:3]
        return [
            pr.project(q, cam) + (z[6:] if i and allow_offset else 0.0)
            for i, cam in enumerate(cams)
        ]

    def cost(z, line):
        pred = predict(z, line)
        terms = []
        for ps in targets:
            for p, o in zip(pred, ps):
                margin = np.minimum(p - 62, 449 - p).min(1)
                weight = 0.05 + 0.95 / (1 + np.exp(-np.clip((margin - 3) / 3, -25, 25)))
                terms.extend(
                    [
                        (pr.soft_nearest(p, o) * weight[:, None]).ravel(),
                        (pr.soft_nearest(o, p) * np.sqrt(len(p) / len(o))).ravel(),
                    ]
                )
        terms.extend([z[:3] * 0.75, z[3:6] * 95, z[6:] * 2.2] * len(targets))
        return np.concatenate(terms)

    def solve(phase):
        line = paths[phase]
        a, b = [], []
        for i, c in enumerate(cams):
            p = pr.project(line, c)
            a.append(
                np.column_stack(
                    [(pr.project(line + e, c) - p).mean(0) for e in np.eye(3)]
                )
            )
            b.append(np.mean([v[i].mean(0) for v in targets], axis=0) - p.mean(0))
        guess = np.zeros_like(bounds)
        guess[:3] = np.linalg.lstsq(
            np.vstack(a + [0.65 * np.eye(3)]),
            np.r_[np.concatenate(b), np.zeros(3)],
            rcond=None,
        )[0]
        res = least_squares(
            cost,
            guess.clip(-0.9 * bounds, 0.9 * bounds),
            args=(line,),
            bounds=(-bounds, bounds),
            loss="soft_l1",
            f_scale=9.0,
            xtol=2e-6,
            ftol=2e-6,
            max_nfev=100,
        )
        return (
            res.cost,
            phase,
            lambda line: predict(res.x, line),
            dict(
                converged=bool(res.success),
                at_bound=bool((abs(res.x) > 0.985 * bounds).any()),
                shift_norm_px=round(float(np.linalg.norm(res.x[6:])), 2),
            ),
        )

    fits = [solve(k) for k in range(67, 82)]
    return [
        min((x for x in fits if x[1] in domain), key=lambda x: (x[0], abs(x[1] - 74)))
        for domain in ((74,), (67, 74, 81), range(67, 82))
    ]


def test_shared(s):
    import rca_e_time_fit as study

    groups = []
    for visits in chain(s["robust"]):
        seen = visits[:-1]
        target = visits[-1]
        training = [study.obs(s, pair) for pair in seen]
        group = dict(frames=visits)
        for key, shift in (("shared", False), ("adjusted", True)):
            models = train_global(s["paths"], s["cams"], training, shift)
            group[key] = {}
            for name, (_, ph, fn, info) in zip(("fixed", "real", "joint"), models):
                held = study.evaluate(s, target, fn, ph)
                group[key][name] = dict(
                    phase=ph,
                    fit=round(
                        float(
                            np.mean(
                                [
                                    study.mean(study.evaluate(s, pair, fn, ph))
                                    for pair in seen
                                ]
                            )
                        ),
                        4,
                    ),
                    test=study.errors(held),
                    mean=study.mean(held),
                    **info,
                )
        groups.append(group)
    return groups


def motion_check(s):
    """Fit each reference at 74%, then compare motion on adjacent raw images."""
    import rca_e_short_motion as short
    import rca_e_time_fit as study

    dtw = json.loads((s["artifacts"] / "rca_e_cine_61/summary.json").read_bytes())[
        "dtw"
    ]
    results = []
    for pair in (ANCHOR, *CANDIDATES):
        if pair != ANCHOR and pair not in s["robust"]:
            continue
        _, _, fn, info = study.fit_one(s, pair, 74, True)
        local = dict(
            dtw=dtw,
            models={"adjusted": fn},
            xyz=s["xyz"],
            xa=([s["tracks"][i][j - 1]["lines"] for i, j in enumerate(pair)],),
            short_frames=np.stack(
                [s["frames"][i][j - 3 : j + 2] for i, j in enumerate(pair)]
            ),
        )
        with redirect_stdout(io.StringIO()):
            res = short.measure(local)
        metrics = {}
        for k in ("S4", "S5"):
            v = res[k]
            metrics[k] = {
                key: v.get(key, dict(status=v.get("status"))) for key in ("17", "ncc")
            }
        results.append(dict(frames=pair, metrics=metrics, **info))
    return results


def audit(s):
    with threadpool_limits(limits=1):
        record = dict(
            reconstruction=projection_check(s),
            lag=[test_lag(rows) for rows in s["tracks"]],
            common_pose=test_shared(s),
            motion=motion_check(s),
        )
    print(record["reconstruction"], record["lag"], record["common_pose"], flush=True)
    for m in record["motion"]:
        print(
            m["frames"],
            [
                (
                    d["17"].get("supported"),
                    d["17"].get("estimate_mae_px"),
                    d["17"].get("static_mae_px"),
                )
                for d in m["metrics"].values()
            ],
            flush=True,
        )
    return record
