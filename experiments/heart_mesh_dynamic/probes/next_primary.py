"""Fixed-camera inter-exposure motion, calibrated by middle-arc data only."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ctdr_pipeline.heart_mesh_motion import exposure as ex
from ctdr_pipeline.heart_mesh_motion import fixed_vessel as fv
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json

from .fixed_inputs import Inputs, local
from .fixed_motion import contact_stats, read_stage
from .fixed_rca import corrected, trace
from .rca_surface import branch_fit


def smooth(mid):
    return gaussian_filter1d(mid, 4, axis=1, mode="nearest")


def folds(cams, curves, raw, xy):
    """Evaluate a trend learned without pair i. Evaluate interpolation without either image of i."""
    rows = []
    for i in range(len(raw)):
        delta, _ = ex.infer(cams, xy, omit=i)
        item = {}
        for k, off in [("zero", np.zeros_like(delta)), ("drift", delta)]:
            # Fit on neighbours only before reconstructing the test pair.
            if 0 < i < len(raw) - 1:
                nb = [i - 1, i + 1]
                mids = ex.refit(cams, [curves[j] for j in nb], off[nb])[0]
                estimate = smooth(mids).mean(0, keepdims=True)
                item[k + "_prediction"] = ex.score(cams, estimate, off[[i]], [raw[i]])[0]["mean_px"]
            mid = ex.refit(cams, [curves[i]], off[[i]])[0]
            path = smooth(mid)
            item[k + "_refit"] = ex.score(cams, path, off[[i]], [raw[i]])[0]["mean_px"]
        rows.append(item)
    return dict(
        rows=rows, means={k: np.mean([v[k] for v in rows if k in v], axis=0).tolist() for k in rows[1]}
    )


def compare(cams, curves, raw, xy):
    shift, evidence = ex.infer(cams, xy)
    out = {}
    cache = {}
    for key, delta in [("zero", 0 * shift), ("drift", shift)]:
        mid, ordered, gaps = ex.refit(cams, curves, delta)
        paths = smooth(mid)
        metrics, proj, err = ex.score(cams, paths, delta, raw)
        metrics["mean_gap_mm"] = float(gaps.mean())
        metrics["outside_band_mean_px"] = np.mean(
            err[
                :,
                :,
                (np.linspace(0, 1, paths.shape[1]) < 0.38) | (np.linspace(0, 1, paths.shape[1]) > 0.54),
            ],
            axis=(0, 2),
        ).tolist()
        out[key] = metrics
        cache[key] = dict(paths=paths, xy=ordered, err=err, delta=delta, gaps=gaps, projection=proj)
    out["reference"], reference, err = ex.score(cams, cache["drift"]["paths"], shift * 0, raw)
    cache["reference"] = dict(
        paths=cache["drift"]["paths"], err=err, projection=reference, delta=shift * 0
    )
    out.update(
        evidence_mm=evidence.tolist(),
        drift_mm=(shift @ ex.axis(cams)).tolist(),
        hold=folds(cams, curves, raw, xy),
    )
    return out, cache


def sides(d, cams, stereo, pairs, masks):
    result = {}
    for tag, window in local.hint("branches").items():
        result[tag] = {}
        for frame, hints in window.items():
            t = int(frame) - 18
            c = ex.effective(cams, stereo["delta"][t])
            branches = []
            for k, i in enumerate(pairs[t]):
                center, mask = masks[k]
                x = pv.trace_trunk(center[i], mask[i], hints[k])
                for name in ["xy", "smoothed"]:
                    x[name] = corrected(x[name], d.offset[k + 1][i], True)
                branches.append(x)
            xyz, index, stats = branch_fit(c, stereo["paths"][t], branches)
            metrics, proj, _ = fv.summarize(c, xyz[None], [[p["xy"] for p in branches]])
            uv = [
                fv.pixels(a, True) + d.offset[k + 1][i]
                for k, (a, i) in enumerate(zip(proj[0], pairs[t]))
            ]
            np.testing.assert_allclose(
                stereo["projection"][t, :, index], np.asarray(uv)[:, 0], atol=1e-5
            )
            result[tag][frame] = dict(
                root=index,
                curve=xyz.tolist(),
                projection=np.array(uv).tolist(),
                score=stats,
                mean_px=metrics["mean_px"],
            )
    return result


def run(static, rca, motion, out):
    d = Inputs()
    s, cp = read_stage(d, static)
    pin = d.load(rca / "checkpoint.json")
    base = d.archive(rca / "paths.npz", pin["paths.npz"])
    mr, mp = read_stage(d, motion)
    if (
        mr["static_input_sha"] != cp["report.json"]
        or mr["paths_hash"] != pin["paths.npz"]
        or not s["reflect_x"]
    ):
        raise ValueError("Different prior reconstruction")
    heart = d.archive(motion / "surfaces.npz", mp["surfaces.npz"])
    cams = [CameraData(**s["views"][str(k)]["camera"]) for k in [1, 2]]
    tr, phase, masks = trace(d)

    def observations(pairs, key):
        return [
            [corrected(tr[a][i][key], d.offset[a + 1][i], True) for a, i in enumerate(pair)]
            for pair in pairs
        ]

    pairs = base["pairs"]
    raw, curves = [observations(pairs, key) for key in ("xy", "smoothed")]
    metrics, cache = compare(cams, curves, raw, base["xy"])
    print("drift", metrics["drift_mm"], metrics["hold"]["means"], flush=True)
    # Observe model transfer to other plausible phase offsets without changing the original pairs.
    extra = {}
    for key in ["alternative", "equal_index"]:
        r = phase[key]
        times = np.arange(r["first"], r["last"] + 1)
        other = np.c_[times, times + r["lag"]]
        raw_alt, c = [observations(other, name) for name in ("xy", "smoothed")]
        alt_xy = ex.refit(cams, c, np.zeros((len(c), 3)))[1]
        extra[key] = compare(cams, c, raw_alt, alt_xy)[0]
        extra[key]["pairs"] = other.tolist()
    out = reserve_output([static, rca, motion, *d.sources], out)
    side = {}
    for k, row in cache.items():
        row["projection"] = np.array(
            [
                [fv.pixels(o, True) + d.offset[j + 1][i] for j, (i, o) in enumerate(zip(pair, frame))]
                for pair, frame in zip(pairs, row["projection"])
            ]
        )
        if k != "reference":
            side[k] = sides(d, cams, row, pairs, masks)
    w = cache["drift"]
    meshstats = {}
    for key in ["static", "xa", "joint", "contact"]:
        entries = [contact_stats(p, v, heart["faces"]) for p, v in zip(w["paths"], heart[key])]
        length = np.array([v[1:] for v in entries])
        w["signed_" + key] = np.stack([row[0] for row in entries])
        meshstats[key] = dict(
            fraction_by_length=float(length[:, 0].sum() / length[:, 1].sum()),
            per_frame_inside_length_fraction=(length[:, 0] / length[:, 1]).tolist(),
        )
    w["poses"] = ex.observed(w["paths"], w["delta"])
    w["pairs"] = pairs
    np.savez_compressed(
        out / "paths.npz",
        **w,
        reference_projection=cache["reference"]["projection"],
        reference_errors=cache["reference"]["err"],
    )
    write_json(out / "branches.json", side)
    frozen = [sha256(out / f) for f in ["paths.npz", "branches.json"]]
    prev = d.load(rca / "report.json", pin["report.json"])
    markrows = []
    for mark in prev["marks"]:
        t = mark["s1"] - 18
        entry = dict(
            s1=mark["s1"],
            s2=mark["s2"],
            xy=mark["xy"],
            branch=mark["branch"],
            baseline=mark["error_px"],
        )
        for name in ("zero", "drift", "reference"):
            j = side["drift" if name == "reference" else name][mark["branch"]][str(mark["s1"])]["root"]
            uv = cache[name]["projection"][t, :, j]
            entry[name] = np.linalg.norm(uv - mark["xy"], axis=1).tolist()
            if name == "drift":
                entry.update(pred=uv.tolist(), index=j, error_px=entry[name])
        markrows.append(entry)
    mean = {
        name: float(np.mean([r[name] for r in markrows]))
        for name in ("baseline", "zero", "drift", "reference")
    }
    print("roots", mean, meshstats["joint"]["fraction_by_length"])
    assert frozen == [sha256(out / f) for f in ["paths.npz", "branches.json"]]
    d.verify()
    write_json(
        out / "report.json",
        dict(
            metrics=metrics,
            alternative_windows=extra,
            marks=markrows,
            mean_mark_px=mean,
            mesh=meshstats,
            static_hash=cp["report.json"],
            paths_hash=pin["paths.npz"],
            surfaces_hash=mp["surfaces.npz"],
            clinical_use=False,
            geometry_accepted=False,
            patient_true_3d_tre_mm=None,
            limits=[
                "No use of archived root coordinates for the drift. Shared tracing hints and previously seen results.",
                "Symmetric exposure difference only. No causal assignment of respiratory motion, heartbeat or calibration bias.",
                "Reused CT and dynamic surfaces do not provide a patient reference.",
            ],
            inputs={str(k): v for k, v in d.sources.items()},
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["static", "rca", "motion", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.static, a.rca, a.motion, a.out)
