"""Reproduce the G one-way appearance tests locally. Write statistics only."""

import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_pulse_train as train
else:
    import rca_g_pulse_train as train

render, diff = train.render, train.diff
METRICS = ("geo", "transmission", "raw", "guided")


def aggregate(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS}


def evaluate(root):
    original = json.loads((root / "rca_g_pulse_01/learning.json").read_bytes())
    cfg = original["training"]
    params = {k: cfg[k] for k in ("steps", "batch_size", "patch", "lr", "seed")}
    data = render.Data(root)
    ctx, truth, _ = data.measured(data.train_keys)
    keys = render.TEST_KEYS
    c, _, real = data.measured(keys)
    reference = {(r["view"], r["frame"]): r["mae_xview"] for r in original["held"]}
    assert list(map(list, keys)) == cfg["test_keys"]
    assert list(map(list, data.train_keys)) == cfg["train_keys"]
    results = {}
    all_rows = []
    for target in (2, 3):
        source = 5 - target
        use = np.array([v == source for v, _ in data.train_keys])
        test = np.array([v == target for v, _ in keys])
        name = f"S{source}_to_S{target}"
        print("Training", name, params, flush=True)
        model, _ = diff.fit(ctx[use], truth[use], device="cuda", **params)
        q = c[test]
        pred = diff.predict(model, q, seed=params["seed"], steps=cfg["ddim_steps"])
        coefs = render.baseline_fit(ctx[use], truth[use])
        dark = dict(
            geo=render.baseline(q, coefs),
            transmission=train.transmission(q),
            raw=pred,
            guided=train.guided(q, pred),
        )
        error = {k: np.abs(render.compose(q, a) - real[test]) for k, a in dark.items()}
        rows = []
        for i, j in enumerate(np.flatnonzero(test)):
            v, t = keys[j]
            mask = q[i, 0] + q[i, 1] > 0.30
            row = dict(
                frame=t,
                core=int(mask.sum()),
                reference=reference[v, t],
                **{k: float(np.mean(a[i][mask])) for k, a in error.items()},
            )
            rows.append(row)
        results[name] = dict(
            train=int(use.sum()), test=len(rows), mae=aggregate(rows), held=rows
        )
        print(name, results[name]["mae"], flush=True)
        all_rows.extend(rows)
        del model
    combined = aggregate(all_rows)
    ref = original["metrics"]["mae_xview"]
    maximum = max(abs(row["guided"] - row["reference"]) for row in all_rows)
    return dict(
        directions=results,
        combined=combined,
        reference_xview=ref,
        delta=combined["guided"] - ref,
        max_abs_frame_delta=maximum,
        matches=bool(maximum <= 1e-4 and abs(combined["guided"] - ref) <= 1e-4),
        params=dict(**params, ddim_steps=cfg["ddim_steps"], core_threshold=0.30),
        note="仅外观模型及几何灰度系数按单向训练。目标视角的背景和双视角几何沿用原实验。按帧等权平均，非全链路未见视角测试。",
    )


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reproduce the original run")
    root = render.p.ROOT
    with threadpool_limits(limits=1):
        report = evaluate(root)
    out = root / "rca_g_orbit_01/transfer.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    print(report["combined"], report["delta"], report["matches"])
