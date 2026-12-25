"""Paired holdout and two independent interventions on the exploratory window."""

import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import rca_g_coupled_fit as model
from rca_g_coupled_probe import probe

base = model.base


def export(file, data):
    encoded = json.dumps(
        data,
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        default=lambda x: np.asarray(x).tolist(),
    )
    file.write_text(encoded, encoding="utf8")


def evaluation(e):
    a = e.train(model.CORE, check=True)
    results = base.validate(e, a, 0.65)
    for group in ("fit", "temporal", "opposite"):
        before = e.baseline[group]
        rows = results[group]
        for new, old in zip(rows, before["rows"], strict=True):
            if [new[k] for k in ("s2", "s3", "view")] != [
                old[k] for k in ("s2", "s3", "view")
            ] or abs(new["static"] - old["static"]) > 0.001:
                raise ValueError("Different split")
            new["baseline"] = old["current"]
        results[group] = dict(
            rows=rows,
            current=np.mean([r["current"] for r in rows]),
            previous=before["current"],
            better=sum(r["current"] < r["baseline"] for r in rows),
        )
        print(group, results[group]["previous"], results[group]["current"], flush=True)
    results["opposite"]["fork_mean"] = np.mean(
        [r["fork_px"] for r in results["opposite"]["rows"]]
    )
    results["cta"] = probe(e, e.solid.modes)
    results["solid"] = e.solid.qc
    results["edge_qc"] = e.edge_qc
    results["baseline_wide"] = e.baseline["extended"]["fit"]
    results["baseline_time"] = e.baseline["stability"]["current"]
    for name, enabled in [("joint", True), ("elastic_only", False)]:
        e.edges = enabled
        full = e.train(e.wide)
        _, wide = e.summarize(full, e.wide)
        # Same 7 omitted-pair splits as the preceding G4D experiment.
        cv = base.stability(e, a, full)
        results[name] = dict(
            wide=wide["fit"],
            rows=wide["rows"],
            predicted=cv["current"],
            held=cv["rows"],
        )
        print(name, "extended mean", wide["fit"], "holdout", cv["current"], flush=True)
    e.edges = True
    export(e.out / "validation.json", results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluation(
            model.Study(
                Path(__file__).resolve().parents[2] / "artifacts",
                Path.home() / "Downloads/rca_g_fork_review.json",
            )
        )
