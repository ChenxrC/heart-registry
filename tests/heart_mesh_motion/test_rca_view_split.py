"""Series-level separation uses only synthetic observations."""

import numpy as np
import pytest

from tools.rca_view_split import Series, run_split
from tools import rca_g_forest as tree
from tools.rca_g_forest_synthetic import camera


def series(values, events):
    def load(key):
        events.append(key)
        return values[key]

    return {
        key: Series("case", "source-" + key, lambda k=key: load(k)) for key in values
    }


def graph_inputs(shifts):
    """Two disjoint arcs. A third view would add apparent support to the first arc."""
    x = np.linspace([0.0, 0.0, 0.0], [22.0, 0.0, 0.0], 32)
    seed = {"M": np.stack([x, x])}
    layout = tree.Layout({"M": x}, {})
    cameras = [camera(angle) for angle in (-32, 32, 66)][: len(shifts)]
    signals = [(v, 1, None, None) for v in range(len(shifts))]
    clocks = np.tile([1.0, 0.0], (len(shifts), 1))
    groups = {}
    for e, value in enumerate(shifts):
        ix = np.arange(10) + (14 if e == 1 else 0)
        target = tree.project(cameras[e], x[ix]) + [0.0, value]
        groups[e, "M"] = ix, target, np.tile([0.0, 1.0], (len(ix), 1))
    return layout, seed, cameras, clocks, signals, groups


def test_mutating_third_view_does_not_change_fitted_trajectory():
    def run(held):
        events = []
        views = series({"A": 1.2, "B": -0.5, "C": held}, events)

        def fit(rows):
            events.append("fit")
            assert tuple(rows) == ("A", "B")
            solver = tree.TreeFit(*graph_inputs(list(rows.values())), guarded=True)
            np.testing.assert_allclose(solver.data[0][-1], 1.05)
            fitted, log = solver.solve()
            assert log["final"] < log["initial"]
            return fitted["M"]

        def evaluate(model, rows):
            events.append("evaluate")
            assert tuple(rows) == ("C",)
            return np.mean(tree.project(camera(66), model[0])[:, 1]) - rows["C"]

        result = run_split(
            views, fit_views=("A", "B"), held_view="C", fit=fit, evaluate=evaluate
        )
        assert events == ["A", "B", "fit", "C", "evaluate"]
        return result

    first, a = run(5.0)
    second, b = run(41.0)
    np.testing.assert_array_equal(first, second)
    assert a - b == pytest.approx(36.0)


def test_fourth_view_stays_unloaded_until_third_view_adaptation_finishes():
    def run(third, fourth):
        events = []
        views = series(dict(A=3, B=7, C=third, D=fourth), events)

        def fit(data):
            events.append("fit")
            return sum(data.values())

        def tune(model, data):
            events.append("tune")
            assert tuple(data) == ("C",)
            return model + data["C"]

        model, score = run_split(
            views,
            fit_views=("A", "B"),
            held_view="D",
            fit=fit,
            tune_view="C",
            tune=tune,
            evaluate=lambda m, d: m - d["D"],
        )
        assert events == ["A", "B", "fit", "C", "tune", "D"]
        return model, score

    assert run(5, 9) == (15, 6)
    assert run(6, 9) == (16, 7)
    assert run(5, 10) == (15, 5)


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate_source",
        "repeated_label",
        "cross_case",
        "unknown",
        "no_id",
        "extra",
        "one_view",
        "missing_tune",
    ],
)
def test_invalid_plan_fails_before_loading_any_series(bad):
    events = []
    views = series(dict(A=1, B=2, C=3), events)
    opts = dict(fit_views=("A", "B"), held_view="C")
    if bad == "duplicate_source":
        views["C"] = Series("case", "source-A", views["C"].load)
    if bad == "repeated_label":
        opts["held_view"] = "A"
    if bad == "cross_case":
        views["C"] = Series("other", "source-C", views["C"].load)
    if bad == "unknown":
        opts["held_view"] = "D"
    if bad == "no_id":
        views["A"] = Series("case", " ", views["A"].load)
    if bad == "extra":
        views["D"] = Series("case", "source-D", views["B"].load)
    if bad == "one_view":
        opts["fit_views"] = ("A",)
    if bad == "missing_tune":
        opts["tune_view"] = "C"
    with pytest.raises(ValueError):
        run_split(views, fit=sum, evaluate=lambda m, d: m, **opts)
    assert not events


@pytest.mark.parametrize("guarded", [False, True])
def test_tree_rejects_third_view_before_support_weights(guarded):
    args = list(graph_inputs([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="local views"):
        tree.TreeFit(*args, guarded=guarded)
    # Merely slicing the camera array cannot protect against leaked groups.
    args[2] = args[2][:2]
    with pytest.raises(ValueError, match="local views"):
        tree.TreeFit(*args, guarded=guarded)
    args[3] = args[3][:2]
    args[4] = args[4][:2]
    with pytest.raises(ValueError, match="exposure indices"):
        tree.TreeFit(*args, guarded=guarded)
