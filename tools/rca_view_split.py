"""Separate entire XA acquisitions before reading image-derived evidence.

Use one opaque source ID per original acquisition, shared across copies,
crops and frame subsets. Each loader must read its own series only. Callbacks
must not close over case-wide fitted clocks, templates or other observations.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Series:
    case_id: str
    source_id: str
    load: Callable[[], Any] = field(repr=False)


def run_split(
    views: Mapping[str | int, Series],
    *,
    fit_views: Sequence[str | int],
    held_view: str | int,
    fit: Callable,
    evaluate: Callable,
    tune_view: str | int | None = None,
    tune: Callable | None = None,
):
    """Fit two views, optionally adapt to a third, then evaluate one unseen view.

    Pass exactly the named series for one case. Each stage receives only its
    own mapping of view labels to loaded data. All fitting (including clock,
    calibration and appearance) should finish in fit or tune. Return the
    fitted model and the result of evaluate(model, held_data).
    """
    if isinstance(fit_views, (str, bytes)) or len(fit_views) != 2:
        raise ValueError("Name exactly two fitting views")
    if (tune_view is None) != (tune is None):
        raise ValueError("Specify tune_view and tune together")
    train = tuple(fit_views)
    roles = train + (() if tune_view is None else (tune_view,)) + (held_view,)
    if len(set(roles)) != len(roles) or set(views) != set(roles):
        raise ValueError("Assign every view exactly one role")
    items = {key: views[key] for key in roles}
    for item in items.values():
        if not isinstance(item, Series) or not callable(item.load):
            raise ValueError("Expected one deferred loader per series")
        for token in (item.case_id, item.source_id):
            if not isinstance(token, str) or not token or token != token.strip():
                raise ValueError("Expected nonempty opaque case and source IDs")
    if len({s.case_id for s in items.values()}) != 1:
        raise ValueError("All views must belong to the same case")
    if len({s.source_id for s in items.values()}) != len(items):
        raise ValueError("Repeated source acquisition across views")

    model = fit({key: items[key].load() for key in train})
    if tune_view is not None:
        model = tune(model, {tune_view: items[tune_view].load()})
    return model, evaluate(model, {held_view: items[held_view].load()})
