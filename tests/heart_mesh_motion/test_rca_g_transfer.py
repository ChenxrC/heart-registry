"""Synthetic tests for the G time-control comparisons and leakage checks."""

import json
from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def transfer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_g_transfer

    return rca_g_transfer


def test_domains(transfer):
    a = transfer.DOMAINS
    assert len(a["narrow"]) == len(a["matched"]) == 15
    assert a["real"] == (45, 57, 69) and a["fixed"] == (57,)
    assert a["narrow"] == tuple(range(50, 65))
    assert set(a["real"]) <= set(a["matched"]) <= set(a["joint"])
    assert len(a["joint"]) == 25


@pytest.mark.parametrize("count", [2, 3, 4, 7, 11])
def test_no_frame_reused(transfer, count):
    pairs = [(i, i * 2 + 1) for i in range(1, count + 1)]
    folds = transfer.folds(pairs)
    for train, test in folds:
        for v in [0, 1]:
            assert not {t[v] for t in train} & {t[v] for t in test}
    assert [test for _, tests in folds for test in tests] == pairs


def sample(t, a, b):
    loss = {k: [abs(k - a), abs(k - b)] for k in t.DOMAINS["joint"]}
    return dict(modes=t.predict(loss), profile=list(loss.values()))


def test_selection_and_held_error(transfer):
    a = sample(transfer, 47, 63)
    assert a["modes"]["joint"] == dict(selected=[47, 63], own=[0, 0], held=[16, 16])
    assert a["modes"]["narrow"]["selected"] == [50, 63]
    assert sample(transfer, 47, 60)["modes"]["joint"]["selected"][0] == 47
    assert sample(transfer, 51, 63)["modes"]["real"]["selected"] == [57, 57]
    row = transfer.summarize([a])["joint"]
    assert row["mean"] == 16 and row["worse"] == 2 and row["delta"] == 8


def test_no_cross_pose_block_contamination(transfer):
    a = [sample(transfer, k, k) for k in [45, 46, 68, 69]]
    control = transfer.controls(a, [2, 2])
    assert control["control"]["joint"] == dict(off_pair=1.0, matched=0.0)
    assert control["fixed"][57] == 11.5
    json.dumps(control, allow_nan=False)
    with pytest.raises(ValueError):
        transfer.controls(a, [3, 2])


def test_recurrence_required(transfer):
    def item(p, dt=130):
        return dict(period=p, dt=dt)

    assert transfer.lag_of([item(None), item(None)]) is None
    assert transfer.lag_of([item(7), item(8)]) is None
    assert transfer.lag_of([item(7), item(7, 135)]) is None
    assert transfer.lag_of([item(7), item(None)]) == 7


def test_wrong_detector_rejected(transfer):
    with pytest.raises(ValueError, match="512"):
        transfer.paired(dict(meta=dict(xa={"1": dict(hw=[1024, 1024])})), [1, 2])


def test_empty_and_outside_masks(transfer):
    import rca_g_mask_check as mask

    x = np.zeros((240, 240))
    path = np.array([[150, 160], [250, 230]])
    assert mask.distance(mask.field(x, 0.3), path) == 30.0
    assert mask.distance(mask.field(x + 1, 0.3), path) == 0.0
    assert mask.distance(mask.field(x + 1, 0.3), path + 500) == 30.0
    x[30, 30] = 1.0
    assert mask.field(x, 0.3)[30, 32] == pytest.approx(2 * 388 / 240)


def test_bad_chain_parameters(transfer):
    import rca_g_refine as ref

    for step in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError):
            ref.chain(np.ones((2, 3, 3)), step)
    with pytest.raises(ValueError):
        ref.chain(np.zeros((0, 3, 3)))
