"""Pure synthetic tests for the repeat comparison and survey boundaries."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def compare(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_e_s5_eval

    return rca_e_s5_eval


def test_same_target(monkeypatch, compare):
    calls = []
    old, new = (2, 12), (9, 19)

    def train(state, pair, shift):
        assert pair == old
        calls.append((state["model"], pair))
        return {name: state["model"] for name in ("fixed", "real", "joint")}

    def read(state, pair, model):
        assert pair == new
        return dict(
            mean=state["tx"] + model,
            views=[state["tx"] + model] * 2,
            bound=False,
            converged=True,
        )

    monkeypatch.setattr(compare.fit, "train", train)
    monkeypatch.setattr(compare, "read_target", read)
    trial = dict(train=list(old), test=list(new))
    trial.update({name: dict(test=[6.0, 6.0]) for name in ("fixed", "real", "joint")})
    base = dict(tx=4, model=2, old=dict(transfer=dict(shared=dict(trials=[trial]))))
    other = dict(tx=10, model=4)
    stats = compare.compare(base, other, [(old, new)], "shared", False)["summary"][
        "joint"
    ]
    assert calls == [(2, old), (4, old)]
    assert stats["baseline"] == 6 and stats["candidate"] == 8
    assert stats["delta"] == stats["alternate_delta"] == 2
    trial["joint"]["test"][0] += 1
    with pytest.raises(ValueError):
        compare.compare(base, other, [(old, new)], "shared", False)


def test_dark_support(compare):
    from rca_e_s5_report import flanks

    line = np.stack([np.linspace(45.0, 135.0, 80), np.full(80, 55.0)], axis=1)
    frame = np.full((240, 240), 160.0)
    assert flanks(frame, line) == 0
    frame[52:59] = 20
    assert flanks(frame, line) == 1
    assert flanks(frame, line[:5]) is None


def test_survey_payload_no_case_export(tmp_path, capsys):
    from tools.collect_rca_cycle import payload

    (tmp_path / "SyntheticNotARealRecord").mkdir()
    code = payload(str(tmp_path), [])
    exec(code, {"__package__": None, "__name__": "__main__"})
    text = capsys.readouterr().out
    data = json.loads(text)
    assert "SyntheticNotARealRecord" not in text
    assert data["totals"]["folders"] == 1 and not data["totals"].get("failed")
    assert data["totals"]["read"] == 0
