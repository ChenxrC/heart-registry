"""Synthetic temporal tracking. No patient data or models."""
import cv2
import numpy as np
import pytest

from tools import rca_e_seq_track as tr


def curves(split):
    if split:
        t = np.linspace(0, 1, 163)
        return [np.column_stack([174-168*t, 45+22*t**2]),
                np.column_stack([6+168*t, 172+9*np.sin(4*t)])]
    t = np.linspace(-np.pi/2, np.pi/2, 250)
    return [np.column_stack([129-77*np.cos(t), 100+64*np.sin(t)])]


def paint(lines):
    a = np.zeros((240,240), np.float32)
    for p in lines:
        cv2.polylines(a, [np.rint(p).astype(np.int32)], False, 1, thickness=9)
    return a


@pytest.mark.parametrize("split", [True, False])
def test_nonrigid_motion_and_roundtrip(split):
    p = curves(split)
    target = [a + [19, 26] + np.column_stack([np.zeros(len(a)), 6*np.sin(a[:,0]/20)]) for a in p]
    row = tr._one(p, tr._ridge(paint(p)), paint(target))
    assert row["ok"], (row["cycle_px"], row["support"])
    assert row["support"] > .9
    assert len(row["lines"]) == len(p)
    assert 0 <= row["cycle_px"] <= 6
    for a,b in zip(row["lines"], target):
        assert np.median(tr.cKDTree(a).query(b)[0]) < 2.5


def test_split_gap_and_partial_crop():
    p = curves(True)
    target = [a - [23, 19] for a in p]
    row = tr._one(p, tr._ridge(paint(p)), paint(target))
    assert row["ok"], (row["cycle_px"], row["support"])
    assert .60 < row["support"] < 1.
    assert all(np.min(a[:,0]) >= 2 for a in row["lines"])
    assert not tr._one(p, tr._ridge(paint(p)), paint(target[:1]))["ok"]


def test_blank_and_reference_slots():
    frames = [np.zeros((n,240,240),np.uint8) for n in (27,32)]
    seq = [[dict(score=im, lines=[]) for im in s] for s in frames]
    for k, ref in enumerate([16,19]):
        p = curves(bool(k))
        seq[k][ref] = dict(score=paint(p), lines=p)
    a,b = tr.track(seq,frames)
    assert a[16]["ok"] and b[19]["ok"]
    assert a[16]["cycle_px"] is None
    assert all(row["lines"] == [] for row in a[:16]+a[17:]+b[:19]+b[20:])
    with pytest.raises(ValueError):
        tr.track(seq,frames[::-1])
    seq[0][16]["score"] = np.zeros((240,240), np.float32)
    assert not any(r["ok"] for r in tr.track(seq,frames)[0])


def test_unsupported_inverse_mapping_rejected_even_with_strong_target():
    p = curves(False)
    mismatched = [a + [0, 29] for a in p]
    row = tr._one(p, tr._ridge(paint(mismatched)), paint(p))
    assert not row["ok"] and row["support"] > .9
    assert row["cycle_px"] > 20.
