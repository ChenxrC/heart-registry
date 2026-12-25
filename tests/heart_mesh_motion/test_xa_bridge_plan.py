import json
import pytest

from ctdr_pipeline.heart_mesh_motion.xa_bridge_plan import bridge_plan


def view(k, a, b=0, n=15):
    return dict(series=k, angles_deg=[a,b], frames=n, run_key="must_not_emit",
                flags=["short"] if n < 8 else [])


def test_prefers_two_small_steps_and_longest_repeat():
    rows = [view(1,30),view(2,-30),view(3,10),view(4,-10),view(5,10,n=26),view(6,0,n=5)]
    plan = bridge_plan(rows, 1,2)
    assert plan["series"] == [1,5,4,2] and plan["improvement_deg"] == 40.
    assert plan["detour_deg"] == 0 and "must_not_emit" not in json.dumps(plan)
    assert bridge_plan(rows, 1,2, max_intermediate=1, min_frames=5)["series"] == [1,6,2]
    assert bridge_plan(rows, 1,2, exclude=[3,4,5])["series"] == [1,2]


def test_detector_axes_and_unusable_candidates():
    rows = [view(1,0,20),view(2,0,-20),view(3,180),view(4,0),view(5,float("nan"))]
    rows[3]["flags"] = ["unstable"]
    assert bridge_plan(rows,1,2)["gaps_deg"] == [40.]
    assert bridge_plan(rows,1,3, max_intermediate=0)["direct_deg"] == 160.
    with pytest.raises(ValueError):
        bridge_plan(rows,1,5)
    with pytest.raises(ValueError):
        bridge_plan(rows+[rows[0]],1,2)
