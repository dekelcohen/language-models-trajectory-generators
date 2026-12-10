import time
from unittest.mock import Mock

import numpy as np
import pytest

from touch.port_scan import scan_port
from touch.seat_opening import seat_opening


def test_scan_observes_each_feasible_side_once_and_refines_only_candidate(monkeypatch):
    normal, target = [-1., 0., 0.], [.3, .4, .1]
    sides = [{"id": s, "normal": normal, "midpoint": target, "tangent": [0., 1., 0.], "length": .20}
             for s in ("near", "right", "far")]

    def view(side, index, y, feasible=True):
        return dict(id=f"{side}#{index}", side=side, target=target,
                    pose=[.15, y, .20, 0., 0., 0.], feasible=feasible, reasons=["beyond_reach_xy"])

    overview = dict(sides=sides, safe_z=.30, views=[
        view("near", 0, .4), view("right", 0, .5), view("far", 0, .6, feasible=False)])
    close = dict(sides=sides, safe_z=.30, views=[view("near", 1, .45)])
    plan = Mock(side_effect=[overview, close])
    monkeypatch.setattr("touch.port_scan.plan_side_views", plan)
    pose = [.10, .3, .20, 0., 0., 0.]
    visits = []

    def move(goal):
        pose[:] = goal
        return True

    def observe(v, side):
        assert pose == v["pose"]
        visits.append(v["id"])
        return dict(camera_pos=pose[:3], hits=[{"position": target}] if side["id"] == "near" else [])

    fp = dict(z_bottom=.09, z_top=.11, center=[.40, .40], u=[1., 0.], v=[0., 1.],
              length=.20, width=.20)
    result = scan_port(fp, None, [0, 0, 0],
                       lambda: pose[:], move, observe, .012, time.monotonic() + 10)
    assert visits == ["near#0", "right#0", "near#1"]
    assert result["outcome"] == "confirmed"
    assert result["coverage"]["far"] == "beyond_reach_xy"
    assert result["opening"]["votes"] == 2
    assert plan.call_args.kwargs["sides"] == ["near"]


@pytest.mark.parametrize("measured, outcome", [(.023, "seated"), (.038, "tool_offset_mismatch")])
def test_guarded_contact_refines_tip_offset_or_stops_before_inserting(measured, outcome):
    port = [.3, .4, .10]
    scan = dict(safe_z=.28, side=dict(midpoint=port, length=.2),
                opening=dict(position=port, axis=[1., 0., 0.], search_line=[0., 1., 0.],
                             search_half=.003, search_cross=.0008))
    grasp = dict(feature_direction_hand=[0., -1., 0.], feature_offset_hand=[0., -.024, .001],
                 uncertainty_m=.003)
    pose = [.10, .3, .20, 0., 0., 0.]

    def move(goal):
        pose[:] = goal
        return True

    def contact(axis, **kwargs):
        pose[0] = port[0] - measured
        return dict(outcome="contact", eef_pos=pose[:3])

    insert = Mock(return_value={"outcome": "seated"})
    result = seat_opening(scan, grasp, .012, .0093, lambda: pose[:],
                          move, contact, insert, time.monotonic() + 10)
    assert result["outcome"] == outcome
    if outcome == "seated":
        assert insert.call_args.kwargs["tool_offset"] == pytest.approx([.023, 0., .001])
        assert insert.call_args.kwargs["wall_budget_s"] <= 10
        assert np.isclose(pose[0], port[0] - measured - .005)
    else:
        insert.assert_not_called()
