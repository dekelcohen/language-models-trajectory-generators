import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from api import API
from touch.grasp_check import check_closure, insertion_tip_pose, plan_grasp, verify_follow


def _plan():
    return plan_grasp([[.2, .392, .053], [.2, .408, .053]], feature=[.224, .4, .053],
                      section_height_m=.008, feature_clearance_m=.010)


def _state(pos=(.2, .4, .053), width=.0158, yaw=math.pi / 2):
    return dict(eef_pos=list(pos), gripper_holding=True, gripper_width=width, rotation=yaw)


def test_pickup_check_rejects_lengthwise_grasp_and_bad_settling():
    plan = _plan()
    assert check_closure(plan, _state(), touched_top_z=.057)["ok"]
    assert check_closure(plan, _state(width=.0362, yaw=0))["reason"] == "jaw_gap_mismatch"
    assert check_closure(plan, _state(yaw=0))["reason"] == "closing_axis_mismatch"
    assert check_closure(plan, _state(pos=(.2, .4, .048)), touched_top_z=.057)["reason"] == "grasp_height_mismatch"
    plan["feature"] = [.208, .4, .053]
    assert check_closure(plan, _state())["reason"] == "feature_not_clear"


def test_held_feature_requires_new_visual_evidence_and_stable_gap():
    plan = _plan()
    moved = _state(pos=(.2, .4, .073))
    center, feature = [.2, .4, .073], [.224, .4, .073]
    assert verify_follow(plan, _state(), moved, plan["center"])["reason"] == "object_did_not_follow"
    assert verify_follow(plan, _state(), moved, center)["reason"] == "need_feature_confirmation"
    result = verify_follow(plan, _state(), moved, center, feature)
    assert result["feature_offset_hand"] == pytest.approx([0, -.024, 0])
    moved["gripper_width"] = .008
    assert verify_follow(plan, _state(), moved, center, feature)["reason"] == "jaw_gap_changed"


def test_tilted_handle_can_use_measured_closing_axis():
    plan = plan_grasp([[.25, .6, .39], [.25, .6, .41]])
    contact = _state(pos=(.25, .6, .4), width=.020, yaw=None)
    now = {**contact, "eef_pos": [.23, .6, .4]}
    assert check_closure(plan, contact, closing_axis=[0, 0, 1])["ok"]
    assert verify_follow(plan, contact, now, now["eef_pos"])["ok"]


def test_api_keeps_verified_handoff_across_subtasks_and_invalidates_on_release():
    api = API.__new__(API)
    api.logger = Mock()
    api.trajectory_step = 11
    api.main_connection = Mock()
    api.main_connection.recv.return_value = _state()
    api._last_top_touch = {"z": .057, "xy": [.2, .4]}
    api._record_grasp()
    api.get_robot_state = Mock(return_value=_state(pos=(.2, .4, .073)))
    assert api.verify_grasp(_plan(), [.2, .4, .073], [.224, .4, .073])["ok"]
    api.task = SimpleNamespace()
    info = api.get_grasp_info()
    assert info["verified"]["grasp_id"] == 1
    assert np.isclose(info["touched_top_z"], .057)
    api.open_gripper()
    assert api.get_grasp_info() is None


def test_connector_can_resolve_tip_after_measured_pickup_without_matching_pre_lift_tip():
    api = API.__new__(API)
    api.logger = Mock()
    api.trajectory_step = 11
    api.main_connection = Mock()
    api.main_connection.recv.return_value = _state()
    api._record_grasp()
    api.get_robot_state = Mock(return_value=_state(pos=(.2, .4, .073)))
    g = plan_grasp([[.195, .4, .05], [.205, .4, .05]])
    assert api.check_grasp(g, for_insertion=True)["warning"] == "closing_axis_mismatch"
    center = [.2, .4, .073]
    result = api.verify_grasp(g, center, center, for_insertion=True)
    assert result["ok"] and result["tip_status"] == "feature_not_resolved"
    assert "feature_offset_hand" not in api.get_grasp_info()["verified"]
    api._opening_scans = {("device", "port", .012): {"outcome": "confirmed"}}
    assert api.seat_scanned_opening({"outcome": "confirmed"}, .010, .012)["outcome"] == "grasp_unavailable"
    off_part = api.verify_grasp(None, center, [.201, .401, .023], for_insertion=True)
    assert off_part == {"ok": True, "tip_status": "tip_not_horizontal"}
    assert "feature_offset_hand" not in api.get_grasp_info()["verified"]
    result = api.verify_grasp(None, center, [.224, .4, .073], for_insertion=True)
    assert result["tip_status"] == "ready"
    assert api.get_grasp_info()["verified"]["feature_offset_hand"] == pytest.approx([0, -.024, 0])


def test_long_connector_lift_can_resolve_tip_but_does_not_override_gap_drift():
    plan = _plan()
    now = _state(pos=(.2, .4, .133))
    center, feature = [.2, .4, .133], [.224, .4, .133]
    assert verify_follow(plan, _state(), now, center, feature)["reason"] == "test_motion_too_large"

    result = verify_follow(plan, _state(), now, center, feature, for_insertion=True)
    assert result["ok"] and result["tip_status"] == "ready"
    assert result["warning"] == "test_motion_too_large"

    now["gripper_width"] = .012
    result = verify_follow(plan, _state(), now, center, feature, for_insertion=True)
    assert not result["ok"] and result["reason"] == "jaw_gap_changed"


@pytest.mark.parametrize("lost_hold", [False, True])
def test_connector_jam_requires_retreat_and_fresh_tip_before_restoring_grasp(lost_hold):
    api = API.__new__(API)
    api.logger = Mock()
    api.trajectory_step = 11
    api._wrist_capture_step = 11
    api.main_connection = Mock()
    api.main_connection.recv.return_value = _state()
    api._record_grasp()
    center, tip = [.2, .4, .073], [.224, .4, .073]
    api.get_robot_state = Mock(return_value=_state(pos=center))
    assert api.verify_grasp(_plan(), center, tip, for_insertion=True)["tip_status"] == "ready"
    grasp_id = api.get_grasp_info()["verified"]["grasp_id"]

    api._record_guard_trip({"check": "jam"})
    assert api.get_grasp_info()["needs_jam_recheck"]
    assert "verified" not in api.get_grasp_info()
    assert api._scan_pose() is None
    assert api.scan_opening("chassis", "port", .012)["outcome"] == "grasp_recheck_required"
    api._opening_scans[("chassis", "port", .012)] = {"outcome": "confirmed"}
    assert api.seat_scanned_opening({"outcome": "confirmed"}, .01, .012)["outcome"] == "grasp_recheck_required"
    assert api.verify_grasp(None, center, tip, for_insertion=True)["reason"] == "retreat_before_jam_recheck"
    api.trajectory_step = 12
    state = _state(pos=(.2, .4, .093))
    if lost_hold:
        state.update(gripper_holding=False, gripper_width=.002)
    api.get_robot_state.return_value = state
    if lost_hold:
        assert api.verify_grasp(None, None, None, for_insertion=True)["reason"] == "hold_or_pose_unavailable"
        assert api.get_grasp_info() is None
        return
    assert api.verify_grasp(None, center, tip, for_insertion=True)["reason"] == "capture_after_jam_retreat"
    api._wrist_capture_step = 12
    tip = [.225, .4, .094]
    assert api.verify_grasp(None, state["eef_pos"], tip, for_insertion=True)["tip_status"] == "ready"
    restored = api.get_grasp_info()["verified"]
    assert restored["grasp_id"] == grasp_id
    assert restored["feature_offset_hand"] == pytest.approx([0, -.025, .001])

    api._record_guard_trip({"check": "width"})
    assert api.get_grasp_info() is None


def test_held_housing_near_jaws_allows_one_observation_uncertainty():
    state = _state()
    tip = [.232, .4, .053]
    assert insertion_tip_pose(state, [.218, .4, .053], tip, .014, .003)["tip_status"] == "ready"
    assert (insertion_tip_pose(state, [.221, .4, .053], tip, .014, .003)["tip_status"]
            == "housing_not_near_jaws")
