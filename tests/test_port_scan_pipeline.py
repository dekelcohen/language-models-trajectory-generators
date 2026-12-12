import time
from unittest.mock import Mock

import numpy as np
import pytest

from api import API
from touch.port_scan import ScanProgress, scan_port
from touch.seat_opening import seat_opening


@pytest.fixture
def scan_views(monkeypatch):
    normal, target = [-1., 0., 0.], [.3, .4, .1]
    sides = [{"id": s, "normal": normal, "midpoint": target, "tangent": [0., 1., 0.], "length": .20}
             for s in ("near", "right", "far")]

    def view(side, index, y, feasible=True):
        return dict(id=f"{side}#{index}", side=side, target=target,
                    pose=[.15, y, .20, 0., 0., 0.], feasible=feasible, reasons=["beyond_reach_xy"])

    overview = dict(sides=sides, safe_z=.30, views=[
        view("near", 0, .4), view("right", 0, .5), view("far", 0, .6, feasible=False)])
    close = dict(sides=sides, safe_z=.30, views=[view("near", 0, .45)])
    plan = Mock(side_effect=lambda *a, **kw: close if kw.get("mode") == "close" else overview)
    monkeypatch.setattr("touch.port_scan.plan_side_views", plan)
    fp = dict(z_bottom=.09, z_top=.11, center=[.40, .40], u=[1., 0.], v=[0., 1.],
              length=.20, width=.20)
    return fp, target, plan


def test_scan_confirms_locally_without_visiting_unneeded_faces(scan_views):
    fp, target, plan = scan_views
    pose = [.10, .3, .20, 0., 0., 0.]
    visits = []

    def move(goal):
        pose[:] = goal
        return True

    def observe(v, side):
        assert pose == v["pose"]
        visits.append((v["id"], pose[1]))
        return dict(camera_pos=pose[:3], hits=[{"position": target}] if side["id"] == "near" else [])

    result = scan_port(fp, None, [0, 0, 0],
                       lambda: pose[:], move, observe, .012, time.monotonic() + 10)
    assert visits == [("near#0", .4), ("near#0", .45)]
    assert result["outcome"] == "confirmed"
    assert result["coverage"]["right"] == "not_visited"
    assert result["coverage"]["far"] == "beyond_reach_xy"
    assert result["opening"]["votes"] == 2
    assert plan.call_args.kwargs["sides"] == ["near"]


def test_scan_resumes_after_timeout_without_repeating_paid_observation(scan_views, monkeypatch):
    fp, target, _ = scan_views
    pose = [.10, .3, .20, 0., 0., 0.]
    now = 0.
    visits = []
    progress = ScanProgress()
    monkeypatch.setattr("touch.port_scan.time.monotonic", lambda: now)

    def move(goal):
        pose[:] = goal
        return True

    def observe(view, side):
        nonlocal now
        now += 2
        visits.append((view["id"], pose[1]))
        return {"camera_pos": pose[:3], "hits": [{"position": target}]}

    def run(deadline):
        return scan_port(fp, None, [0, 0, 0], lambda: pose[:], move, observe, .012,
                         deadline, progress=progress)

    assert run(1.)["outcome"] == "timeout"
    assert run(10.)["outcome"] == "confirmed"
    assert visits == [("near#0", .4), ("near#0", .45)]


def test_scan_prioritizes_observed_side_hint_without_excluding_other_sides(scan_views):
    fp, _, _ = scan_views
    visits = []

    def observe(view, side):
        visits.append(side["id"])
        return {"camera_pos": view["pose"][:3], "hits": []}

    result = scan_port(fp, None, [0, 0, 0], lambda: [.1, .3, .2, 0., 0., 0.],
                       lambda _: True, observe, .012, time.monotonic() + 10, preferred_sides=("right",))
    assert visits == ["right", "near"]
    assert result["coverage"]["far"] == "beyond_reach_xy"


def test_scan_retries_blocked_view_only_from_a_changed_start(scan_views):
    fp, _, _ = scan_views
    pose = [.10, .3, .20, 0., 0., 0.]
    progress = ScanProgress()
    move = Mock(return_value=False)
    observe = Mock(return_value={"camera_pos": [.15, .4, .2], "hits": []})

    def run():
        return scan_port(fp, None, [0, 0, 0], lambda: pose[:], move, observe, .012,
                         time.monotonic() + 10, progress=progress)

    assert run()["coverage"]["near"] == "motion_stalled"
    assert move.call_count == 2
    assert run()["outcome"] == "scan_incomplete"
    assert move.call_count == 2
    observe.assert_not_called()
    pose[1] += .03
    move.return_value = True
    assert run()["coverage"]["near"] == "observed"
    assert observe.call_count == 2


def test_scan_rejects_unavailable_route_before_any_motion_or_review(scan_views):
    fp, _, _ = scan_views
    move, observe = Mock(), Mock()
    result = scan_port(fp, None, [0, 0, 0], lambda: [.1, .3, .2, 0., 0., 0.],
                       move, observe, .012, time.monotonic() + 10, transit=lambda *a: None)
    assert result["outcome"] == "scan_incomplete"
    assert result["coverage"]["near"] == "route_unavailable"
    move.assert_not_called()
    observe.assert_not_called()


def test_inspection_requires_an_open_hand_and_does_not_require_a_grasp():
    api = API.__new__(API)
    state = {"eef_pos": [.2, .3, .2], "eef_euler": [0., 0., 0.], "base_pos": [0., 0., 0.],
             "gripper_open": False}
    api.get_robot_state = Mock(return_value=state)
    api._scan_pose = Mock(return_value=None)
    api._scan_cloud = Mock(return_value=None)
    assert api.scan_opening("chassis", "port", .012, inspection_only=True)["outcome"] == "open_hand_or_calibration_required"
    api._scan_cloud.assert_not_called()
    state["gripper_open"] = True
    assert api.scan_opening("chassis", "port", .012, inspection_only=True)["outcome"] == "device_not_segmented"
    api._scan_cloud.assert_called_once_with("chassis")
    api._scan_pose.assert_not_called()


@pytest.mark.parametrize(("eye", "target", "reason"), [
    ([-1., 0., 0.], [0., 0., 0.], "behind_requested_face"),
    ([2., 0., 0.], [1.5, 0., 0.], "face_out_of_frame"),
    ([2., 0., 0.], [0., 0., 0.], "face_not_depth_verified; projected=3, closest_error_m=0.100"),
])
def test_opening_visibility_logs_rejection_without_pointing(monkeypatch, eye, target, reason):
    api = API.__new__(API)
    api.logger = Mock()
    api.trajectory_step = 4
    api.wrist_camera_position = eye
    api.wrist_camera_orientation_q = [0., 0., 0., 1.]
    api.cam_info = {"wrist": {"viewMatrix": np.eye(4)}}
    api._capture_head_image_and_depth = Mock()
    api.locate_with_wrist_camera = Mock()
    monkeypatch.setattr("api.os.path.exists", lambda _: True)
    monkeypatch.setattr("api.np.load", lambda _: np.zeros((8, 8)))
    monkeypatch.setattr("api.utils.get_intrinsics_extrinsics", lambda *a: (None, None, np.eye(4), np.eye(4)))
    monkeypatch.setattr("api.utils.project_3d_world_pos_to_2d_pixel", lambda *a: (4, 4))
    monkeypatch.setattr("api.utils.sample_surface_depth", lambda *a: (.1, None))
    monkeypatch.setattr("api.utils.get_world_point_world_frame", lambda *a, **kw: [0., 0., .1])
    view = {"mode": "overview", "id": "near#0", "target": target}
    side = {"normal": [1., 0., 0.], "tangent": [0., 1., 0.], "length": .20}

    assert api._observe_opening(view, side, "port") is None
    assert f"overview near#0 step=4 eye={eye}: {reason}" in api.logger.info.call_args.args[0]
    api.locate_with_wrist_camera.assert_not_called()


def test_opening_in_frame_beyond_artificial_ndc_depth_limit(monkeypatch):
    api = API.__new__(API)
    api.logger = Mock()
    api.trajectory_step = 4
    api.wrist_camera_position = [0., 0., 0.]
    api.wrist_camera_orientation_q = [0., 0., 0., 1.]
    api.cam_info = {"wrist": {"viewMatrix": np.eye(4)}}
    api._capture_head_image_and_depth = Mock()
    api.locate_with_wrist_camera = Mock(return_value=[])
    target = [0., 0., -.6]
    near, far = .01, 100.
    proj = np.array([[1.73, 0., 0., 0.], [0., 1.73, 0., 0.],
                     [0., 0., -(far + near) / (far - near), -2 * near * far / (far - near)],
                     [0., 0., -1., 0.]])
    monkeypatch.setattr("api.os.path.exists", lambda _: True)
    monkeypatch.setattr("api.np.load", lambda _: np.full((8, 8), .6))
    monkeypatch.setattr("api.utils.get_intrinsics_extrinsics", lambda *a: (None, None, proj, np.eye(4)))
    monkeypatch.setattr("api.utils.project_3d_world_pos_to_2d_pixel", lambda *a: (4, 4))
    monkeypatch.setattr("api.utils.sample_surface_depth", lambda *a: (.6, None))
    monkeypatch.setattr("api.utils.get_world_point_world_frame", lambda *a, **kw: target)
    side = {"normal": [0., 0., 1.], "tangent": [0., 1., 0.], "length": .20}

    view = {"mode": "overview", "id": "near#0", "target": target}
    assert api._observe_opening(view, side, "port") == {
        "camera_pos": api.wrist_camera_position, "hits": []}
    api.locate_with_wrist_camera.assert_called_once_with("port", capture=False)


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
