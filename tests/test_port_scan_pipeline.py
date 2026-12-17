import time
from types import SimpleNamespace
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
        hit = dict(position=target, face=dict(center=target, normal=side["normal"]))
        return dict(camera_pos=pose[:3], hits=[hit] if side["id"] == "near" else [])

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
        return {"camera_pos": pose[:3], "hits": [
            dict(position=target, face=dict(center=target, normal=side["normal"]))]}

    def run(deadline):
        return scan_port(fp, None, [0, 0, 0], lambda: pose[:], move, observe, .012,
                         deadline, progress=progress)

    assert run(1.)["outcome"] == "timeout"
    assert run(10.)["outcome"] == "confirmed"
    assert visits == [("near#0", .4), ("near#0", .45)]


def test_depth_plane_only_reaims_view_and_cannot_vote(scan_views, monkeypatch):
    fp, _, plan = scan_views
    overview = plan()
    overview["views"] = overview["views"][:1]
    original = overview["views"][0]
    overview["sides"][0]["axis_id"] = "-u"
    corrected = {**original, "target": [.22, .4, .1]}
    sides = [{**overview["sides"][0], "midpoint": corrected["target"]}, *overview["sides"][1:]]
    close = {**corrected, "pose": [.15, .45, .2, 0., 0., 0.]}
    revised = {**overview, "sides": sides, "views": [corrected]}
    plan.side_effect = lambda shape, *a, **kw: (
        {**revised, "views": [close]} if kw.get("mode") == "close" else
        revised if shape.get("corrected") else overview)
    monkeypatch.setattr("touch.port_scan.refine_footprint", lambda shape, axis, face: dict(shape, corrected=True))
    progress = ScanProgress()
    face = dict(center=corrected["target"], normal=[-1., 0., 0.])
    visits = []

    def observe(view, side):
        visits.append(view["target"])
        if not view.get("face_corrected"):
            return {"face_shift": face}
        return dict(camera_pos=view["pose"][:3], hits=[dict(position=view["target"], face=face)])

    result = scan_port(fp, None, [0, 0, 0], lambda: [.1, .3, .2, 0., 0., 0.],
                       lambda _: True, observe, .012, time.monotonic() + 10, progress=progress)
    assert visits == [original["target"], corrected["target"], corrected["target"]]
    assert result["opening"]["votes"] == 2
    assert result["face_corrections_m"] == {"near": .08}
    assert len(progress.observations["near"]) == 2


def test_off_plane_hit_without_depth_fit_does_not_spend_close_view(scan_views):
    fp, target, _ = scan_views
    visits = []

    def observe(view, side):
        visits.append(view["pose"][1])
        return dict(camera_pos=view["pose"][:3], hits=[
            {"position": [target[0] - .02, *target[1:]]}] if side["id"] == "near" else [])

    result = scan_port(fp, None, [0, 0, 0], lambda: [.1, .3, .2, 0., 0., 0.],
                       lambda _: True, observe, .012, time.monotonic() + 10)
    assert visits == [.4, .5]
    assert result["outcome"] != "confirmed"


def test_off_plane_hit_with_independent_depth_fits_updates_approach_axis(scan_views):
    fp, target, plan = scan_views
    position = [target[0] - .025, *target[1:]]
    face = {"center": position, "normal": [-.8, .6, 0.]}

    def observe(view, side):
        hits = [{"position": position, "face": face}] if side["id"] == "near" else []
        return dict(camera_pos=view["pose"][:3], hits=hits)

    result = scan_port(fp, None, [0, 0, 0], lambda: [.1, .3, .2, 0., 0., 0.],
                       lambda _: True, observe, .012, time.monotonic() + 10)
    assert plan.call_args.kwargs["focus_face"] == face
    assert result["outcome"] == "confirmed"
    assert result["opening"]["axis"] == [.8, -.6, 0.]


def test_unrelated_parallel_face_cannot_start_refinement_or_confirm(scan_views):
    fp, target, plan = scan_views
    overview = plan()
    overview["views"].append(dict(overview["views"][0], id="near#1",
                                  pose=[.15, .41, .20, 0., 0., 0.]))
    visits = []

    def observe(view, side):
        visits.append(view["mode"] if "mode" in view else view["id"])
        nearby_object = [target[0] - .14, *target[1:]]
        return dict(camera_pos=view["pose"][:3], hits=[
            dict(position=nearby_object, face=dict(center=nearby_object, normal=side["normal"]))]
                    if side["id"] == "near" else [])

    result = scan_port(fp, None, [0, 0, 0], lambda: [.1, .3, .2, 0., 0., 0.],
                       lambda _: True, observe, .012, time.monotonic() + 10)
    assert result["outcome"] == "scan_incomplete"
    assert visits == ["near#0", "right#0", "near#1"]
    assert result["off_face_hits"] == 2
    assert not any(call.kwargs.get("mode") == "close" for call in plan.call_args_list)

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


def test_close_candidate_can_use_third_distinct_view(scan_views):
    fp, target, plan = scan_views
    overview = plan()
    close = plan(mode="close")
    template = close["views"][0]
    close["views"] = [dict(template, id=f"near#{i}", pose=[.15, y, .20, 0., 0., 0.])
                      for i, y in enumerate((.45, .35, .55, .401))]
    zooms = []
    progress = ScanProgress()

    def observe(view, side):
        if side["id"] != "near":
            return dict(camera_pos=view["pose"][:3], hits=[])
        p = target[:]
        if view.get("zoom"):
            zooms.append(view["zoom"])
            if len(zooms) < 3:
                p[1] += .010
                p[2] += .006 if len(zooms) == 1 else -.006
        return dict(camera_pos=view["pose"][:3], hits=[
            dict(position=p, face=dict(center=target, normal=side["normal"]))])

    result = scan_port(fp, None, [0, 0, 0], lambda: [.1, .3, .2, 0., 0., 0.],
                       lambda _: True, observe, .012, time.monotonic() + 10, progress=progress)
    assert result["outcome"] == "confirmed"
    assert zooms == [2, 3, 4]
    assert len(progress.close_candidates) == 1
    assert all(eye[1] != .401 for eye in next(iter(progress.close_candidates.values())).eyes)


def test_two_close_misses_do_not_exhaust_a_neighboring_candidate(scan_views):
    fp, target, plan = scan_views
    close = plan(mode="close")
    template = close["views"][0]
    close["views"] = [dict(template, id=f"near#{i}", pose=[.15, y, .20, 0., 0., 0.])
                      for i, y in enumerate((.45, .35, .55))]
    second = [target[0], target[1] + .04, target[2]]
    visits = []

    def observe(view, side):
        hits = []
        if side["id"] == "near":
            if "zoom" not in view:
                hits = [target, second]
            else:
                focus = plan.call_args.kwargs["focus"]
                visits.append((focus[1], view["zoom"]))
                if focus[1] == second[1]:
                    hits = [second]
        return dict(camera_pos=view["pose"][:3], hits=[
            dict(position=p, face=dict(center=target, normal=side["normal"])) for p in hits])

    result = scan_port(fp, None, [0, 0, 0], lambda: [.1, .3, .2, 0., 0., 0.],
                       lambda _: True, observe, .012, time.monotonic() + 10)
    assert visits == [(target[1], 2), (target[1], 3), (second[1], 2)]
    assert result["outcome"] == "confirmed"
    assert result["opening"]["position"] == second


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


def test_held_scan_margin_routes_around_a_corner_that_only_clears_the_nominal_hand(scan_views):
    fp, _, plan = scan_views
    fp.update(z_top=.23)
    planned = plan("footprint")
    near = planned["views"][0]
    near["pose"] = [.38, .14, .20, 0., 0., 0.]
    plan.side_effect = None
    plan.return_value = dict(planned, views=[near])
    start = [.14, .38, .20, 0., 0., 0.]
    move, observe = Mock(return_value=True), Mock(return_value={"camera_pos": start[:3], "hits": []})

    def run(radius):
        return scan_port(fp, None, [0., 0., 0.], lambda: start[:], move, observe,
                         .012, time.monotonic() + 10, hand_radius=radius)

    assert run(.05)["coverage"]["near"] == "observed"
    assert [call.args[0][2] for call in move.call_args_list] == [.20]
    move.reset_mock()
    assert run(.065)["coverage"]["near"] == "observed"
    assert [call.args[0][2] for call in move.call_args_list] == [.30, .30, .20]


def test_scan_uses_a_framed_alternative_only_if_primary_route_blocked(scan_views):
    fp, _, plan = scan_views
    overview = plan()
    view = overview["views"][0]
    alternative = {**view, "pose": [.2, .4, .20, 0., 0., 0.]}
    view["alternatives"] = [alternative]
    start = [.1, .3, .2, 0., 0., 0.]
    transit = Mock(side_effect=lambda _, pose: [pose] if pose == alternative["pose"] else None)
    observe = Mock(return_value=dict(camera_pos=alternative["pose"][:3], hits=[]))
    result = scan_port(fp, None, [0, 0, 0], lambda: start, lambda _: True, observe, .012,
                       time.monotonic() + 10, transit=transit)
    assert result["coverage"]["near"] == "observed"
    assert [call.args[1] for call in transit.call_args_list[:2]] == [view["pose"], alternative["pose"]]
    observe.assert_called_once_with(alternative, overview["sides"][0])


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


def test_occluded_head_deck_tries_wrist_once():
    api = API.__new__(API)
    api.get_robot_state = Mock(return_value={"eef_pos": [.2, .3, .2], "eef_euler": [0., 0., 0.],
                                             "base_pos": [0., 0., 0.], "gripper_open": True})
    api._scan_cloud = Mock(side_effect=[(np.empty((0, 3)), None, None), None])
    result = api.scan_opening("chassis", "port", .012, inspection_only=True, low_deck=True)
    assert result == {"outcome": "footprint_unavailable", "reason": "too_few_points"}
    assert [(call.args, call.kwargs) for call in api._scan_cloud.call_args_list] == [
        (("chassis",), {}), (("chassis",), {"camera": "wrist"})]


def test_empty_hand_confirmation_is_cached_and_can_be_seated_after_pickup(monkeypatch):
    api = API.__new__(API)
    api.args = SimpleNamespace(robot="franka")
    api.logger = Mock()
    api._grasp_jam = None
    pose = [.2, .3, .2, 0., 0., 0.]
    state = {"eef_pos": pose[:3], "eef_euler": pose[3:], "base_pos": [0., 0., 0.],
             "gripper_open": True}
    api.get_robot_state = Mock(return_value=state)
    api._scan_cloud = Mock(return_value=(np.empty((0, 3)), [], np.zeros((512, 512))))
    api._capture_head_image_and_depth = Mock(return_value=(None, np.zeros((512, 512))))
    api._load_head_robot_mask = Mock()
    api._scan_obstacles = Mock(return_value=[])
    api._move_scan_eef = Mock(return_value=True)
    api._scan_pose = Mock(return_value=pose)
    api.wrist_camera_position = [0., 0., 1.]
    api.wrist_camera_orientation_q = [0., 0., 0., 1.]
    api.head_image_size = (512, 512)
    api.cam_info = {"wrist": {"viewMatrix": np.eye(4), "projectionMatrix": np.eye(4)}}
    footprint = dict(ok=True, length=.2, width=.2, z_bottom=.09, z_top=.11, sides={})
    monkeypatch.setattr("touch.scan_route.estimate_low_deck", lambda _, **kw: footprint)
    scan = dict(outcome="confirmed", opening={"position": [.3, .4, .1]})

    def inspect(*args, **kwargs):
        assert args[3]() == pose
        assert args[4](pose)
        api._move_scan_eef.assert_called_once_with(pose, require_verified=False)
        return scan

    monkeypatch.setattr("touch.port_scan.scan_port", inspect)
    result = api.scan_opening("chassis", "port", .012, inspection_only=True, low_deck=True)
    api._scan_pose.assert_not_called()
    assert result == scan and result is not scan
    assert api.seat_scanned_opening(result, .01, .01)["outcome"] == "opening_unconfirmed"
    api.get_grasp_info = Mock(return_value={"verified": {}})
    assert api.seat_scanned_opening(result, .01, .012)["outcome"] == "grasp_unavailable"
    state["gripper_open"] = False
    assert api.scan_opening("chassis", "port", .012, inspection_only=True, low_deck=True) == scan
    api._scan_cloud.assert_called_once()
    api.get_grasp_info.return_value = {"verified": dict(
        grasp_id=1, feature_offset_hand=[.02, 0., 0.], feature_direction_hand=[1., 0., 0.])}
    transit = Mock(return_value=[pose])
    monkeypatch.setattr("touch.scan_route.scan_transit_route", transit)

    def seat(*args, **kwargs):
        assert args[0] == scan
        assert kwargs["transit"](pose, pose) == [pose]
        return {"outcome": "seated"}

    monkeypatch.setattr("touch.seat_opening.seat_opening", seat)
    assert api.seat_scanned_opening(result, .01, .012)["outcome"] == "seated"
    assert transit.call_args.kwargs["hand_radius"] == pytest.approx(.065)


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


def test_depth_mismatch_proposes_matching_plane_without_calling_pointing(monkeypatch):
    api = API.__new__(API)
    api.logger = Mock()
    api.trajectory_step = 4
    api.wrist_camera_position = [0., 0., 0.]
    api.wrist_camera_orientation_q = [0., 0., 0., 1.]
    api.cam_info = {"wrist": {"viewMatrix": np.eye(4)}}
    api._capture_head_image_and_depth = Mock()
    api.locate_with_wrist_camera = Mock()
    y, z = np.meshgrid(np.linspace(-.036, .036, 20), np.linspace(-.41, -.39, 12))
    patch = np.c_[np.full(y.size, .12), y.ravel(), z.ravel()]
    monkeypatch.setattr("api.os.path.exists", lambda _: True)
    monkeypatch.setattr("api.np.load", lambda _: np.full((256, 256), .4))
    monkeypatch.setattr("api.utils.get_intrinsics_extrinsics", lambda *a: (None, None, np.eye(4), np.eye(4)))
    monkeypatch.setattr("api.utils.project_3d_world_pos_to_2d_pixel", lambda *a: (128, 128))
    monkeypatch.setattr("api.utils.sample_surface_depth", lambda *a: (.4, None))
    monkeypatch.setattr("api.utils.get_world_point_world_frame", lambda *a, **kw: [.12, 0., -.4])
    back_project = Mock(return_value=patch)
    monkeypatch.setattr("touch.door_plane.depth_to_world", back_project)
    view = {"mode": "overview", "id": "near#0", "target": [.20, 0., -.4], "side": "near"}
    side = {"normal": [-1., 0., 0.], "tangent": [0., 1., 0.], "length": .20}

    frame = api._observe_opening(view, side, "port", .012)
    assert frame["face_shift"]["center"][0] == pytest.approx(.12)
    assert frame["face_shift"]["normal"] == pytest.approx([-1., 0., 0.])
    assert back_project.call_args.kwargs["roi"] != (0, 0, 256, 256)
    assert api._observe_opening({**view, "face_corrected": True}, side, "port", .012) is None
    api.locate_with_wrist_camera.assert_not_called()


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
