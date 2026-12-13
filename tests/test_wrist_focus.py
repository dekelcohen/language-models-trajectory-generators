from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

import config
from api import API, wrist_locate_prompt
from sim_adapter.camera_math import gl_projection_matrix
from sim_adapter.transforms import approach_axis_from_euler
from touch.wrist_focus import centering_shift, crop_box, full_frame_pixel, hits_near_jaws


def test_centering_shift_uses_camera_axes_and_does_not_change_range():
    view = np.array([[0, -1, 0, .1], [1, 0, 0, -.2], [0, 0, 1, -.4], [0, 0, 0, 1]])
    target = np.array([.25, .13, .2])
    shift = centering_shift(view, target)
    assert shift == pytest.approx([.05, .03, 0])
    assert (view @ np.r_[target - shift, 1])[:3] == pytest.approx([0, 0, -.2])
    assert centering_shift(view, [.25, .13, .5]) is None


def test_crop_near_image_edge_retains_scale_and_source_coordinates():
    size = 200, 120
    box = crop_box(size, (10, 112), zoom=2)
    assert box == (0, 60, 100, 120)
    assert full_frame_pixel((99.5, 59.5), box, size) == pytest.approx((49.5, 89.5))


def test_port_behind_jaws_is_not_discarded_by_pixel_overlap():
    plug = {"pixel": [122, 115], "position": [.41, .20, .09]}
    port = {"pixel": [122, 115], "position": [.58, .20, .04]}
    assert hits_near_jaws([plug, port], [115, 115], 25, [.40, .20, .09], .04) == [plug]


def test_focus_moves_at_clearance_then_compensates_for_camera_offset(tmp_path, monkeypatch):
    source = tmp_path / "wrist.png"
    Image.new("RGB", (200, 120)).save(source)
    monkeypatch.setattr(config, "rgb_image_wrist_path", str(source))
    api = API.__new__(API)
    pose = [.3, .2, .30, 0., 0., 0.]
    waypoints = []
    api.get_robot_state = lambda: dict(eef_pos=pose[:3], eef_euler=pose[3:], base_pos=[0., 0., 0.],
                                       rotation=0., gripper_open=True)

    def move(goal, *, require_verified):
        assert not require_verified
        waypoints.append(goal)
        pose[:] = goal
        return True

    def capture():
        api.wrist_camera_position = np.asarray(pose[:3]) + [.09, 0., .05]
        api.wrist_camera_orientation_q = [0., 0., 0., 1.]
        matrix = np.eye(4)
        matrix[:3, 3] = -api.wrist_camera_position
        api.cam_info = {"wrist": {"viewMatrix": matrix.ravel(order="F").tolist(),
                                  "projectionMatrix": gl_projection_matrix(60, 200 / 120, .01, 10)}}
        api._wrist_frame_id = getattr(api, "_wrist_frame_id", 0) + 1

    api._move_scan_eef = move
    api._capture_head_image_and_depth = Mock(side_effect=capture)
    result = api.focus_wrist_camera([.3, .4, .10], .34)
    assert result == {"outcome": "centered", "pixel": [100, 60]}
    assert waypoints[-1][:3] == pytest.approx([.21, .4, .24])
    assert waypoints[-2][:3] == pytest.approx([.21, .4, .34])
    assert api._capture_head_image_and_depth.call_count == 2


def test_oblique_view_changes_sightline_without_descending_below_standoff():
    api = API.__new__(API)
    api.get_robot_state = Mock(return_value=dict(eef_pos=[.3, .2, .30], eef_euler=[0., 0., 0.],
                                               base_pos=[0., 0., 0.], rotation=0., gripper_open=True))
    api._move_scan_eef = Mock(return_value=True)
    api._capture_head_image_and_depth = Mock()
    api.cam_info = None
    api.wrist_camera_position = api.wrist_camera_orientation_q = None
    target = np.array([.3, .4, .10])
    assert api.focus_wrist_camera(target, .34, bearing=np.pi / 2)["outcome"] == "wrist_unavailable"
    goal = api._move_scan_eef.call_args.args[0]
    assert goal[1] > target[1]
    assert goal[2] == pytest.approx(.24)
    ray = target - goal[:3]
    assert approach_axis_from_euler(goal[3:]) == pytest.approx(ray / np.linalg.norm(ray), abs=5e-5)


@pytest.mark.parametrize("camera, include_held", [("wrist", False), ("head", True), ("head", False)])
def test_zoomed_model_point_uses_original_depth_pixel_and_reuses_capture(tmp_path, monkeypatch,
                                                                        camera, include_held):
    source = tmp_path / "wrist.png"
    Image.new("RGB", (200, 120)).save(source)
    np.save(tmp_path / "depth.npy", np.ones((120, 200), dtype=np.float32))
    monkeypatch.setattr(config, f"rgb_image_{camera}_path", str(source))
    monkeypatch.setattr(config, f"depth_image_{camera}_path", str(tmp_path / "depth.png"))
    monkeypatch.setattr(config, "images_folder", str(tmp_path))
    monkeypatch.setattr("llm_providers.model_registry.get_model_info",
                        lambda model: SimpleNamespace(pointing_coords_format="xy_pixels"))
    infer = Mock(return_value=[{"content": '[{"point":[100,60],"label":"edge"}]'}])
    monkeypatch.setattr("api.models.call_llm_cached", infer)
    sampled = Mock(return_value=(.5, {}))
    monkeypatch.setattr("api.utils.sample_surface_depth", sampled)
    unproject = Mock(return_value=[.2, .4, .1])
    monkeypatch.setattr("api.utils.get_world_point_world_frame", unproject)
    project = Mock(return_value=[140, 80])
    monkeypatch.setattr("api.utils.project_3d_world_pos_to_2d_pixel", project)
    api = API.__new__(API)
    api.trajectory_step = api._wrist_capture_step = 4
    api._wrist_frame_id = 1
    api._wrist_focus = (1, [140, 80])
    api.cam_info = {camera: {"viewMatrix": [1]}}
    setattr(api, f"{camera}_camera_position", [0, 0, .5])
    setattr(api, f"{camera}_camera_orientation_q", [0, 0, 0, 1])
    api.args = SimpleNamespace(planner_perception_vlm="test", max_tokens=50, reasoning_effort=None)
    api.main_connection = api.client = api.llm_cache = None
    api.logger = Mock()
    api.task = SimpleNamespace()
    api._capture_head_image_and_depth = Mock()
    api.get_robot_state = Mock(return_value=dict(eef_pos=[.2, .4, .1], gripper_holding=False))

    hit, = api.locate_with_wrist_camera("edge", capture=False, include_held=include_held, zoom=2, camera=camera)
    assert hit["pixel"] == [140, 80]
    assert sampled.call_args.args[1:] == (140, 80)
    assert sampled.call_args.kwargs == ({"radius": 0} if include_held else {})
    assert unproject.call_args.args[2] == camera
    assert project.call_count == int(include_held)
    assert infer.call_args.kwargs["image_paths"][0].endswith("_crop.png")
    assert ("held in the jaws" in infer.call_args.args[3]) == include_held
    api._capture_head_image_and_depth.assert_not_called()
    api.trajectory_step += 1
    assert api.locate_with_wrist_camera("edge", capture=False, zoom=2) == []
    assert infer.call_count == 1


def test_held_pointing_prompt_allows_only_visible_held_part_landmarks():
    held = wrist_locate_prompt("tip end", 1, "pixels", include_held=True)
    external = wrist_locate_prompt("port", 1, "pixels")
    assert "held in the jaws" in held
    assert "return [] if it is occluded" in held
    assert "Never point at an object held" not in held
    assert "Never point at an object held" in external


def test_fingertip_pose_to_command_preserves_yaw_and_offsets_away_from_part():
    api = API.__new__(API)
    api.args = SimpleNamespace(robot="franka")
    eef = [.2, .4, .08, .5]
    command = api.fingertip_to_command_pose(eef)
    assert command == pytest.approx([.2, .4, .08 + config.gripper_depth_offset_franka, .5])


def test_held_scan_checks_command_reach_not_just_fingertip_waypoint():
    api = API.__new__(API)
    api.args = SimpleNamespace(robot="franka")
    api.logger = Mock()
    api.get_robot_state = Mock(return_value={"base_pos": [0., 0., 0.]})
    outside = [.70, 0., .68, 0., np.pi, 0.]
    api._scan_pose = Mock(return_value=[.5, 0., .6, 0., np.pi, 0.])
    api.generate_linear_trajectory = Mock(return_value=SimpleNamespace(
        points=[api._scan_pose(), outside], desc="scan"))
    api.execute_trajectory = Mock()

    assert not api._move_scan_eef(outside)
    api.execute_trajectory.assert_not_called()
