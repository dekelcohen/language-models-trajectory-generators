from unittest.mock import Mock

import numpy as np
from PIL import Image

import config
from api import API
from helpers.active_vision import ViewScan, watch_region


def test_geometry_and_visual_review_both_gate_completion(monkeypatch, tmp_path):
    head, wrist = tmp_path / "head.png", tmp_path / "wrist.png"
    for path in (head, wrist):
        Image.new("RGB", (64, 48)).save(path)
    monkeypatch.setattr(config, "images_folder", str(tmp_path))
    monkeypatch.setattr(config, "rgb_image_head_path", str(head))
    monkeypatch.setattr(config, "rgb_image_wrist_path", str(wrist))
    monkeypatch.setattr("api.utils.get_intrinsics_extrinsics",
                        lambda *args: (None, None, np.eye(4), np.eye(4)))
    monkeypatch.setattr("api.utils.project_3d_world_pos_to_2d_pixel", lambda *args: [32, 24])
    api = API.__new__(API)
    api.logger = Mock()
    api.cam_info = {"head": {"viewMatrix": True}, "wrist": {"viewMatrix": True}}
    api.head_camera_position = [0., 0., .3]
    api.wrist_camera_position = [.2, 0., .05]
    api.head_camera_orientation_q = api.wrist_camera_orientation_q = [0., 0., 0., 1.]
    api._capture_head_image_and_depth = Mock()
    api.focus_wrist_camera = Mock(return_value={"outcome": "centered"})
    api._review_active_snapshot = Mock(side_effect=lambda label, frame, goals: ["top", "side"])
    goals = {"top": ("top is visible", 65, 90), "side": ("side is visible", 0, 40)}
    head_view = {"camera": "head"}
    side_view = {"camera": "wrist", "bearing": 0., "elevation_deg": 25.}
    result = api.inspect_views("plug", "USB plug", [0., 0., 0.], goals, [head_view])
    assert result["outcome"] == "needs_views" and result["remaining"] == ["side"]
    result = api.inspect_views("plug", "USB plug", [0., 0., 0.], goals,
                               [head_view, {"camera": "wrist", "helps": ["top"]}, side_view],
                               clearance_z=.3)
    assert result["outcome"] == "satisfied"
    assert result["evidence"]["top"]["camera"] == "head"
    assert result["evidence"]["side"]["camera"] == "wrist"
    assert set(p.name for p in tmp_path.glob("active_vision_*.png")) == {
        "active_vision_0001_head.png", "active_vision_0002_wrist.png"}
    api.focus_wrist_camera.assert_called_once()
    api._capture_head_image_and_depth.assert_called_once()
    assert [list(c.args[2]) for c in api._review_active_snapshot.call_args_list] == [["top"], ["side"]]
    same = api.inspect_views("renamed-plug", "USB plug", [0., 0., 0.], goals, [head_view])
    assert same == result
    api._capture_head_image_and_depth.assert_called_once()


def test_view_limit_and_timeout_do_not_start_extra_capture(monkeypatch):
    clock = 0.
    monkeypatch.setattr("helpers.active_vision.time.monotonic", lambda: clock)
    views = [{"camera": "head"}, {"camera": "wrist"}]
    goals = {"top": ("top is visible", 65, 90)}
    capture = Mock(return_value={"outcome": "captured", "elevation_deg": 80})
    review = Mock(return_value=[])
    scan = ViewScan(5., 1)
    assert scan.run(views, goals, capture, review)["outcome"] == "view_limit"
    clock = 5.
    assert scan.run(views[::-1], goals, capture, review)["outcome"] == "view_limit"
    capture.assert_called_once()
    review.assert_called_once()

    def late_capture(view, deadline):
        nonlocal clock
        clock = deadline
        return {"outcome": "captured", "elevation_deg": 80}

    review.reset_mock()
    clock = 0.
    scan = ViewScan(5., 3)
    result = scan.run(views, goals, late_capture, review)
    assert result["outcome"] == "timeout" and len(result["attempts"]) == 1
    review.assert_not_called()


def test_motion_watch_does_not_bridge_an_ambiguous_detection():
    def hit(x):
        return {"position": [x, 0., 0.]}

    sample = Mock(side_effect=[
        (0., [hit(.1)]), (1., [hit(.14), hit(.22)]), (2., [hit(.22)]),
        (3., [hit(.26), hit(1.0)]), (4., [hit(.30)]),
    ])
    from time import monotonic
    result = watch_region(sample, [0., 0., 0.], .5, 5, monotonic() + 10, displacement=.03)
    assert result["outcome"] == "displaced"
    assert len(result["samples"]) == 4
    assert result["samples"][1]["hit"] is None
    assert result["displacement_m"] > .03


def test_watch_uses_fresh_camera_capture_and_stops_at_first_match():
    api = API.__new__(API)
    api._capture_head_image_and_depth = Mock()
    api.locate_with_wrist_camera = Mock(side_effect=[[], [{"position": [.2, .30, .1]}]])
    result = api.watch_target("distinct plug", [.2, .30, .1], .1, max_samples=4)
    assert result["outcome"] == "visible"
    assert api._capture_head_image_and_depth.call_count == 2
    api.locate_with_wrist_camera.assert_called_with("distinct plug", camera="head", max_points=3, capture=False)
