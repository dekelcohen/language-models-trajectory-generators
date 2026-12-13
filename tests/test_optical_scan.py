import math

import numpy as np
import pytest

from sim_adapter.camera_math import gl_projection_matrix, gl_view_matrix, virtual_wrist_look_at
from sim_adapter.transforms import approach_axis_from_euler, ee_euler_from_approach, quat_angle_between, quat_from_euler
from touch.device_scan import estimate_footprint, plan_side_views
from touch.optical_scan import WristOptics


@pytest.mark.parametrize("heading", [0., 1.1])
def test_calibrated_overview_frames_face_for_offset_wrist(heading):
    a = np.array([math.cos(heading), math.sin(heading)])
    b = np.array([-a[1], a[0]])
    center = np.array([.42, .29])
    points = [[*(center + x * a + y * b), .075]
              for x in np.linspace(-.14, .14, 35) for y in np.linspace(-.10, .10, 25)]
    footprint = estimate_footprint(points, .05)
    mount = dict(pullback=.40, lateral_shift=.30, up_shift=-.20, link_z_offset=0., look_ahead=.05)
    projection = np.array(gl_projection_matrix(60., 1., .01, 100.)).reshape(4, 4, order="F")
    optics = WristOptics.from_capture(projection, None, None, mount)
    plan = plan_side_views(footprint, [0., 0., 0.], optics=optics, opening_width=.012)
    view = next(v for v in plan["views"] if v["side"] == "near")
    assert view["feasible"], view["reasons"]
    side = next(s for s in plan["sides"] if s["id"] == "near")
    hand = view["pose"]
    eye, aim = virtual_wrist_look_at(hand[:3], approach_axis_from_euler(hand[3:]), mount)
    matrix = np.array(gl_view_matrix(eye, aim, [0., 0., 1.])).reshape(4, 4, order="F")
    for xy in side["endpoints"]:
        clip = projection @ matrix @ [*xy, view["target"][2], 1.]
        assert clip[3] > 0
        assert max(abs(clip[:2] / clip[3])) < .87
    assert (eye - view["target"]) @ side["normal"] > 0.
    assert view["camera_position"] == pytest.approx(eye, abs=1e-5)
    assert np.linalg.norm(np.subtract(hand[:3], eye)) > .3


def test_rigid_camera_extrinsics_follow_hand_rotation():
    pose = [.10, .20, .30, 0., 0., 0.]
    eye = np.array(pose[:3]) + [.03, 0., .05]
    ground_view = np.array(gl_view_matrix(eye, eye + [1., 0., 0.], [0., 0., 1.])).reshape(4, 4, order="F")
    optics = WristOptics.from_capture(np.eye(4), ground_view, pose)
    rotated = optics.extrinsics([0., 0., math.pi / 2])
    assert rotated[:3, 3] == pytest.approx([0., .03, .05])
    assert -rotated[:3, 2] == pytest.approx([0., 1., 0.])
    goal = pose[:3] + [0., 0., math.pi]
    assert optics.nearest_equivalent_pose(pose, goal) == goal


def test_virtual_camera_keeps_view_while_avoiding_a_hand_flip():
    mount = dict(pullback=.40, lateral_shift=.30, up_shift=-.20, link_z_offset=0., look_ahead=.05)
    optics = WristOptics.from_capture(np.eye(4), None, None, mount)
    start = [.10, .20, .30, *ee_euler_from_approach(.7, .4, math.pi)]
    goal = [.12, .23, .30, *ee_euler_from_approach(.8, .2, 0.)]

    next_pose = optics.nearest_equivalent_pose(start, goal)
    assert next_pose[:3] == goal[:3]
    np.testing.assert_allclose(optics.extrinsics(next_pose[3:]), optics.extrinsics(goal[3:]), atol=1e-10)
    assert quat_angle_between(quat_from_euler(start[3:]), quat_from_euler(next_pose[3:])) < .3
