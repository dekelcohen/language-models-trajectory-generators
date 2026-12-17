"""touch.device_scan: footprint from measured points and side-view planning (pure geometry, no sim)."""
import math

import numpy as np
import pytest

from common_utils import side_grasp_pose
from sim_adapter.transforms import approach_axis_from_euler, ee_euler_from_approach
from touch.device_scan import (
    estimate_footprint,
    hand_yaw,
    label_sides,
    plan_side_views,
    refine_footprint,
    scan_views,
    shortest_yaw_delta,
    transit_waypoints,
    wrap_angle,
    wrap_half_turn,
)
from touch.scan_route import estimate_low_deck, scan_transit_route

L, W, H = 0.32, 0.22, 0.02


def _rot(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s], [s, c]])


def box_points(center, yaw, L=L, W=W, H=H, z0=0.0, step=0.005, sides=True, seed=0):
    """What an RGB-D view of a closed laptop base gives: its top plus some side-face points, with
    depth noise. Built in the box frame, then placed at ``center`` / ``yaw``."""
    rng = np.random.default_rng(seed)
    xs = np.arange(-L / 2, L / 2 + 1e-9, step)
    ys = np.arange(-W / 2, W / 2 + 1e-9, step)
    pts = [(x, y, z0 + H) for x in xs for y in ys]
    if sides:
        zs = np.arange(z0 + 0.003, z0 + H, 0.005)
        pts += [(x, s * W / 2, z) for x in xs for s in (-1, 1) for z in zs]
        pts += [(s * L / 2, y, z) for y in ys for s in (-1, 1) for z in zs]
    P = np.array(pts, float)
    P += rng.normal(0.0, 0.001, P.shape)
    P[:, :2] = P[:, :2] @ _rot(yaw).T + np.asarray(center, float)
    return P


def transform_pose(pose, phi, t):
    """Rotate an API pose about world Z by ``phi`` and translate by ``t`` (xy)."""
    xy = _rot(phi) @ np.asarray(pose[:2], float) + np.asarray(t, float)
    if len(pose) == 4:
        return [xy[0], xy[1], pose[2], pose[3] + phi]
    return [xy[0], xy[1], pose[2], pose[3], pose[4], pose[5] + phi]


def test_footprint_recovers_rectangle_and_side_evidence():
    fp = estimate_footprint(box_points([0.5, 0.1], 0.4), table_z=0.0)
    assert fp["ok"] and fp["complete"] and not fp["yaw_ambiguous"]
    assert np.allclose(fp["center"], [0.5, 0.1], atol=0.004)
    assert abs(wrap_half_turn(fp["yaw"] - 0.4)) < math.radians(1.0)
    assert abs(fp["length"] - L) < 0.012 and abs(fp["width"] - W) < 0.012
    assert abs(fp["z_top"] - H) < 0.004 and fp["z_bottom"] == 0.0
    assert all(sd["confirmed"] and sd["coverage"] > 0.9 for sd in fp["sides"].values())
    # the long sides' outward normals are +-v, the short ones +-u
    assert fp["sides"]["+v"]["kind"] == "long" and fp["sides"]["+u"]["kind"] == "short"
    assert abs(fp["sides"]["+v"]["length"] - fp["length"]) < 1e-6


def test_low_deck_fit_does_not_promote_a_lid_to_the_port_face():
    center, yaw, bottom = [.46, .22], .42, .08
    deck = box_points(center, yaw, z0=bottom, step=.009)
    xx, zz = np.meshgrid(np.linspace(-.16, .16, 54), np.linspace(.10, .35, 40))
    lid = np.c_[xx.ravel(), np.full(xx.size, .11)] @ _rot(yaw).T + center
    lid = np.c_[lid, zz.ravel()]
    cloud = np.vstack([deck, lid])
    assert estimate_footprint(cloud)["z_top"] > .30
    fit = estimate_low_deck(cloud)
    assert fit["ok"] and fit["z_top"] == pytest.approx(bottom + H, abs=.005)
    assert fit["z_bottom"] == pytest.approx(bottom, abs=.01)
    assert abs(wrap_half_turn(fit["yaw"] - yaw)) < .03


def test_low_deck_rejects_lid_returns_even_when_raw_fit_still_looks_low():
    deck = box_points([.46, .22], 0., z0=.08)
    xx, zz = np.meshgrid(np.linspace(.3, .62, 70), np.linspace(.103, .14, 15))
    lid = np.c_[xx.ravel(), np.linspace(.32, .40, xx.size), zz.ravel()]
    cloud = np.vstack([deck, lid])
    raw = estimate_footprint(cloud)
    assert raw["height"] < .3 * raw["width"] and raw["z_top"] > .125
    fit = estimate_low_deck(cloud)
    assert fit["z_top"] == pytest.approx(.10, abs=.005)
    assert fit["width"] == pytest.approx(W, abs=.01)


def test_footprint_correction_moves_one_face_and_rebuilds_corners():
    fp = estimate_footprint(box_points([.46, .22], .42))
    sd = fp["sides"]["-v"]
    face = {"center": np.asarray(sd["midpoint"]) + .08 * np.asarray(sd["normal"]),
            "normal": sd["normal"]}
    revised = refine_footprint(fp, "-v", face)
    assert revised is not None
    assert revised["width"] == pytest.approx(fp["width"] + .08)
    assert np.allclose(revised["sides"]["-v"]["midpoint"], face["center"], atol=2e-4)
    assert revised["sides"]["+v"]["midpoint"] == pytest.approx(fp["sides"]["+v"]["midpoint"], abs=2e-4)
    assert revised["sides"]["+u"]["length"] == pytest.approx(revised["width"], abs=2e-4)
    assert label_sides(fp, [0., 0., 0.])[0]["axis_id"] == label_sides(revised, [0., 0., 0.])[0]["axis_id"]
    assert refine_footprint(fp, "-v", dict(face, normal=sd["tangent"])) is None

def test_transit_ignores_off_route_height_but_keeps_an_on_route_blocker():
    deck = estimate_footprint(box_points([.50, .30], 0.))
    a = [.3, .04, .23, math.pi, 0., 0.]
    b = [.65, .04, .23, math.pi, 0., 0.]
    off_path = [[.45, .35, .64]]
    assert scan_transit_route(a, b, deck, off_path, [0., 0., 0.], .06) == [b]
    blocker = [[.46, y, z] for y in np.arange(-.50, .75, .02) for z in np.arange(.02, .83, .02)]
    assert scan_transit_route(a, b, deck, blocker + off_path, [0., 0., 0.], .06) is None


def test_transit_escapes_start_overlap_without_raising_into_it():
    deck = estimate_footprint(box_points([.50, .35], 0.))
    a = [.30, .04, .36, math.pi, 0., 0.]
    b = [.56, .04, .35, math.pi, 0., 0.]
    over_start = [[x, .04, .40] for x in np.linspace(.31, .40, 20)]
    route = scan_transit_route(a, b, deck, over_start, [0., 0., 0.], .06)
    assert route is not None
    assert route[0][:2] == a[:2] and route[0][2] < .25
    assert route[-1] == b


def test_ring_transit_goes_around_chassis_and_turns_before_approach():
    deck = dict(center=[.45, .24], u=[1., 0.], v=[0., 1.], length=.35, width=.28,
                z_bottom=.04, z_top=.07, corners=[[.625, .38], [.275, .38], [.275, .10], [.625, .10]])
    lid = [[x, .25, z] for x in np.linspace(.29, .61, 20) for z in np.linspace(.07, .30, 14)]
    start = [.35, .02, .12, math.pi, 0., 0.]
    goal = [.35, .46, .12, math.pi, .5, .2]
    diagnostics = {}
    route = scan_transit_route(start, goal, deck, lid, [0., 0., 0.], .06, diagnostics=diagnostics)
    assert diagnostics["direct"][0] == "chassis_clearance"
    assert diagnostics["selected"] == "ring"
    assert route[-1] == goal
    assert all(p[3:] == start[3:] for p in route[:-2])
    assert route[-3][:3] == route[-2][:3] and route[-2][3:] == goal[3:]
    for a, b in zip([start, *route], route):
        samples = np.linspace(a[:2], b[:2], 25)
        assert not np.any((.275 < samples[:, 0]) & (samples[:, 0] < .625) &
                          (.10 < samples[:, 1]) & (samples[:, 1] < .38))

@pytest.mark.parametrize("yaw", [math.pi / 2 - 0.01, math.pi / 2 + 0.01, -math.pi / 2 + 0.003, math.pi])
def test_footprint_yaw_wraps_to_half_turn(yaw):
    fp = estimate_footprint(box_points([0.45, -0.1], yaw), table_z=0.0)
    assert -math.pi / 2 < fp["yaw"] <= math.pi / 2
    assert abs(wrap_half_turn(fp["yaw"] - yaw)) < math.radians(1.0)
    assert math.atan2(fp["u"][1], fp["u"][0]) == pytest.approx(fp["yaw"], abs=1e-4)
    # v is u turned +90 deg
    assert np.allclose(fp["v"], [-fp["u"][1], fp["u"][0]], atol=1e-4)


def test_angle_helpers_wrap():
    assert wrap_angle(math.pi) == pytest.approx(math.pi)
    assert wrap_angle(-math.pi) == pytest.approx(math.pi)
    assert wrap_angle(3 * math.pi / 2) == pytest.approx(-math.pi / 2)
    assert shortest_yaw_delta(math.radians(170), math.radians(-170)) == pytest.approx(math.radians(20))
    assert shortest_yaw_delta(math.radians(-170), math.radians(170)) == pytest.approx(math.radians(-20))
    assert hand_yaw([0, 0, 0, 0.7]) == pytest.approx(0.7)
    # len-6 side pose: fingers close horizontally, perpendicular to the approach azimuth
    assert hand_yaw(side_grasp_pose(0, 0, 0, 0.0, 1.0)) == pytest.approx(1.0 + math.pi / 2)


def test_degenerate_and_partial_inputs_are_not_trusted():
    assert estimate_footprint(np.zeros((10, 3)))["reason"] == "too_few_points"
    line = np.c_[np.linspace(0.3, 0.6, 200), np.full(200, 0.1), np.full(200, 0.02)]
    assert estimate_footprint(line)["reason"] == "degenerate_footprint"
    nan_cloud = np.full((500, 3), np.nan)
    assert estimate_footprint(nan_cloud)["reason"] == "too_few_points"
    with pytest.raises(ValueError):
        plan_side_views(estimate_footprint(line), [0, 0, 0])
    assert scan_views(line, [0, 0, 0])["ok"] is False

    # half of the +v long edge is occluded (e.g. by a cable): that side must not count as measured
    P = box_points([0.5, 0.0], 0.0)
    P = P[~((P[:, 1] > W / 2 - 0.03) & (P[:, 0] > 0.48))]
    fp = estimate_footprint(P, table_z=0.0)
    assert fp["ok"] and not fp["complete"] and fp["warnings"]
    assert not fp["sides"]["+v"]["confirmed"]
    assert all(fp["sides"][k]["confirmed"] for k in ("-v", "+u", "-u"))
    plan = plan_side_views(fp, [0.0, 0.0, 0.0], standoff_m=0.25, adapt=False,
                           reach={"max_xy_m": 2.0, "max_3d_m": 2.0, "min_xy_m": 0.0})
    by_axis = {v["side"]: v for v in plan["views"]}
    left = [s for s in plan["sides"] if s["axis_id"] == "+v"][0]["id"]
    assert by_axis[left]["confirmed"] is False
    assert by_axis[left]["standoff_m"] == pytest.approx(0.30)  # unconfirmed: extra stand-off
    assert by_axis["near"]["standoff_m"] == pytest.approx(0.25)


def test_side_labels_are_robot_relative():
    fp = estimate_footprint(box_points([0.5, 0.0], 0.0), table_z=0.0)
    ids = {s["id"]: s["normal"][:2] for s in label_sides(fp, [0.0, 0.0, 0.0])}
    assert np.allclose(ids["near"], [-1, 0], atol=5e-3)
    assert np.allclose(ids["far"], [1, 0], atol=5e-3)
    assert np.allclose(ids["right"], [0, -1], atol=5e-3)  # robot at -x looking +x: right is -y
    assert np.allclose(ids["left"], [0, 1], atol=5e-3)
    # same device seen from a base on its +y side
    ids = {s["id"]: s["normal"][:2] for s in label_sides(fp, [0.5, 0.6, 0.0])}
    assert np.allclose(ids["near"], [0, 1], atol=5e-3)


def test_views_look_at_targets_with_api_pose_convention():
    fp = estimate_footprint(box_points([0.5, 0.05], 0.3), table_z=0.0)
    plan = plan_side_views(fp, [0.0, 0.0, 0.0], [0.35, 0.0, 0.40, 0.0])
    feas = [v for v in plan["views"] if v["feasible"]]
    assert len(feas) >= 3
    for v in feas:
        pose, tgt = np.asarray(v["pose"]), np.asarray(v["target"])
        assert len(v["pose"]) == 6
        look = (tgt - pose[:3]) / np.linalg.norm(tgt - pose[:3])
        assert np.allclose(approach_axis_from_euler(pose[3:]), look, atol=2e-3)
        assert np.linalg.norm(tgt - pose[:3]) == pytest.approx(v["standoff_m"], abs=2e-3)
        # the hand stays outside the device and above the table, looking down
        assert pose[2] > tgt[2] and look[2] < 0
        n = np.asarray(v["normal"][:2])
        assert (pose[:2] - tgt[:2]) @ n > 0.05
        # same Euler as the repo's approach-frame builder (side_grasp_pose with a downward tilt)
        assert np.allclose(pose[3:], ee_euler_from_approach(v["tilt"], v["azimuth"], v["roll"]), atol=1e-4)
        assert abs(v["yaw_delta"]) <= math.pi / 2 + 1e-4  # roll flip keeps the wrist turn short


def test_near_side_first_and_far_side_unreachable():
    fp = estimate_footprint(box_points([0.62, 0.0], 0.0), table_z=0.0)
    plan = plan_side_views(fp, [0.0, 0.0, 0.0])
    views = plan["views"]
    assert views[0]["side"] == "near" and views[0]["feasible"]
    far = [v for v in views if v["side"] == "far"][0]
    assert not far["feasible"] and "beyond_reach_xy" in far["reasons"]
    assert views[-1] is far  # infeasible views come last
    assert [v["order"] for v in views] == list(range(len(views)))
    # with an arm that reaches further, the far side becomes a view as well
    plan = plan_side_views(fp, [0.0, 0.0, 0.0],
                           reach={"max_xy_m": 1.3, "max_3d_m": 1.4, "max_xy_back_m": 1.3})
    assert all(v["feasible"] for v in plan["views"])


def test_near_side_adapts_when_nominal_view_hits_the_base():
    fp = estimate_footprint(box_points([0.5, 0.0], 0.0), table_z=0.0)
    nominal = plan_side_views(fp, [0.0, 0.0, 0.0], adapt=False)
    near = [v for v in nominal["views"] if v["side"] == "near"][0]
    assert not near["feasible"] and "too_close_to_base" in near["reasons"]
    near = [v for v in plan_side_views(fp, [0.0, 0.0, 0.0])["views"] if v["side"] == "near"][0]
    assert near["feasible"] and near["adapted"]
    assert near["elevation_deg"] > 35.0 or near["standoff_m"] < 0.30


@pytest.mark.parametrize("phi,t", [(0.0, [0.0, 0.0]), (1.1, [0.2, -0.3]), (-2.6, [-0.4, 0.5]), (math.pi, [0.1, 0.1])])
def test_plan_is_equivariant_to_scene_rigid_motion(phi, t):
    """Moving / rotating robot + device together moves the plan with them: no scene coordinates."""
    base0, ee0 = [0.0, 0.0, 0.0], [0.3, -0.05, 0.35, 0.2]
    P0 = box_points([0.5, 0.08], 0.35)
    ref = plan_side_views(estimate_footprint(P0, 0.0), base0, ee0, mode="close")
    P = P0.copy()
    P[:, :2] = P[:, :2] @ _rot(phi).T + t
    base = list(_rot(phi) @ base0[:2] + t) + [0.0]
    got = plan_side_views(estimate_footprint(P, 0.0), base, transform_pose(ee0, phi, t), mode="close")
    assert [v["id"] for v in got["views"]] == [v["id"] for v in ref["views"]]
    assert got["safe_z"] == pytest.approx(ref["safe_z"], abs=1e-3)
    for a, b in zip(ref["views"], got["views"]):
        assert a["feasible"] == b["feasible"] and a["roll"] == pytest.approx(b["roll"])
        assert np.allclose(transform_pose(a["target"] + [0.0], phi, t)[:3], b["target"], atol=3e-3)
        assert np.allclose(transform_pose(a["pose"], phi, t)[:3], b["pose"][:3], atol=3e-3)
        assert wrap_angle(b["hand_yaw"] - a["hand_yaw"] - phi) == pytest.approx(0.0, abs=2e-3)
        if a["yaw_delta"] is not None:
            assert b["yaw_delta"] == pytest.approx(a["yaw_delta"], abs=2e-3)


def test_transit_goes_over_device_and_lid_but_slides_along_a_side():
    fp = estimate_footprint(box_points([0.5, 0.0], 0.0), table_z=0.0)
    near_pose = [0.28, 0.0, 0.06, 3.14159, 1.2, 0.0]
    far_pose = [0.70, 0.0, 0.06, 3.14159, -1.2, 0.0]
    w = transit_waypoints(near_pose, far_pose, 0.12, fp)
    assert len(w) == 3 and w[0][2] == pytest.approx(0.12) and w[1][2] == pytest.approx(0.12)
    assert w[0][3:] == near_pose[3:] and w[1][3:] == far_pose[3:] and w[-1] == far_pose
    # along the near side, outside the footprint: no need to lift
    assert transit_waypoints(near_pose, [0.28, 0.08, 0.06] + near_pose[3:], 0.12, fp) == \
        [[0.28, 0.08, 0.06] + near_pose[3:]]
    # a len-4 start stays len-4 on the lift
    assert len(transit_waypoints([0.5, 0.0, 0.05, 0.0], far_pose, 0.12)[0]) == 4

    # a measured open lid along the far edge raises the safe height
    lid = np.array([[0.5 + L / 2, y, z] for y in np.linspace(-W / 2, W / 2, 30) for z in np.linspace(0.02, 0.24, 20)])
    plan = plan_side_views(fp, [0.0, 0.0, 0.0], obstacle_points=lid)
    assert plan["safe_z"] == pytest.approx(0.24 + 0.10, abs=0.005)
    for v in plan["views"]:
        for wp in v["transit"] or []:
            assert wp[2] >= plan["safe_z"] - 1e-6 or wp == v["pose"]


def test_lid_behind_far_side_blocks_view_from_obstacle_points():
    fp = estimate_footprint(box_points([0.45, 0.0], 0.0), table_z=0.0)
    # a wall of measured points right where the far view's hand would be
    far0 = [v for v in plan_side_views(fp, [0.0, 0.0, 0.0], adapt=False)["views"] if v["side"] == "far"][0]
    p = np.asarray(far0["pose"][:3])
    wall = p + np.array([[0.0, dy, dz] for dy in np.linspace(-0.05, 0.05, 11) for dz in np.linspace(-0.05, 0.05, 11)])
    far = [v for v in plan_side_views(fp, [0.0, 0.0, 0.0], obstacle_points=wall, adapt=False)["views"]
           if v["side"] == "far"][0]
    assert not far["feasible"] and "obstacle_near_hand" in far["reasons"]
