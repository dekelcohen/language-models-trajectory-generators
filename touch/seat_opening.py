"""Approach and calibrate a verified held tip against a scanned face."""

import math
import time

import numpy as np

from common_utils import pose_euler
from touch.device_scan import transit_waypoints
from touch.face_normal import face_normal_from_touches
from touch.grasp_check import MAX_SEATING_TIP_TILT


def seat_opening(scan, grasp, insert_depth, pad_half_width, read_pose, move, contact, insert, deadline, *,
                 transit=None):
    """Seat with one bounded calibration and insertion; never release or regrasp here."""
    opening = scan["opening"]
    port = np.asarray(opening["position"])
    axis = np.asarray(opening["axis"])
    axis /= np.linalg.norm(axis)
    tangent = np.array([-axis[1], axis[0], 0.])
    direction = np.asarray(grasp["feature_direction_hand"])
    if abs(direction[2]) > math.sin(MAX_SEATING_TIP_TILT):
        return {"outcome": "tip_not_horizontal"}
    yaw = math.atan2(axis[1], axis[0]) - math.atan2(direction[1], direction[0])
    c, s = math.cos(yaw), math.sin(yaw)
    off = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ grasp["feature_offset_hand"]
    uncertainty = grasp["uncertainty_m"]
    required = insert_depth + pad_half_width
    expected = float(off @ axis)
    if expected + uncertainty < required:
        return {"outcome": "insufficient_pad_clearance", "clearance_m": expected - pad_half_width}
    # Top-down trajectory convention: yaw of the EE's +Y column equals the closing direction.
    euler = list(pose_euler([0., 0., 0., yaw]))

    def pose(p):
        return p.tolist() + euler

    def go(p, accurate=False):
        commanded = np.asarray(p[:3]).copy()
        goal = commanded.copy()
        for _ in range(3 if accurate else 1):
            if time.monotonic() >= deadline or not move(commanded.tolist() + p[3:]):
                return False
            if not accurate:
                return True
            reached = read_pose()
            if reached is None:
                return False
            error = goal - reached[:3]
            if np.linalg.norm(error) <= .002:
                return True
            if np.linalg.norm(error) > .010:
                break
            commanded += error
        return False

    def blocked():
        return {"outcome": "timeout" if time.monotonic() >= deadline else
                "grasp_unavailable" if read_pose() is None else "approach_stalled"}

    side = scan["side"]
    mid = np.asarray(side["midpoint"])
    probe_dist = 2 * opening["search_half"] + insert_depth
    if abs((port - mid) @ tangent) + probe_dist + uncertainty >= side["length"] / 2:
        return {"outcome": "no_room_for_face_calibration"}
    state = read_pose()
    if state is None:
        return blocked()
    standoff = max(.012, 3 * uncertainty)
    hits = []
    for sign in (-1, 1):
        sample = port + sign * probe_dist * tangent
        outside = sample - off - standoff * axis
        if not hits:
            if transit is None:
                route = transit_waypoints(state, pose(outside), scan["safe_z"])[:-1]
            else:
                route = transit(state, pose(outside - max(.05, 2 * pad_half_width) * axis))
                if route is None:
                    return {"outcome": "approach_route_unavailable"}
            for waypoint in route:
                if not go(waypoint):
                    return blocked()
        if not go(pose(outside), accurate=True):
            return blocked()
        hit = contact(axis.tolist(), max_travel=standoff + 2 * uncertainty,
                      speed=.01, wall_budget_s=min(12., deadline - time.monotonic()))
        if hit["outcome"] != "contact" or hit.get("eef_pos") is None:
            if read_pose() is not None:
                go(pose(outside))
            return {"outcome": f"calibration_{hit['outcome']}"}
        hits.append(np.asarray(hit["eef_pos"]))
        if not go(pose(outside)):
            return blocked()

    try:
        normal = face_normal_from_touches(*hits, outward_hint=-axis)
    except ValueError:
        return {"outcome": "face_contact_mismatch"}
    if np.dot(normal, -axis) < math.cos(math.radians(5)):
        return {"outcome": "face_contact_mismatch"}
    axial = float((port - np.mean(hits, axis=0)) @ axis)
    if abs(axial - expected) > 2 * uncertainty:
        return {"outcome": "tool_offset_mismatch", "observed_m": expected, "contact_m": axial}
    if axial < required:
        return {"outcome": "insufficient_pad_clearance", "clearance_m": axial - pad_half_width}
    off += (axial - expected) * axis
    ready = pose(port - off - .005 * axis)
    if not go(ready, accurate=True):
        return blocked()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return {"outcome": "timeout"}
    return insert(axis.tolist(), tool_offset=off.tolist(), max_s=remaining, wall_budget_s=remaining,
                  search_line=opening["search_line"], search_half=opening["search_half"],
                  search_cross=opening["search_cross"])
