"""Grasp checks based on observed geometry and robot proprioception."""

import math

import numpy as np

from config import GRASP_JAW_DRIFT_M

MAX_SEATING_TIP_TILT = math.radians(15)


def _point(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("expected a finite 3D point in world metres")
    return p


def _unit(value):
    p = _point(value)
    norm = np.linalg.norm(p)
    if norm < 1e-8:
        raise ValueError("direction or jaw span is zero")
    return p / norm


def _unrotate(vector, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    x, y, z = vector
    return [float(c * x + s * y), float(-s * x + c * y), float(z)]


def plan_grasp(jaw_points, center=None, feature=None, uncertainty_m=0.003, section_height_m=None,
               feature_clearance_m=None):
    """Make a pinch plan from two opposing observed surfaces, not an object box."""
    p, q = map(_point, jaw_points)
    uncertainty = float(uncertainty_m)
    if not math.isfinite(uncertainty) or uncertainty <= 0:
        raise ValueError("uncertainty_m must be positive and finite")
    across = q - p
    span = float(np.linalg.norm(across))
    if span <= 2 * uncertainty:
        raise ValueError("jaw span is not resolved at the supplied uncertainty")
    axis = across / span
    center = (p + q) / 2 if center is None else _point(center)
    feature = None if feature is None else _point(feature)
    if feature_clearance_m is not None:
        clearance = float(feature_clearance_m)
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("feature_clearance_m must be nonnegative and finite")
        if feature is None:
            raise ValueError("a feature observation is required to check its clearance")
    if section_height_m is not None:
        section_height_m = float(section_height_m)
        if not math.isfinite(section_height_m) or section_height_m <= 0:
            raise ValueError("section_height_m must be positive and finite")
    rotation = math.atan2(axis[1], axis[0]) if abs(axis[2]) < math.sin(math.radians(20)) else None
    return {"center": center.tolist(), "closing_axis": axis.tolist(), "span_m": span,
            "rotation": rotation, "uncertainty_m": uncertainty,
            "feature": None if feature is None else feature.tolist(), "section_height_m": section_height_m,
            "feature_clearance_m": feature_clearance_m}


def check_closure(plan, robot, touched_top_z=None, closing_axis=None):
    """Compare actual contact pose and jaw gap with the observed cross-section."""
    width, yaw, pos = (robot.get(k) for k in ("gripper_width", "rotation", "eef_pos"))
    if not robot.get("gripper_holding") or width is None or not math.isfinite(width) or pos is None:
        return {"ok": False, "reason": "no_measured_hold"}
    if closing_axis is None and yaw is None:
        return {"ok": False, "reason": "unknown_closing_axis"}
    axis = (_unit(closing_axis) if closing_axis is not None
            else np.array([math.cos(yaw), math.sin(yaw), 0.0]))
    tol = plan["uncertainty_m"]
    span = plan["span_m"]
    center = _point(plan["center"]).copy()
    height = plan["section_height_m"]
    if touched_top_z is not None and height is not None:
        center[2] = float(touched_top_z) - height / 2
    pos = _point(pos)
    width = float(width)
    reason = "ok"
    if abs(width - span) > 2 * tol:
        reason = "jaw_gap_mismatch"
    elif abs(float(axis @ _point(plan["closing_axis"]))) < math.cos(math.radians(20)):
        reason = "closing_axis_mismatch"
    elif abs(float(pos[2] - center[2])) > tol:
        reason = "grasp_height_mismatch"
    elif np.linalg.norm((pos - center)[:2]) > 2 * tol:
        reason = "grasp_center_mismatch"
    elif plan["feature_clearance_m"] is not None:
        feature_delta = _point(plan["feature"]) - pos
        along = feature_delta - axis * (feature_delta @ axis)
        if np.linalg.norm(along[:2]) <= plan["feature_clearance_m"] + tol:
            reason = "feature_not_clear"
    return {"ok": reason == "ok", "reason": reason, "jaw_width_m": width,
            "expected_span_m": span, "center": center.tolist(), "closing_axis": axis.tolist()}


def stable_jaw_gap(at_close, now, tolerance):
    before, after = at_close.get("gripper_width"), now.get("gripper_width")
    return (now.get("gripper_holding") and before is not None and after is not None
            and math.isfinite(before) and math.isfinite(after) and abs(after - before) <= tolerance)


def insertion_tip_pose(state, center, feature, span, tolerance):
    if center is None or feature is None:
        return {"tip_status": "need_housing_and_tip"}
    center, feature = _point(center), _point(feature)
    if np.linalg.norm(feature - center) <= 2 * tolerance:
        return {"tip_status": "feature_not_resolved"}
    fingertip = _point(state["eef_pos"])
    if np.linalg.norm(center - fingertip) > max(span, state["gripper_width"]) + tolerance:
        return {"tip_status": "housing_not_near_jaws"}
    yaw = state.get("rotation")
    if yaw is None:
        return {"tip_status": "need_top_down_orientation"}
    direction = _unit(feature - center)
    if abs(direction[2]) > math.sin(MAX_SEATING_TIP_TILT):
        return {"tip_status": "tip_not_horizontal"}
    return {"tip_status": "ready", "housing_center": center.tolist(),
            "feature_direction_hand": _unrotate(direction, yaw),
            "feature_offset_hand": _unrotate(feature - fingertip, yaw)}


def verify_follow(plan, at_close, now, observed_center, observed_feature=None, *,
                  for_insertion=False):
    """Require a measured motion, stable gap, and visual evidence of the part following the hand."""
    if not now.get("gripper_holding") or any(now.get(k) is None for k in ("eef_pos", "gripper_width")):
        return {"ok": False, "reason": "hold_lost"}
    tol = plan["uncertainty_m"]
    if not stable_jaw_gap(at_close, now, GRASP_JAW_DRIFT_M if for_insertion else tol):
        return {"ok": False, "reason": "jaw_gap_changed"}
    travel = _point(now["eef_pos"]) - _point(at_close["eef_pos"])
    if np.linalg.norm(travel) < (.009 if for_insertion else 3 * tol):
        return {"ok": False, "reason": "test_motion_too_small"}
    oversized = np.linalg.norm(travel) > max(.06, 2 * plan["span_m"])
    if oversized and not for_insertion:
        return {"ok": False, "reason": "test_motion_too_large"}
    close_yaw, carry_yaw = at_close.get("rotation"), now.get("rotation")
    if (close_yaw is None) != (carry_yaw is None) or (
        close_yaw is not None and abs(math.remainder(carry_yaw - close_yaw, math.tau)) > math.radians(10)
    ):
        return {"ok": False, "reason": "test_motion_rotated"}
    if at_close.get("eef_euler") is not None and now.get("eef_euler") is not None:
        from sim_adapter.transforms import quat_from_euler
        q0, q1 = (quat_from_euler(state["eef_euler"]) for state in (at_close, now))
        if abs(np.dot(q0, q1)) < math.cos(math.radians(5)):
            return {"ok": False, "reason": "test_motion_rotated"}
    if for_insertion:
        result = {"ok": True, "reason": "measured_test_motion", "jaw_width_m": float(now["gripper_width"]),
                  "carry_rotation": carry_yaw,
                  **insertion_tip_pose(now, observed_center, observed_feature, plan["span_m"], tol)}
        if oversized:
            result["warning"] = "test_motion_too_large"
        return result
    if observed_center is None:
        return {"ok": False, "reason": "need_visual_confirmation"}
    center = _point(observed_center)
    if np.linalg.norm(center - _point(plan["center"]) - travel) > 2 * tol:
        return {"ok": False, "reason": "object_did_not_follow"}
    info = {"ok": True, "reason": "ok", "housing_center": center.tolist(),
            "jaw_width_m": float(now["gripper_width"]), "carry_rotation": carry_yaw}
    if plan["feature"] is not None:
        if observed_feature is None:
            return {"ok": False, "reason": "need_feature_confirmation"}
        feature = _point(observed_feature)
        if np.linalg.norm(feature - center) <= tol:
            return {"ok": False, "reason": "feature_not_resolved"}
        if np.linalg.norm(feature - _point(plan["feature"]) - travel) > 2 * tol:
            return {"ok": False, "reason": "feature_did_not_follow"}
        if carry_yaw is not None:
            info["feature_direction_hand"] = _unrotate(_unit(feature - center), carry_yaw)
            info["feature_offset_hand"] = _unrotate(feature - _point(now["eef_pos"]), carry_yaw)
    return info
