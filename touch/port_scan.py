"""Bounded wrist scan orchestration, independent of the simulator transport."""

import time
from dataclasses import dataclass, field

import numpy as np

from touch.device_scan import plan_side_views, transit_waypoints
from touch.scan_opening import select_local_opening, select_opening


@dataclass
class ScanProgress:
    observations: dict = field(default_factory=dict)
    inspected: dict = field(default_factory=dict)
    blocked: dict = field(default_factory=dict)
    refinements: int = 0


def scan_port(footprint, obstacles, arm_base, read_pose, move, observe, width, deadline, *,
              progress=None, transit=None, preferred_sides=(), optics=None, hand_radius=.05):
    """Keep distinct wrist views across calls for one fixed device and port description."""
    progress = progress if progress is not None else ScanProgress()
    initial = read_pose()
    if initial is None:
        return {"outcome": "grasp_unavailable"}
    overview = plan_side_views(footprint, arm_base, initial, obstacle_points=obstacles,
                               optics=optics, opening_width=width, hand_radius_m=hand_radius,
                               min_face_clear_m=hand_radius)
    safe_z = overview["safe_z"]
    sides = {s["id"]: s for s in overview["sides"]}
    priority = {side: i for i, side in enumerate(preferred_sides)}
    ordered = sorted(overview["views"], key=lambda view: priority.get(view["side"], len(priority)))
    observations = progress.observations
    coverage = {}
    visited_now = set()

    def available(view, phase):
        key = (phase, view["id"])
        if not view["feasible"] or key in visited_now or key in progress.inspected:
            return False
        previous = progress.blocked.get(key)
        if previous is None:
            return True
        pose = read_pose()
        return pose is not None and np.linalg.norm(np.subtract(pose[:3], previous[0])) >= .015

    def visit(view, phase):
        if time.monotonic() >= deadline:
            return "timeout"
        start = read_pose()
        if start is None:
            return "grasp_unavailable"
        key = (phase, view["id"])
        visited_now.add(key)
        route = None
        for candidate in (view, *view.get("alternatives", ())):
            if time.monotonic() >= deadline:
                return "timeout"
            goal = candidate["pose"]
            if optics is not None:
                goal = optics.nearest_equivalent_pose(start, goal)
            route = (transit(start, goal) if transit is not None else
                     transit_waypoints(start, goal, safe_z, footprint=footprint,
                                       obstacle_points=obstacles, clear_m=hand_radius,
                                       hand_radius_m=hand_radius))
            if route is not None:
                view = candidate
                break
        if route is None:
            progress.blocked[key] = (start[:3], "route_unavailable")
            return "route_unavailable"
        for waypoint in route:
            if time.monotonic() >= deadline:
                return "timeout"
            if not move(waypoint):
                end = read_pose()
                progress.blocked[key] = ((end if end is not None else start)[:3], "motion_stalled")
                return "motion_stalled" if end is not None else "grasp_unavailable"
        if time.monotonic() >= deadline:
            return "timeout"
        side = sides[view["side"]]
        observation_side = (dict(side, normal=view["normal"], tangent=view["tangent"])
                            if "tangent" in view else side)
        frame = observe(view, observation_side)
        if phase == "close":
            progress.refinements += 1
        progress.blocked.pop(key, None)
        if frame is None:
            progress.inspected[key] = "not_visible"
            return "not_visible"
        center = np.asarray(side["midpoint"])
        along = np.asarray(side["tangent"])
        hits = [
            hit for hit in frame["hits"]
            if abs((np.asarray(hit["position"]) - center) @ along) <= side["length"] / 2 + width
            and footprint["z_bottom"] - width <= hit["position"][2] <= footprint["z_top"] + width
        ]
        for hit in hits:
            if "face" in hit and np.dot(hit["face"]["normal"], side["normal"]) <= .4:
                hit.pop("face")
        observations.setdefault(side["id"], []).append(
            {**frame, "hits": hits, "center": center, "normal": side["normal"], "mode": phase})
        progress.inspected[key] = "observed"
        return "observed"

    def result(outcome, **extra):
        return dict(outcome=outcome, coverage=coverage, safe_z=safe_z, **extra)

    while True:
        for view in ordered:
            key, side = ("overview", view["id"]), view["side"]
            if key in progress.inspected:
                coverage[side] = progress.inspected[key]
            elif key in progress.blocked:
                coverage[side] = progress.blocked[key][1]
            else:
                coverage[side] = "not_visited" if view["feasible"] else "/".join(view["reasons"])
        local = {side: select_local_opening(observations.get(side, []), width) for side in sides}
        estimates = {side: (local[side] if "position" in local[side] else
                            select_opening(observations.get(side, []), width)) for side in sides}
        confirmed = [(side, e) for side, e in estimates.items() if e["outcome"] == "confirmed"]
        if len(confirmed) == 1:
            side, estimate = confirmed[0]
            return result("confirmed", opening=estimate, side=sides[side],
                          z_bottom=footprint["z_bottom"], z_top=footprint["z_top"])
        if time.monotonic() >= deadline:
            return result("timeout")
        # Confirm a plausible hit locally before spending transit and perception on another face.
        close = None
        if not confirmed and progress.refinements < 2:
            hints = {side: estimate if "position" in estimate else
                     select_opening(observations.get(side, []), width, face_tolerance=.03)
                     for side, estimate in estimates.items()}
            # A depth-verified face may be slightly offset from the head-camera rectangle.
            # Use these hits to aim a closer view, never to confirm or seat.
            candidates = sorted(((s, e) for s, e in hints.items() if "position" in e),
                                key=lambda item: ("position" not in estimates[item[0]],
                                                  -item[1]["votes"], item[1]["ambiguous"]))
            for side, estimate in candidates:
                start = read_pose()
                if start is None:
                    return result("grasp_unavailable")
                route = plan_side_views(footprint, arm_base, start, mode="close", sides=[side],
                                        obstacle_points=obstacles, optics=optics, opening_width=width,
                                        focus=estimate["position"], focus_face=estimate.get("face"),
                                        hand_radius_m=hand_radius, min_face_clear_m=hand_radius)
                close = min((v for v in route["views"] if available(v, "close")), default=None,
                            key=lambda v: np.linalg.norm(np.subtract(v["target"], estimate["position"])))
                if close is not None:
                    break
        if close is not None:
            status = visit(close, "close")
        else:
            view = next((v for v in ordered if available(v, "overview")), None)
            if view is None:
                if any("position" in e for e in estimates.values()):
                    return result("unconfirmed")
                return result("no_opening" if all(c == "observed" for c in coverage.values())
                              else "scan_incomplete")
            status = visit(view, "overview")
            coverage[view["side"]] = status
        if status in ("timeout", "grasp_unavailable"):
            return result(status)
