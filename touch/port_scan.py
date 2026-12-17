"""Bounded wrist scan orchestration, independent of the simulator transport."""

import time
from dataclasses import dataclass, field

import numpy as np

from touch.device_scan import plan_side_views, refine_footprint, transit_waypoints
from touch.scan_opening import FACE_DEPTH_TOLERANCE_M, select_local_opening, select_opening


@dataclass
class CloseProgress:
    eyes: list = field(default_factory=list)
    misses: int = 0


@dataclass
class ScanProgress:
    observations: dict = field(default_factory=dict)
    inspected: dict = field(default_factory=dict)
    blocked: dict = field(default_factory=dict)
    close_candidates: dict = field(default_factory=dict)
    face_corrections: dict = field(default_factory=dict)
    off_face_hits: int = 0


def scan_port(footprint, obstacles, arm_base, read_pose, move, observe, width, deadline, *,
              progress=None, transit=None, preferred_sides=(), optics=None, hand_radius=.05,
              max_close_per_candidate=4):
    """Keep distinct wrist views across calls for one fixed device and port description."""
    progress = progress if progress is not None else ScanProgress()
    initial = read_pose()
    if initial is None:
        return {"outcome": "grasp_unavailable"}
    priority = {side: i for i, side in enumerate(preferred_sides)}

    def plan_overview(start):
        overview = plan_side_views(footprint, arm_base, start, obstacle_points=obstacles,
                                   optics=optics, opening_width=width, hand_radius_m=hand_radius,
                                   min_face_clear_m=hand_radius)
        return (overview["safe_z"], {s["id"]: s for s in overview["sides"]},
                sorted(overview["views"], key=lambda view: priority.get(view["side"], len(priority))))

    safe_z, sides, ordered = plan_overview(initial)
    observations = progress.observations
    coverage = {}
    visited_now = set()

    def available(view, phase, candidate_key=None):
        key = (phase, view["id"], candidate_key)
        if not view["feasible"] or key in visited_now or key in progress.inspected:
            return False
        previous = progress.blocked.get(key)
        if previous is None:
            return True
        pose = read_pose()
        return pose is not None and np.linalg.norm(np.subtract(pose[:3], previous[0])) >= .015

    def visit(view, phase, candidate_key=None):
        if time.monotonic() >= deadline:
            return "timeout"
        start = read_pose()
        if start is None:
            return "grasp_unavailable"
        key = (phase, view["id"], candidate_key)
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
        if side["id"] in progress.face_corrections:
            view = dict(view, face_corrected=True)
        frame = observe(view, observation_side)
        progress.blocked.pop(key, None)
        if frame is not None and "face_shift" in frame:
            if phase == "overview" and side["id"] not in progress.face_corrections:
                face = frame["face_shift"]
                revised = refine_footprint(footprint, side["axis_id"], face)
                if revised is not None:
                    footprint.update(revised)
                    progress.face_corrections[side["id"]] = round(float(
                        np.dot(np.subtract(face["center"], side["midpoint"]), side["normal"])), 4)
                    observations.pop(side["id"], None)
                    visited_now.discard(key)
                    return "face_corrected"
            frame = None
        refinement = None
        if phase == "close":
            refinement = progress.close_candidates[candidate_key]
            refinement.eyes.append((frame or {}).get("camera_pos", eye(view)))
        if frame is None:
            if refinement is not None:
                refinement.misses += 1
            progress.inspected[key] = "not_visible"
            return "not_visible"
        center = np.asarray(side["midpoint"])
        along = np.asarray(side["tangent"])
        normal = np.asarray(side["normal"])
        plausible = [
            hit for hit in frame["hits"]
            if abs((np.asarray(hit["position"]) - center) @ along) <= side["length"] / 2 + width
            and footprint["z_bottom"] - width <= hit["position"][2] <= footprint["z_top"] + width
        ]
        hits = [hit for hit in plausible
                if abs((np.asarray(hit["position"]) - center) @ normal) <= FACE_DEPTH_TOLERANCE_M]
        progress.off_face_hits += len(plausible) - len(hits)
        for hit in hits:
            if "face" in hit and np.dot(hit["face"]["normal"], side["normal"]) <= .4:
                hit.pop("face")
        if refinement is not None:
            found = any("face" in hit and
                        np.linalg.norm(np.subtract(hit["position"], candidate_key[1])) <= 1.25 * width
                        for hit in hits)
            refinement.misses = 0 if found else refinement.misses + 1
        observations.setdefault(side["id"], []).append(
            {**frame, "hits": hits, "center": center, "normal": side["normal"], "mode": phase})
        progress.inspected[key] = "observed"
        return "observed"

    def result(outcome, **extra):
        if progress.face_corrections:
            extra["face_corrections_m"] = dict(progress.face_corrections)
        if progress.off_face_hits:
            extra["off_face_hits"] = progress.off_face_hits
        return dict(outcome=outcome, coverage=coverage, safe_z=safe_z, **extra)

    def eye(view):
        return view.get("camera_position", view["pose"][:3])

    def close_view(key, face, refinement, start):
        side, position = key
        plan = plan_side_views(footprint, arm_base, start, mode="close", sides=[side],
                               obstacle_points=obstacles, optics=optics, opening_width=width,
                               focus=position, focus_face=face, n_per_side=max_close_per_candidate,
                               hand_radius_m=hand_radius, min_face_clear_m=hand_radius)
        views = []
        observed_eyes = [v["camera_pos"] for v in observations[side]
                         if any(np.linalg.norm(np.subtract(hit["position"], position)) <= 1.25 * width
                                for hit in v["hits"])] + refinement.eyes
        for view in plan["views"]:
            if not available(view, "close", key):
                continue
            distinct = []
            for option in (view, *view.get("alternatives", ())):
                distance = min((np.linalg.norm(np.subtract(eye(option), p)) for p in observed_eyes),
                               default=float("inf"))
                if distance >= max(.01, width):
                    distinct.append((distance, option))
            if distinct:
                distinct.sort(key=lambda pair: -pair[0])
                zoom = min(4, 2 + len(refinement.eyes))
                views.append((distinct[0][0], dict(distinct[0][1], zoom=zoom, alternatives=[
                    dict(option, zoom=zoom) for _, option in distinct[1:]])))
        return max(views, key=lambda pair: pair[0])[1] if views else None

    while True:
        for view in ordered:
            key, side = ("overview", view["id"], None), view["side"]
            if key in progress.inspected:
                coverage[side] = progress.inspected[key]
            elif key in progress.blocked:
                coverage[side] = progress.blocked[key][1]
            else:
                coverage[side] = (("face_corrected" if side in progress.face_corrections else "not_visited")
                                  if view["feasible"] else "/".join(view["reasons"]))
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
        if not confirmed and max_close_per_candidate:
            ranked = sorted(((s, e) for s, e in local.items() if "position" in e),
                            key=lambda item: (-item[1]["votes"], item[1]["ambiguous"]))
            ranked.extend((side, hit) for side, frames in observations.items() for frame in frames
                          if frame["mode"] == "overview" for hit in frame["hits"] if "face" in hit)
            considered = set()
            for side, estimate in ranked:
                if time.monotonic() >= deadline:
                    return result("timeout")
                position = tuple(estimate["position"])
                nearby = [(np.linalg.norm(np.subtract(position, p)), p)
                          for s, p in progress.close_candidates if s == side]
                if nearby:
                    distance, anchor = min(nearby)
                    if distance <= width:
                        position = anchor
                candidate_key = (side, position)
                if candidate_key in considered:
                    continue
                considered.add(candidate_key)
                refinement = progress.close_candidates.setdefault(candidate_key, CloseProgress())
                if len(refinement.eyes) >= max_close_per_candidate or refinement.misses >= 2:
                    continue
                start = read_pose()
                if start is None:
                    return result("grasp_unavailable")
                close = close_view(candidate_key, estimate["face"], refinement, start)
                if close is not None:
                    break
        if close is not None:
            status = visit(close, "close", candidate_key)
        else:
            view = next((v for v in ordered if available(v, "overview")), None)
            if view is None:
                if any("position" in e for e in estimates.values()):
                    return result("unconfirmed")
                return result("no_opening" if all(c == "observed" for c in coverage.values())
                              else "scan_incomplete")
            status = visit(view, "overview")
            coverage[view["side"]] = status
            if status == "face_corrected":
                if time.monotonic() >= deadline:
                    return result("timeout")
                start = read_pose()
                if start is None:
                    return result("grasp_unavailable")
                safe_z, sides, ordered = plan_overview(start)
                ordered.sort(key=lambda v: v["side"] != view["side"])
        if status in ("timeout", "grasp_unavailable"):
            return result(status)
