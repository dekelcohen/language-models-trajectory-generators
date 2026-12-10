"""Bounded wrist scan orchestration, independent of the simulator transport."""

import time

import numpy as np

from touch.device_scan import plan_side_views, transit_waypoints
from touch.scan_opening import select_opening


def scan_port(footprint, obstacles, arm_base, read_pose, move, observe, width, deadline):
    """Scan once per side, then spend at most two views resolving candidate openings."""
    overview = plan_side_views(footprint, arm_base, read_pose(), obstacle_points=obstacles)
    safe_z = overview["safe_z"]
    sides = {s["id"]: s for s in overview["sides"]}
    observations = {side: [] for side in sides}
    coverage = dict.fromkeys(sides, "not_visited")
    finished = set()

    def visit(view):
        if time.monotonic() >= deadline:
            return "timeout"
        start = read_pose()
        if start is None:
            return "grasp_unavailable"
        route = transit_waypoints(start, view["pose"], safe_z, footprint=footprint,
                                  obstacle_points=obstacles)
        for waypoint in route:
            if time.monotonic() >= deadline:
                return "timeout"
            if not move(waypoint):
                return "motion_stalled" if read_pose() is not None else "grasp_unavailable"
        if time.monotonic() >= deadline:
            return "timeout"
        side = sides[view["side"]]
        frame = observe(view, side)
        if time.monotonic() >= deadline:
            return "timeout"
        if frame is None:
            return "not_visible"
        center = np.asarray(side["midpoint"])
        along = np.asarray(side["tangent"])
        frame["hits"] = [
            hit for hit in frame["hits"]
            if abs((np.asarray(hit["position"]) - center) @ along) <= side["length"] / 2 + width
            and footprint["z_bottom"] - width <= hit["position"][2] <= footprint["z_top"] + width
        ]
        observations[side["id"]].append({**frame, "center": center, "normal": side["normal"]})
        return "observed"

    def result(outcome, **extra):
        return dict(outcome=outcome, coverage=coverage, safe_z=safe_z, **extra)

    for view in overview["views"]:
        side = view["side"]
        coverage[side] = visit(view) if view["feasible"] else "/".join(view["reasons"])
        if coverage[side] in ("timeout", "grasp_unavailable"):
            return result(coverage[side])

    for _ in range(2):
        estimates = {side: select_opening(views, width) for side, views in observations.items()}
        confirmed = [(side, e) for side, e in estimates.items() if e["outcome"] == "confirmed"]
        if len(confirmed) == 1:
            break
        eligible = [(side, e) for side, e in estimates.items()
                    if "position" in e and side not in finished]
        if not eligible or len(confirmed) > 1:
            break
        side, estimate = max(eligible, key=lambda item: (item[1]["votes"], not item[1]["ambiguous"]))
        start = read_pose()
        if start is None:
            return result("grasp_unavailable")
        route = plan_side_views(footprint, arm_base, start, mode="close", sides=[side],
                                obstacle_points=obstacles)
        close = [v for v in route["views"] if v["feasible"] and
                 not any(f.get("view_id") == v["id"] for f in observations[side])]
        if not close:
            finished.add(side)
            continue
        view = min(close, key=lambda v: np.linalg.norm(np.subtract(v["target"], estimate["position"])))
        status = visit(view)
        if status in ("timeout", "grasp_unavailable"):
            return result(status)
        if status == "observed":
            observations[side][-1]["view_id"] = view["id"]
        else:
            finished.add(side)

    estimates = {side: select_opening(views, width) for side, views in observations.items()}
    confirmed = [(side, e) for side, e in estimates.items() if e["outcome"] == "confirmed"]
    if len(confirmed) == 1:
        side, estimate = confirmed[0]
        return result("confirmed", opening=estimate, side=sides[side],
                      z_bottom=footprint["z_bottom"], z_top=footprint["z_top"])
    return result("unconfirmed" if any("position" in e for e in estimates.values()) else "no_opening")
