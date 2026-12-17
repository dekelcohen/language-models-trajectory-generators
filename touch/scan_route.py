"""Fit a low horizontal device deck, and route the wrist through measured free space."""

import math

import numpy as np

from sim_adapter.transforms import approach_axis_from_euler, euler_from_quat, quat_from_euler, slerp
from touch.device_scan import FRANKA_REACH, _dist_to_rect, _hull, _seg_dist, estimate_footprint


def estimate_low_deck(points, *, depth_tolerance=.004, raw=None):
    """A low-deck prior, requested only for a horizontal base such as a laptop chassis."""
    raw = estimate_footprint(points) if raw is None else raw
    if not raw["ok"]:
        return raw
    points = np.asarray(points, float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    z = points[:, 2]
    low, high = raw["z_bottom"], raw["z_top"]
    plausible_raw = raw["height"] <= .3 * raw["width"]
    fallback = raw if plausible_raw else {"ok": False, "reason": "low_deck_unresolved"}
    if high - low <= 4 * depth_tolerance:
        return fallback
    levels = np.sort(z[(low - depth_tolerance <= z) & (z <= low + .6 * (high - low))])
    right = np.searchsorted(levels, levels + 2 * depth_tolerance, side="right")
    counts = right - np.arange(len(levels))
    if not len(counts):
        return fallback
    peak = int(counts.argmax())
    if counts[peak] < max(60, .12 * len(z)):
        return fallback
    band = levels[peak:right[peak]]
    if high - np.median(band) <= 2 * depth_tolerance:
        return fallback
    deck = estimate_footprint(points[(z >= low - depth_tolerance) &
                                     (z <= np.median(band) + depth_tolerance)])
    if (not deck["ok"] or deck["height"] > .3 * deck["width"]
            or deck["length"] * deck["width"] < .4 * raw["length"] * raw["width"]):
        return fallback
    return deck


def scan_transit_route(start, goal, footprint, obstacles, arm_base, command_offset, *,
                       hand_radius=.05, hand_length=.12, diagnostics=None):
    """Check direct, perimeter and overhead routes without using a scene-wide lift height.

    Start and goal are calibrated fingertip xyz + Euler. An existing clearance overlap
    at the measured start (e.g. depth returns from the wrist) may only be escaped;
    those points still constrain the rest of the route.
    """
    a, b = np.asarray(start, float), np.asarray(goal, float)
    if a.shape != (6,) or b.shape != (6,):
        return None
    base = np.asarray(arm_base, float)
    shoulder = base + [0., 0., FRANKA_REACH["shoulder_height_m"]]
    cloud = np.asarray(obstacles if obstacles is not None else [], float).reshape(-1, 3)
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    start_axis = np.asarray(approach_axis_from_euler(a[3:]))
    start_clearance = np.minimum(hand_radius, _seg_dist(cloud, a[:3], a[:3] - hand_length * start_axis))

    def valid(route, family):
        def rejected(reason, tip):
            if diagnostics is not None:
                diagnostics.setdefault(family, (reason, np.round(tip, 3).tolist()))
            return False

        floor = start_clearance.copy()
        current = a
        for end in route:
            qa, qb = quat_from_euler(current[3:]), quat_from_euler(end[3:])
            angle = 2 * math.acos(min(1., abs(float(np.dot(qa, qb)))))
            n = max(1, math.ceil((np.linalg.norm(end[:3] - current[:3]) + hand_length * angle) / .012))
            for t in np.linspace(0., 1., n + 1)[1:]:
                tip = (1 - t) * current[:3] + t * end[:3]
                axis = np.asarray(approach_axis_from_euler(euler_from_quat(slerp(qa, qb, t))))
                flange = tip - command_offset * axis
                if (np.linalg.norm(flange - shoulder) > FRANKA_REACH["max_3d_m"]
                        or np.linalg.norm(flange[:2] - base[:2]) > FRANKA_REACH["max_xy_m"]):
                    return rejected("flange_reach", tip)
                for p in (tip, tip - .5 * hand_length * axis, tip - hand_length * axis):
                    if (p[2] < footprint["z_top"] + hand_radius
                            and _dist_to_rect(p[:2], footprint) < hand_radius):
                        return rejected("chassis_clearance", tip)
                clearance = _seg_dist(cloud, tip, tip - hand_length * axis)
                if np.any(clearance < floor - .003):
                    return rejected("observed_obstacle_clearance", tip)
                floor = np.maximum(floor, np.minimum(hand_radius, clearance))
            current = end
        if diagnostics is not None:
            diagnostics["selected"] = family
        return True

    if valid([b], "direct"):
        return [b.tolist()]
    for route in _ring_routes(a, b, footprint, cloud, hand_radius, hand_length):
        if valid(route, "ring"):
            return [p.tolist() for p in route]
    # Drop out of the occupied start column before translating, then turn at the destination.
    # No lower route crosses the deck or an observed obstacle unless the sweep clears it.
    low = footprint["z_bottom"] + hand_radius
    drops = {max(low, min(a[2] - ratio * hand_length, b[2])) for ratio in (.5, 1., 1.5, 2.)}
    for h in sorted(drops, reverse=True):
        if h >= min(a[2], b[2]):
            continue
        route = [np.r_[a[:2], h, a[3:]], np.r_[b[:2], h, a[3:]], b]
        if valid(route, "drop"):
            return [p.tolist() for p in route]
    # Keep the initial orientation until outside the base; then turn near the viewing pose.
    h = max(a[2], b[2], footprint["z_top"] + 2 * hand_radius)
    if h <= max(a[2], b[2]) + .12:
        corners = np.array(footprint.get("corners", []), dtype=float, copy=True).reshape(-1, 2)
        if len(corners) == 4:
            center = np.asarray(footprint["center"])
            corners += 2 * hand_radius * np.sign((corners - center) @ footprint["u"])[:, None] * np.asarray(footprint["u"])
            corners += 2 * hand_radius * np.sign((corners - center) @ footprint["v"])[:, None] * np.asarray(footprint["v"])
        around = [[xy] for xy in corners]
        around += [[corners[i], corners[(i + step) % 4]] for i in range(len(corners)) for step in (1, -1)]
        for path in sorted(around, key=lambda route: sum(np.linalg.norm(y - x) for x, y in
                           zip([a[:2], *route], [*route, b[:2]]))):
            route = [np.r_[xy, h, a[3:]] for xy in path] + [b]
            if valid(route, "perimeter"):
                return [p.tolist() for p in route]
    near = _seg_dist(cloud[:, :2], a[:2], b[:2]) < hand_radius + hand_length
    top = max(footprint["z_top"], float(np.max(cloud[near, 2], initial=-np.inf)))
    h = max(a[2], b[2], top + 2 * hand_radius)
    route = [np.r_[a[:2], h, a[3:]], np.r_[b[:2], h, b[3:]], b]
    if valid(route, "overhead"):
        return [p.tolist() for p in route]
    return None


def _ring_routes(start, goal, footprint, cloud, radius, hand_length):
    """Try both arcs between outward anchors before the final approach."""
    corners = np.asarray(footprint.get("corners", ()), float)
    if corners.shape != (4, 2):
        return
    z = max(footprint["z_top"] + radius, min(start[2], goal[2]))
    u, v = (np.asarray(footprint[key], float) for key in ("u", "v"))
    rel = cloud[:, :2] - footprint["center"]
    nearby = ((abs(rel @ u) <= footprint["length"] / 2 + 2 * radius) &
              (abs(rel @ v) <= footprint["width"] / 2 + 2 * radius) &
              (cloud[:, 2] >= z - radius) & (cloud[:, 2] <= z + hand_length + radius))
    hull = _hull(np.vstack((corners, cloud[nearby, :2])))
    angles = np.arange(8) * (math.pi / 4)
    normals = np.column_stack((np.cos(angles), np.sin(angles))) @ np.stack((u, v))
    offsets = normals * (1.4 * radius / math.cos(math.pi / 8))
    ring = _hull((hull[:, None, :] + offsets).reshape(-1, 2))
    center = np.asarray(footprint["center"])
    anchors = []
    for pose in (start, goal):
        outward = pose[:2] - center
        if np.linalg.norm(outward) < 1e-6:
            return
        edges = np.roll(ring, -1, axis=0) - ring
        mats = np.stack((np.broadcast_to(outward, edges.shape), -edges), axis=2)
        nonparallel = np.abs(np.linalg.det(mats)) > 1e-9
        valid_edges = np.flatnonzero(nonparallel)
        rhs = ring[valid_edges] - center
        params = np.linalg.solve(mats[valid_edges], rhs[..., None])[..., 0]
        intersections = [(float(t), int(i)) for (t, fraction), i in zip(params, valid_edges)
                         if t > 0 and -.00001 <= fraction <= 1.00001]
        if not intersections:
            return
        t, i = max(intersections)
        anchors.append((center + t * outward, i))
    (a, i), (b, j) = anchors
    paths = []
    for direction in ((1,) if i == j else (1, -1)):
        path = [a]
        edge = i
        while edge != j:
            path.append(ring[(edge + (direction == 1)) % len(ring)])
            edge = (edge + direction) % len(ring)
        path.append(b)
        paths.append(path)
    for path in sorted(paths, key=lambda p: sum(np.linalg.norm(y - x) for x, y in zip(p, p[1:]))):
        yield [np.r_[xy, z, start[3:]] for xy in path] + [np.r_[b, z, goal[3:]], goal]
