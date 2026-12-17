"""Side-scan view planning around a device base (laptop, router, box) from a measured point cloud.

Use case: look at every reachable side of a device once (e.g. to find a USB port) before choosing
where to insert. The geometry comes only from what the robot measures:

* ``points``: world-frame (N x 3, metres) RGB-D points of the device **base**, back-projected from a
  head / wrist depth image (e.g. ``detect_object`` points), with the table already removed by the
  caller. Never simulator truth, object poses or URDF geometry.
* ``arm_base``: the arm base mount position (known on the real robot).
* ``ee_pose``: the measured end-effector (fingertip centre) pose from forward kinematics, as an API
  pose: len-4 ``[x, y, z, rotation]`` (top-down) or len-6 ``[x, y, z, roll, pitch, yaw]``.

Pipeline: :func:`estimate_footprint` (oriented horizontal rectangle + per-side evidence) ->
:func:`label_sides` (robot-relative side ids ``near`` / ``right`` / ``far`` / ``left``) ->
:func:`plan_side_views` (ordered, reachability-checked view poses with transit waypoints).

Conventions
-----------
* Angles in radians; azimuths are ``atan2(dy, dx)`` in the world XY plane, wrapped to ``(-pi, pi]``.
* Footprint ``yaw`` is the azimuth of the long axis, wrapped to ``(-pi/2, pi/2]`` (a rectangle is
  symmetric under a half turn).
* A view ``pose`` is a len-6 API pose ``[x, y, z, roll, pitch, yaw]`` of the fingertip centre, built
  exactly like ``common_utils.side_grasp_pose`` but with a downward tilt: the hand's approach axis
  (EE +Z, the wrist camera's line of sight) points from ``pose[:3]`` at ``target``, from outside the
  side, ``elevation`` below horizontal. ``standoff_m`` is the fingertip-to-target distance.
* ``hand_yaw`` is the azimuth of the fingers' closing direction (EE +Y), which equals the len-4
  ``rotation`` for top-down poses. Each view picks the roll (``0`` or ``pi`` about the approach axis
  by default) whose hand yaw is the shortest wrapped turn from the previous one; ``image_flipped``
  tells the caller the wrist image is upside down.

Every metric default (stand-offs, clearances, reach) is a robot / safety parameter, not a scene
value. Reach limits are conservative Franka Panda / FR3 priors; override them for another arm.
"""
import math

import numpy as np

from sim_adapter.transforms import (
    approach_axis_from_euler,
    ee_euler_from_approach,
    matrix_from_approach,
    matrix_from_euler,
)

SIDE_IDS = ("near", "right", "far", "left")

# Franka Panda / FR3 priors (m): the shoulder (joint 2) sits 0.333 m above the base; the arm reaches
# 0.855 m from it to the flange. The fingertip limits below keep margin for a tilted hand.
FRANKA_REACH = {
    "shoulder_height_m": 0.333,
    "min_xy_m": 0.25,        # closer than this the hand folds into the arm's own links
    "max_xy_m": 0.78,
    "max_3d_m": 0.80,        # fingertip distance from the shoulder
    "max_xy_back_m": 0.68,   # reaching far while the hand looks back toward the base is awkward
    "back_cos": -0.5,        # "looks back": cos(approach_xy, base->view) below this
}

#: First pass: one view per side from far enough to see the whole side.
OVERVIEW = {"standoff_m": 0.30, "elevation_deg": 35.0, "n_per_side": 1}
#: Second pass: closer views spread along a side (e.g. to resolve a port seen in the overview).
CLOSE = {"standoff_m": 0.15, "elevation_deg": 20.0, "n_per_side": 3}
MODES = {"overview": OVERVIEW, "close": CLOSE}


def wrap_angle(a):
    """Wrap to ``(-pi, pi]``."""
    w = math.remainder(float(a), 2.0 * math.pi)
    return math.pi if w <= -math.pi + 1e-12 else w


def wrap_half_turn(a):
    """Wrap an axis direction (symmetric under a half turn) to ``(-pi/2, pi/2]``."""
    w = math.remainder(float(a), math.pi)
    return math.pi / 2 if w <= -math.pi / 2 + 1e-12 else w


def shortest_yaw_delta(from_yaw, to_yaw):
    """Signed shortest turn from ``from_yaw`` to ``to_yaw``, in ``(-pi, pi]``."""
    return wrap_angle(float(to_yaw) - float(from_yaw))


def hand_yaw(pose):
    """Azimuth of the fingers' closing direction (EE +Y) of a len-4 or len-6 API pose.

    For a len-4 pose this is its ``rotation``. None when the closing direction is vertical."""
    pose = [float(v) for v in pose]
    if len(pose) == 4:
        return wrap_angle(pose[3])
    if len(pose) != 6:
        raise ValueError("pose must be [x,y,z,rotation] or [x,y,z,roll,pitch,yaw]; got len %d" % len(pose))
    m = matrix_from_euler(pose[3:6])
    yx, yy = m[1], m[4]
    if math.hypot(yx, yy) < 1e-6:
        return None
    return wrap_angle(math.atan2(yy, yx))


def _r(v, nd=4):
    if np.ndim(v) == 0:
        return round(float(v), nd)
    return [_r(x, nd) for x in v]


def _hull(xy):
    """Convex hull (Andrew's monotone chain), CCW, no repeated end point."""
    pts = sorted(set(map(tuple, np.round(xy, 6))))
    if len(pts) < 3:
        return np.array(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], float)


def _min_area_angle(xy):
    """Azimuth of one axis of the minimum-area bounding rectangle of ``xy`` (rotating calipers)."""
    h = _hull(xy)
    if len(h) < 3:
        return None
    best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        if np.hypot(*e) < 1e-9:
            continue
        th = math.atan2(e[1], e[0]) % (math.pi / 2)
        c, s = math.cos(th), math.sin(th)
        q = h @ np.array([[c, -s], [s, c]])
        area = float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
        if best is None or area < best[0] - 1e-12:
            best = (area, th)
    return None if best is None else best[1]


def estimate_footprint(points, table_z=None, *, min_points=60, cell_m=0.01, min_cell_points=2,
                       trim_pct=1.0, height_pct=98.0, edge_band_m=0.015, edge_bin_m=0.01,
                       min_edge_coverage=0.6, min_side_m=0.02, square_tol=0.1):
    """Oriented horizontal rectangle of a device base from its measured world points.

    The orientation is the minimum-area rectangle of the points that share an XY ``cell_m`` cell
    with at least ``min_cell_points - 1`` others (drops isolated depth speckle); extents are the
    ``trim_pct`` / ``100 - trim_pct`` percentiles of all points along those axes (so the rectangle is
    slightly inside the true edges, about ``trim_pct``% of the extent per side). ``table_z`` (the measured support
    height) sets ``z_bottom``; otherwise the low height percentile does.

    Each side gets ``coverage``: the fraction of ``edge_bin_m`` bins along it holding a point within
    ``edge_band_m`` of the edge. Below ``min_edge_coverage`` the side is ``confirmed=False``: it may be
    occluded or cut off, so the real face can lie further out than the rectangle says.

    Returns a dict with ``ok`` (False + ``reason`` for too few / degenerate points), ``center``
    ``[x, y]``, ``yaw`` (long axis, ``(-pi/2, pi/2]``), ``length`` >= ``width``, ``z_bottom``, ``z_top``,
    ``height``, ``corners`` (CCW), ``sides`` (keyed ``+u``/``-u``/``+v``/``-v``, u = long axis),
    ``complete`` (all sides confirmed), ``yaw_ambiguous`` (near-square: long/short labels unreliable)
    and ``warnings``."""
    P = np.asarray(points, float).reshape(-1, 3)
    P = P[np.all(np.isfinite(P), axis=1)]
    n = len(P)
    if n < min_points:
        return {"ok": False, "reason": "too_few_points", "n_points": n}

    xy = P[:, :2]
    keys = np.floor(xy / cell_m).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    dense = counts[inv.ravel()] >= min_cell_points
    if dense.sum() < max(3, min_points // 2):
        dense = np.ones(n, bool)
    Q = P[dense]
    th = _min_area_angle(Q[:, :2])
    if th is None:
        return {"ok": False, "reason": "degenerate_footprint", "n_points": n}

    a1 = np.array([math.cos(th), math.sin(th)])
    a2 = np.array([-a1[1], a1[0]])
    lo1, hi1 = np.percentile(P[:, :2] @ a1, [trim_pct, 100 - trim_pct])
    lo2, hi2 = np.percentile(P[:, :2] @ a2, [trim_pct, 100 - trim_pct])
    if hi1 - lo1 < hi2 - lo2:
        a1, a2 = a2, -a1
        lo1, hi1, lo2, hi2 = lo2, hi2, -hi1, -lo1
    yaw = wrap_half_turn(math.atan2(a1[1], a1[0]))
    if abs(wrap_angle(yaw - math.atan2(a1[1], a1[0]))) > 1.0:
        a1, a2 = -a1, -a2
        lo1, hi1, lo2, hi2 = -hi1, -lo1, -hi2, -lo2
    u, v = a1, a2
    length, width = float(hi1 - lo1), float(hi2 - lo2)
    if width < min_side_m:
        return {"ok": False, "reason": "degenerate_footprint", "n_points": n,
                "length": _r(length), "width": _r(width)}
    center = u * (lo1 + hi1) / 2 + v * (lo2 + hi2) / 2

    z_top = float(np.percentile(P[:, 2], height_pct))
    z_bottom = float(table_z) if table_z is not None else float(np.percentile(P[:, 2], 100 - height_pct))
    warnings = []
    if table_z is None:
        warnings.append("z_bottom from the lowest points (no table_z): the base of the sides may be unseen")
    height = max(0.0, z_top - z_bottom)

    hl, hw = length / 2, width / 2
    corners = [center + su * hl * u + sv * hw * v for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    rel = P[:, :2] - center
    sides = {}
    for key, nrm, half, along_half in (("+u", u, hl, hw), ("-u", -u, hl, hw),
                                        ("+v", v, hw, hl), ("-v", -v, hw, hl)):
        tan = np.array([-nrm[1], nrm[0]])
        s = rel @ nrm
        t = rel @ tan
        m = (s > half - edge_band_m) & (s < half + edge_band_m) & (np.abs(t) <= along_half)
        nb = max(1, int(math.ceil(2 * along_half / edge_bin_m)))
        bins = np.clip(((t[m] + along_half) / (2 * along_half) * nb).astype(int), 0, nb - 1)
        cov = len(np.unique(bins)) / nb
        mid = center + nrm * half
        sides[key] = {
            "axis_id": key, "kind": "short" if key.endswith("u") else "long",
            "normal": _r([nrm[0], nrm[1], 0.0]), "azimuth": _r(math.atan2(nrm[1], nrm[0])),
            "tangent": _r([tan[0], tan[1], 0.0]), "length": _r(2 * along_half),
            "midpoint": _r([mid[0], mid[1], z_bottom + height / 2]),
            "endpoints": _r([mid - tan * along_half, mid + tan * along_half]),
            "coverage": _r(cov, 3), "confirmed": bool(cov >= min_edge_coverage),
        }
    complete = all(sd["confirmed"] for sd in sides.values())
    if not complete:
        warnings.append("unconfirmed sides %s: occluded or outside the view, extent is a lower bound"
                        % [k for k, sd in sides.items() if not sd["confirmed"]])
    ambiguous = bool(length - width < square_tol * length)
    return {
        "ok": True, "center": _r(center), "yaw": _r(yaw, 5), "u": _r(u, 5), "v": _r(v, 5),
        "length": _r(length), "width": _r(width), "z_bottom": _r(z_bottom), "z_top": _r(z_top),
        "height": _r(height), "corners": _r(corners), "sides": sides, "complete": complete,
        "yaw_ambiguous": ambiguous, "n_points": n, "warnings": warnings,
    }


def refine_footprint(footprint, axis_id, face, *, max_shift_m=.10):
    """Translate one face to an agreeing depth plane without rotating the other faces."""
    side = footprint["sides"][axis_id]
    normal = np.asarray(side["normal"])
    agreement = float(np.dot(normal, face["normal"]))
    shift = float(np.dot(np.subtract(face["center"], side["midpoint"]), normal))
    if not (agreement > .97 and .003 < abs(shift) <= max_shift_m):
        return None

    center, u, v = (np.asarray(footprint[k]) for k in ("center", "u", "v"))
    axis = u if axis_id.endswith("u") else v
    sign = 1 if axis_id.startswith("+") else -1
    length = footprint["length"] + (shift if axis_id.endswith("u") else 0.)
    width = footprint["width"] + (shift if axis_id.endswith("v") else 0.)
    if min(length, width) < .02:
        return None
    center = center + .5 * shift * sign * axis
    corners = [center + su * length / 2 * u + sv * width / 2 * v
               for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    sides = {}
    for key, old in footprint["sides"].items():
        along_u = key.endswith("u")
        half, along_half = (length / 2, width / 2) if along_u else (width / 2, length / 2)
        mid = center + half * np.asarray(old["normal"][:2])
        extent = along_half * np.asarray(old["tangent"][:2])
        sides[key] = dict(old, length=_r(2 * along_half), midpoint=_r([*mid, old["midpoint"][2]]),
                          endpoints=_r([mid - extent, mid + extent]))
    return dict(footprint, center=_r(center), corners=_r(corners), length=_r(length), width=_r(width),
                sides=sides, yaw_ambiguous=abs(length - width) < .1 * max(length, width),
                label_center=footprint.get("label_center", footprint["center"]))


def label_sides(footprint, arm_base):
    """Robot-relative side ids, as seen from the arm base looking at the device.

    ``near`` faces the base; then counter-clockwise from above: ``right``, ``far``, ``left``. A
    side's id is the 90-degree sector (half-open, so ties are deterministic) its outward normal
    falls into, measured from the direction device -> base. Returns the four side dicts (copies, with
    ``id`` and ``facing_base_deg``) in that order."""
    _check(footprint)
    c = np.asarray(footprint.get("label_center", footprint["center"]), float)
    b = np.asarray(arm_base, float).ravel()[:2]
    d = b - c
    ref = math.atan2(d[1], d[0]) if np.hypot(*d) > 1e-6 else math.pi  # base on top: assume base at -x
    u = footprint["u"]
    k0 = int(math.floor((wrap_angle(math.atan2(u[1], u[0]) - ref) + math.pi / 4) / (math.pi / 2))) % 4
    out = {}
    # v = u turned +90 deg, so going CCW the sides are +u, +v, -u, -v: one per sector, no ties
    for j, key in enumerate(("+u", "+v", "-u", "-v")):
        sd = footprint["sides"][key]
        sid = SIDE_IDS[(k0 + j) % 4]
        rel = wrap_angle(sd["azimuth"] - ref)
        out[sid] = dict(sd, id=sid, facing_base_deg=_r(math.degrees(rel), 1))
    return [out[k] for k in SIDE_IDS]


def safe_transit_z(footprint, obstacle_points=None, clearance_m=0.10, corridor_m=0.40):
    """Height above which the hand (fingertips lowest, approach pointing down) clears the device.

    ``obstacle_points``: other measured points that may stand higher than the base (a laptop lid,
    cables); only those within ``corridor_m`` of the footprint centre count."""
    _check(footprint)
    top = float(footprint["z_top"])
    if obstacle_points is not None:
        O = np.asarray(obstacle_points, float).reshape(-1, 3)
        O = O[np.all(np.isfinite(O), axis=1)]
        if len(O):
            near = np.hypot(*(O[:, :2] - np.asarray(footprint["center"], float)).T) < corridor_m
            if near.any():
                top = max(top, float(np.percentile(O[near, 2], 99.5)))
    return round(top + clearance_m, 4)


def transit_waypoints(from_pose, to_pose, safe_z, footprint=None, clear_m=0.05, obstacle_points=None,
                      hand_radius_m=0.05):
    """Waypoints from ``from_pose`` to ``to_pose`` (API poses) that keep the hand off the device.

    Direct (``[to_pose]``) when both ends are at or above ``safe_z``, or when ``footprint`` is given
    and the straight XY path stays ``clear_m`` outside it (and ``hand_radius_m`` from any
    ``obstacle_points``). Otherwise lift -> move over at ``safe_z`` -> descend: the lift keeps
    ``from_pose``'s format and orientation (a len-4 start stays len-4); the hand turns to
    ``to_pose``'s orientation while it travels at ``safe_z``. Consecutive duplicates are dropped."""
    a = [float(x) for x in from_pose]
    b = [float(x) for x in to_pose]
    if min(a[2], b[2]) >= safe_z or (footprint is not None and _path_clear(
            a[:3], b[:3], footprint, clear_m, obstacle_points, hand_radius_m)):
        return [_r(b, 5)]
    lift = [a[0], a[1], max(a[2], safe_z)] + a[3:]
    over = [b[0], b[1], max(b[2], safe_z)] + b[3:]
    out = []
    for w in (lift, over, b):
        w = _r(w, 5)
        if not out or out[-1] != w:
            out.append(w)
    return out


def _path_clear(a, b, footprint, clear_m, obstacle_points, hand_radius_m, step_m=0.005):
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = max(2, int(math.ceil(np.linalg.norm(b[:2] - a[:2]) / step_m)) + 1)
    for t in np.linspace(0.0, 1.0, k):
        if _dist_to_rect(a[:2] + t * (b[:2] - a[:2]), footprint) < clear_m:
            return False
    if obstacle_points is not None:
        O = np.asarray(obstacle_points, float).reshape(-1, 3)
        O = O[np.all(np.isfinite(O), axis=1)]
        if len(O) and (_seg_dist(O, a, b) < hand_radius_m).any():
            return False
    return True


def _check(footprint):
    if not footprint or not footprint.get("ok"):
        raise ValueError("no usable footprint: %s" % (footprint or {}).get("reason", "missing"))


def _dist_to_rect(p_xy, footprint):
    rel = np.asarray(p_xy, float)[:2] - np.asarray(footprint["center"], float)
    du = abs(rel @ np.asarray(footprint["u"], float)) - footprint["length"] / 2
    dv = abs(rel @ np.asarray(footprint["v"], float)) - footprint["width"] / 2
    return float(np.hypot(max(du, 0.0), max(dv, 0.0))) if (du > 0 or dv > 0) else -min(-du, -dv)


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def plan_side_views(footprint, arm_base, ee_pose=None, *, mode="overview", sides=None, n_per_side=None,
                    standoff_m=None, elevation_deg=None, face_height_frac=0.5, edge_margin_frac=0.15,
                    unconfirmed_margin_m=0.05, transit_clearance_m=0.10, obstacle_points=None,
                    roll_options=(0.0, math.pi), reach=None, yaw_weight_m_per_rad=0.10,
                    min_face_clear_m=0.05, min_table_clear_m=0.03, hand_radius_m=0.05,
                    hand_length_m=0.12, los_exclude_m=0.03, los_radius_m=0.012, los_min_points=5,
                    adapt=True, elevation_steps_deg=(0.0, 15.0, 30.0), standoff_scales=(1.0, 0.8, 0.6),
                    max_elevation_deg=65.0, optics=None, opening_width=None, focus=None, focus_face=None):
    """Ordered camera/hand view poses around the device's sides.

    ``mode``: ``"overview"`` (one view per side, whole side in frame) or ``"close"`` (``n_per_side``
    views spread along each side, inset by ``edge_margin_frac`` of its length). ``standoff_m``,
    ``elevation_deg`` and ``n_per_side`` override the mode's defaults. ``sides`` restricts to some
    side ids (e.g. ``["near"]`` for a close look where the overview saw a port).

    Each view's target sits on the side's face at ``face_height_frac`` of the measured height. The
    fingertips stand ``standoff_m`` from it, outward along the side normal and ``elevation_deg``
    above it; an unconfirmed side gets ``unconfirmed_margin_m`` more stand-off (its face may lie
    further out). A view is ``feasible=False`` (with ``reasons``) when it is outside ``reach``
    (default :data:`FRANKA_REACH`), the fingertips are within ``min_face_clear_m`` of the footprint
    or ``min_table_clear_m`` of the table, or (when ``obstacle_points``, measured, e.g. the whole
    device incl. lid, are given) an obstacle is within ``hand_radius_m`` of the hand or blocks the
    line of sight.

    With ``adapt`` an infeasible nominal view is retried steeper (``elevation_steps_deg`` added, up to
    ``max_elevation_deg``), then closer (``standoff_scales``); the first feasible one is kept with
    ``adapted=True``, else the nominal one is reported infeasible.

    With ``optics`` and ``opening_width``, invert the calibrated camera projection instead.
    Overview views frame a whole face; close views can aim at a measured ``focus`` on that face.

    Feasible views are ordered by a greedy tour from the current fingertip position (the arm base if
    ``ee_pose`` is None, so the near side comes first): cost = XY travel + ``yaw_weight_m_per_rad`` x
    |hand-yaw turn|. Infeasible views follow in side order. Each view carries ``transit`` waypoints
    from the previous feasible view (or ``ee_pose``): a direct move when the straight path keeps
    ``min_face_clear_m`` from the footprint (and ``hand_radius_m`` from obstacle points) or stays above
    ``safe_z``, else lift -> over at ``safe_z`` -> descend.

    Returns ``{"views": [...], "safe_z", "sides": label_sides(...), "warnings"}``."""
    _check(footprint)
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % list(MODES))
    cfg = dict(MODES[mode])
    for k, val in (("standoff_m", standoff_m), ("elevation_deg", elevation_deg), ("n_per_side", n_per_side)):
        if val is not None:
            cfg[k] = val
    if cfg["standoff_m"] <= 0 or not 0.0 <= cfg["elevation_deg"] < 90.0 or int(cfg["n_per_side"]) < 1:
        raise ValueError("need standoff_m > 0, 0 <= elevation_deg < 90, n_per_side >= 1; got %s" % cfg)
    rc = dict(FRANKA_REACH, **(reach or {}))
    base = np.asarray(arm_base, float).ravel()
    base = np.r_[base[:2], base[2] if len(base) > 2 else 0.0]
    shoulder = base + [0.0, 0.0, rc["shoulder_height_m"]]
    labeled = label_sides(footprint, arm_base)
    wanted = set(sides) if sides is not None else set(SIDE_IDS)
    unknown = wanted - set(SIDE_IDS)
    if unknown:
        raise ValueError("unknown side ids %s; use %s" % (sorted(unknown), SIDE_IDS))
    O = None
    if obstacle_points is not None:
        O = np.asarray(obstacle_points, float).reshape(-1, 3)
        O = O[np.all(np.isfinite(O), axis=1)]
    safe_z = safe_transit_z(footprint, O, transit_clearance_m)
    z_target = footprint["z_bottom"] + face_height_frac * footprint["height"]
    warnings = list(footprint.get("warnings", []))
    if footprint.get("height", 0.0) < 0.005:
        warnings.append("measured side height < 5 mm: side faces barely seen, target height uncertain")

    cands = []
    n = int(cfg["n_per_side"])
    fr = [0.5] if n == 1 else list(np.linspace(edge_margin_frac, 1.0 - edge_margin_frac, n))
    # Fallbacks when the nominal view is unreachable / unsafe: look more steeply down first (same
    # distance, hand closer to the side horizontally), then come closer. Least change first.
    tries = [(cfg["standoff_m"], cfg["elevation_deg"])] + [
        (cfg["standoff_m"] * s, min(cfg["elevation_deg"] + de, max(max_elevation_deg, cfg["elevation_deg"])))
        for s in standoff_scales for de in elevation_steps_deg]
    tries = list(dict.fromkeys((round(s, 6), round(e, 6)) for s, e in tries))
    if not adapt:
        tries = tries[:1]

    def make(sd, i, f, stand, elev_deg, optical=None, aim=None):
        nrm = np.asarray(sd["normal"], float)[:2]
        e0, e1 = (np.asarray(e, float) for e in sd["endpoints"])
        elev = math.radians(elev_deg)
        target = np.r_[e0 + f * (e1 - e0), z_target] if aim is None else aim
        azimuth, tilt = math.atan2(-nrm[1], -nrm[0]), math.pi / 2 - elev
        if optical is None:
            pos = target + np.r_[nrm * stand * math.cos(elev), stand * math.sin(elev)]
            eye = pos
        else:
            _, pos, eye, tilt, azimuth, roll = optical
            stand = np.linalg.norm(eye - target)
            elev_deg = math.degrees(math.asin((eye[2] - target[2]) / stand))
        appr = np.array([math.cos(azimuth) * math.sin(tilt), math.sin(azimuth) * math.sin(tilt),
                         -math.cos(tilt)])
        reasons = []
        d_xy = float(np.hypot(*(pos[:2] - base[:2])))
        if d_xy < rc["min_xy_m"]:
            reasons.append("too_close_to_base")
        if d_xy > rc["max_xy_m"]:
            reasons.append("beyond_reach_xy")
        if float(np.linalg.norm(pos - shoulder)) > rc["max_3d_m"]:
            reasons.append("beyond_reach_3d")
        to_view = pos[:2] - base[:2]
        cos_back = float((appr[:2] @ to_view) / max(np.linalg.norm(to_view) * np.linalg.norm(appr[:2]), 1e-9))
        if cos_back < rc["back_cos"] and d_xy > rc["max_xy_back_m"]:
            reasons.append("awkward_back_reach")
        if _dist_to_rect(pos[:2], footprint) < min_face_clear_m:
            reasons.append("hand_too_close_to_device")
        if pos[2] < footprint["z_bottom"] + min_table_clear_m:
            reasons.append("below_table_clearance")
        if optical is not None:
            hand = pos - np.linspace(0., hand_length_m, 5)[:, None] * appr
            if any(p[2] < footprint["z_top"] + hand_radius_m and
                   _dist_to_rect(p[:2], footprint) < hand_radius_m for p in hand):
                reasons.append("hand_body_too_close_to_device")
            if np.any(_seg_dist(hand, eye, target) < .7 * hand_radius_m):
                reasons.append("hand_blocks_camera")
        if (optical is None or not reasons) and O is not None and len(O):
            if (_seg_dist(O, pos, pos - appr * hand_length_m) < hand_radius_m).any():
                reasons.append("obstacle_near_hand")
            far = np.linalg.norm(O - target, axis=1) > los_exclude_m
            if int((_seg_dist(O[far], eye, target) < los_radius_m).sum()) >= los_min_points:
                reasons.append("line_of_sight_blocked")
        candidate = {
            "id": "%s#%d" % (sd["id"], i), "side": sd["id"], "index": i, "mode": mode,
            "kind": sd["kind"], "confirmed": sd["confirmed"], "coverage": sd["coverage"],
            "normal": sd["normal"], "target": _r(target), "position": pos,
            "azimuth": azimuth, "tilt": tilt,
            "standoff_m": _r(stand), "elevation_deg": _r(elev_deg, 2), "reach_xy_m": _r(d_xy),
            "feasible": not reasons, "reasons": reasons,
        }
        if optical is not None:
            candidate.update(camera_position=eye.tolist(), optical_roll=roll)
        return candidate

    def calibrated(sd, i, f):
        tangent = np.asarray(sd["tangent"])
        target = np.array(sd["midpoint"], float)
        target[2] = z_target
        segment = sd["length"]
        headings = (0., -18., 18., -35., 35., -52., 52.)
        if mode == "close":
            segment = min(segment, 5 * opening_width)
            if focus is not None:
                if focus_face is not None:
                    normal = np.asarray(focus_face["normal"])
                    tangent = np.array([-normal[1], normal[0], 0.])
                    sd = dict(sd, normal=normal.tolist(), tangent=tangent.tolist())
                    target = np.asarray(focus_face["center"], float).copy()
                # Aim on the estimated plane, not at a noisy depth sample behind it.
                target += (np.asarray(focus) - target) @ tangent * tangent
                target[2] = focus[2] if focus_face is not None else np.clip(
                    focus[2], footprint["z_bottom"], footprint["z_top"])
                headings = ((-24., -36.), (24., 36.), (0.,), (-48., 48.))[i % 4]
            else:
                e0, e1 = np.asarray(sd["endpoints"])
                target[:2] = e0 + f * (e1 - e0)
        candidates = optics.candidates(target, tangent, segment, np.asarray(sd["normal"]), opening_width,
                                       headings)
        valid = []
        failures = set()
        for optical in candidates:
            c = make(sd, i, f, cfg["standoff_m"], cfg["elevation_deg"], optical=optical, aim=target)
            if not c["feasible"]:
                failures.update(c["reasons"])
                continue
            c["segment_length"] = segment
            if focus_face is not None:
                c["tangent"] = sd["tangent"]
            if all(np.linalg.norm(c["position"] - other["position"]) >= .075 for other in valid):
                valid.append(c)
                if len(valid) == 6:
                    break
        if not valid:
            nominal = make(sd, i, f, cfg["standoff_m"], cfg["elevation_deg"], aim=target)
            return dict(nominal, feasible=False, adapted=False,
                        reasons=sorted(failures) or ["no_framed_camera_pose"])
        return dict(valid[0], adapted=True, alternatives=valid[1:])

    for sd in labeled:
        if sd["id"] not in wanted:
            continue
        extra = 0.0 if sd["confirmed"] else unconfirmed_margin_m
        for i, f in enumerate(fr):
            if optics is not None:
                cands.append(calibrated(sd, i, f))
                continue
            first = None
            for k, (stand, elev_deg) in enumerate(tries):
                c = make(sd, i, f, stand + extra, elev_deg)
                c["adapted"] = k > 0
                first = first or c
                if c["feasible"]:
                    break
            cands.append(c if c["feasible"] else first)

    def orient(c, prev_yaw):
        best = None
        for roll in (c["optical_roll"],) if "optical_roll" in c else roll_options:
            m = matrix_from_approach(c["tilt"], c["azimuth"], roll)
            hy = wrap_angle(math.atan2(m[4], m[1]))
            dy = 0.0 if prev_yaw is None else shortest_yaw_delta(prev_yaw, hy)
            if best is None or abs(dy) < abs(best[2]) - 1e-9:
                best = (roll, hy, dy)
        return best

    def transit(a, b):
        return transit_waypoints(a, b, safe_z, footprint, min_face_clear_m, O, hand_radius_m)

    start_pose = None if ee_pose is None else [float(x) for x in ee_pose]
    cur_xy = base[:2] if start_pose is None else np.asarray(start_pose[:2])
    cur_yaw = None if start_pose is None else hand_yaw(start_pose)
    prev_pose = start_pose
    todo = [c for c in cands if c["feasible"]]
    ordered = []
    while todo:
        scored = []
        for k, c in enumerate(todo):
            roll, hy, dy = orient(c, cur_yaw)
            cost = float(np.hypot(*(c["position"][:2] - cur_xy))) + yaw_weight_m_per_rad * abs(dy)
            scored.append((round(cost, 9), k, roll, hy, dy))
        cost, k, roll, hy, dy = min(scored)
        c = todo.pop(k)
        cur_xy, cur_yaw = c["position"][:2].copy(), hy
        alternatives = c.pop("alternatives", [])
        view = _finish(c, roll, hy, dy, prev_pose, transit)
        if alternatives:
            view["alternatives"] = [
                _finish(other, *orient(other, cur_yaw), prev_pose, transit) for other in alternatives]
        ordered.append(view)
        prev_pose = ordered[-1]["pose"]
    for c in cands:
        if not c["feasible"]:
            roll, hy, _ = orient(c, None)
            ordered.append(_finish(c, roll, hy, None, None, transit))
    for k, c in enumerate(ordered):
        c["order"] = k
    return {"views": ordered, "safe_z": safe_z, "sides": labeled, "warnings": warnings}


def _finish(c, roll, hy, dy, prev_pose, transit):
    euler = ee_euler_from_approach(c["tilt"], c["azimuth"], roll)
    pose = _r(list(c.pop("position")) + list(euler), 5)
    c.update({
        "pose": pose, "approach": _r(approach_axis_from_euler(euler)), "roll": _r(roll, 5),
        "image_flipped": abs(wrap_angle(roll)) > math.pi / 2, "hand_yaw": _r(hy, 5),
        "yaw_delta": None if dy is None else _r(dy, 5),
        "transit": None if prev_pose is None else transit(prev_pose, pose),
    })
    c["azimuth"], c["tilt"] = _r(c["azimuth"], 5), _r(c["tilt"], 5)
    return c


def scan_views(points, arm_base, ee_pose=None, table_z=None, **plan_kwargs):
    """One call: :func:`estimate_footprint` then :func:`plan_side_views`.

    Returns ``{"ok": False, "footprint": ...}`` when the points do not give a usable footprint,
    else the plan with ``ok=True`` and the ``footprint``."""
    fp = estimate_footprint(points, table_z)
    if not fp["ok"]:
        return {"ok": False, "footprint": fp, "views": [], "warnings": [fp["reason"]]}
    plan = plan_side_views(fp, arm_base, ee_pose, **plan_kwargs)
    return dict(plan, ok=True, footprint=fp)
