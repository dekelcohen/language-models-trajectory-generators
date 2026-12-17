"""Consensus for small openings observed from distinct calibrated wrist poses."""

import numpy as np

FACE_DEPTH_TOLERANCE_M = .03


def measure_opening_face(points, hit, eye, width):
    """Fit the vertical surface immediately around a pointing hit from measured depth."""
    hit = np.asarray(hit)
    local = points[(np.linalg.norm(points[:, :2] - hit[:2], axis=1) < 3.5 * width)
                   & (abs(points[:, 2] - hit[2]) < width)]
    if len(local) < 20:
        return None
    xy = local[:, :2]
    i, j = np.random.default_rng(0).integers(len(xy), size=(2, 128))
    delta = xy[i] - xy[j]
    long = np.linalg.norm(delta, axis=1) >= 1.5 * width
    if not long.any():
        return None
    normals = delta[long, ::-1] * [-1., 1.]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = np.sum(xy[i[long]] * normals, axis=1)
    keep = abs(xy @ normals.T - offsets) < max(.002, .18 * width)
    keep[:, abs(hit[:2] @ normals.T - offsets) > .65 * width] = False
    inliers = local[keep[:, np.argmax(keep.sum(axis=0))]]
    if len(inliers) < max(20, .40 * len(local)) or np.ptp(np.percentile(inliers[:, 2], [5, 95])) < .4 * width:
        return None
    mid = inliers.mean(0)
    _, _, axes = np.linalg.svd(inliers[:, :2] - mid[:2], full_matrices=False)
    if np.ptp(inliers[:, :2] @ axes[0]) < 2 * width:
        return None
    normal = np.r_[axes[1], 0.]
    if (eye - mid) @ normal < 0:
        normal *= -1.
    return {"center": mid.tolist(), "normal": normal.tolist()}


def _close_consensus(views, width):
    """Resolve a broad overview hit with two tighter, unambiguous close observations."""
    close_views = [v for v in views if v.get("mode") == "close"]
    close = select_opening(close_views, width, reject_competing=True, max_spread=width / 2)
    if close["outcome"] != "confirmed":
        return None
    for overview in (v for v in views if v.get("mode") == "overview"):
        if any(np.linalg.norm(np.subtract(overview["camera_pos"], v["camera_pos"]))
               < max(.01, width) for v in close_views):
            continue
        # Allow the overview to support either edge of the tighter agreement window.
        if any(np.linalg.norm(np.subtract(h["position"], close["position"])) <= 1.25 * width
               for h in overview["hits"]):
            return close
    return None


def select_local_opening(views, width):
    """Apply the usual point consensus only to views with agreeing local depth planes."""
    faces = [hit["face"] for view in views for hit in view["hits"] if "face" in hit]
    estimates = []
    for face in faces:
        center, normal = np.asarray(face["center"]), np.asarray(face["normal"])
        matched = [
            {**view, **face, "hits": [h for h in view["hits"] if "face" in h
                                     and np.dot(h["face"]["normal"], normal) > .97
                                     and abs((h["face"]["center"] - center) @ normal) <= width / 2]}
            for view in views]
        estimate = select_opening(matched, width, reject_competing=True)
        if "position" in estimate:
            p = np.asarray(estimate["position"])
            options = [v["hits"] for v in matched if v["hits"]]
            crowded = sum(any(np.linalg.norm(np.subtract(a["position"], b["position"])) > width
                              for i, a in enumerate(hits) for b in hits[i + 1:]) for hits in options)
            isolated_vote = any(all(np.linalg.norm(h["position"] - p) <= width for h in hits)
                                for hits in options)
            if crowded >= 2 and not isolated_vote:
                estimate = (_close_consensus(matched, width)
                            or dict(estimate, outcome="unconfirmed", ambiguous=True))
            estimates.append({**estimate, "face": face})
    if not estimates:
        return {"outcome": "no_opening"}
    best = max(estimates, key=lambda e: (e["votes"], not e["ambiguous"]))
    if any(e["votes"] == best["votes"] and
           (np.linalg.norm(np.subtract(e["position"], best["position"])) > width
            or np.dot(e["face"]["normal"], best["face"]["normal"]) <= .97) for e in estimates):
        return dict(best, outcome="unconfirmed", ambiguous=True)
    return best


def select_opening(views, opening_width, *, face_tolerance=.012, height_tolerance=.004,
                   reject_competing=False, max_spread=None):
    """Rank candidates on one measured face. A view contributes at most one vote.

    Each view supplies ``camera_pos`` and ``hits`` (world ``position`` dicts) and shares
    the measured face's ``center`` and horizontal outward ``normal``.
    """
    if not views:
        return {"outcome": "no_opening"}
    center = np.asarray(views[0]["center"], float)
    normal = np.asarray(views[0]["normal"], float)
    along = np.array([-normal[1], normal[0], 0.])
    span = float(opening_width)
    separation = max(.01, span)
    points = []
    for i, view in enumerate(views):
        camera = np.asarray(view["camera_pos"], float)
        for hit in view["hits"]:
            p = np.asarray(hit["position"], float)
            if p.shape == (3,) and np.all(np.isfinite(p)) and abs((p - center) @ normal) <= face_tolerance:
                points.append((i, camera, p))
    proposals = []
    for i, camera, anchor in points:
        compatible = []
        for j, other, p in points:
            dx, dz = abs((p - anchor) @ along), abs(p[2] - anchor[2])
            if dx <= span and dz <= height_tolerance:
                compatible.append((dx / span + dz / height_tolerance, j, other, p))
        chosen = [(camera, anchor)]
        used = {i}
        for _, j, other, p in sorted(compatible, key=lambda x: x[0]):
            if j in used or any(np.linalg.norm(other - c) < separation for c, _ in chosen):
                continue
            if any(abs((p - q) @ along) > span or abs(p[2] - q[2]) > height_tolerance for _, q in chosen):
                continue
            chosen.append((other, p))
            used.add(j)
        xyz = np.stack([p for _, p in chosen])
        aim = np.median(xyz, axis=0)
        spread = float(np.ptp(xyz @ along))
        proposals.append((len(chosen), spread, aim, float(np.ptp(xyz[:, 2]))))
    if not proposals:
        return {"outcome": "no_opening"}
    proposals.sort(key=lambda p: (-p[0], p[1], p[3]))
    votes, spread, aim, z_spread = proposals[0]
    ambiguous = any((n == votes or (reject_competing and n >= 2))
                    and (abs((q - aim) @ along) > span or abs(q[2] - aim[2]) > height_tolerance)
                    for n, _, q, _ in proposals)
    confirmed = votes >= 2 and not ambiguous and (max_spread is None or spread <= max_spread)
    return {"outcome": "confirmed" if confirmed else "unconfirmed",
            "ambiguous": ambiguous, "votes": votes, "position": aim.tolist(),
            "axis": (-normal).tolist(), "search_line": along.tolist(),
            "search_half": max(.003, spread / 2 + .002),
            "search_cross": max(.0008, z_spread / 2)}
