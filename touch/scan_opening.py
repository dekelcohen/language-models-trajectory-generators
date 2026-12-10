"""Consensus for small openings observed from distinct calibrated wrist poses."""

import numpy as np


def select_opening(views, opening_width, *, face_tolerance=.012, height_tolerance=.004):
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
    ambiguous = any(n == votes and (abs((q - aim) @ along) > span
                                    or abs(q[2] - aim[2]) > height_tolerance)
                    for n, _, q, _ in proposals)
    return {"outcome": "confirmed" if votes >= 2 and not ambiguous else "unconfirmed",
            "ambiguous": ambiguous, "votes": votes, "position": aim.tolist(),
            "axis": (-normal).tolist(), "search_line": along.tolist(),
            "search_half": max(.003, spread / 2 + .002),
            "search_cross": max(.0008, z_spread / 2)}
