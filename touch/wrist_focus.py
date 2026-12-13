"""Use calibrated wrist projection for centering and crop-to-depth registration."""

import numpy as np


def centering_shift(view_matrix, target):
    """Translation at fixed hand orientation that puts a world point on the optical axis."""
    view = np.asarray(view_matrix, float)
    xyz = (view @ np.r_[target, 1.])[:3]
    if not np.all(np.isfinite(xyz)) or xyz[2] >= 0:
        return None
    return view[:2, :3].T @ xyz[:2]


def crop_box(size, center, zoom):
    """Return a frame-bounded PIL crop box, keeping the requested zoom near image edges."""
    if not 1 <= zoom <= 4:
        raise ValueError("wrist crop zoom must be between 1 and 4")
    w, h = size
    cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
    x = min(max(round(center[0] - cw / 2), 0), w - cw)
    y = min(max(round(center[1] - ch / 2), 0), h - ch)
    return x, y, x + cw, y + ch


def full_frame_pixel(pixel, crop, size):
    """Map a point in the resized VLM image back to the original RGB-D pixel centers."""
    x, y, r, b = crop
    w, h = size
    u, v = pixel
    return (x + (u + .5) * (r - x) / w - .5,
            y + (v + .5) * (b - y) / h - .5)


def hits_near_jaws(hits, pixel, pixel_radius, fingertips, radius_m=None):
    """Keep the old image exclusion unless a calibrated held-object extent is available."""
    return [h for h in hits if np.linalg.norm(np.subtract(h["pixel"], pixel)) <= pixel_radius
            and (radius_m is None or np.linalg.norm(np.subtract(h["position"], fingertips)) <= radius_m)]
