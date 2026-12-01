"""Depth layer: tracked boxes + aligned depth image -> objects located by (theta, proximity).

    objects = locate(tracks, depth, frame.shape, camera_width)
    # [{"id": 3, "class": "person", "conf": 0.91, "theta": -112.0, "proximity": 1840.0}, ...]

theta      horizontal offset of the box centre from the image centreline, in camera pixels,
           times THETA_PER_PIXEL. Positive = right of centre.
proximity  median depth of a central patch of the box (the torso, for a person), times
           PROXIMITY_SCALE. None if the patch has too few valid depth pixels.

The depth image must be aligned to the colour image (same viewpoint); its resolution may differ.
Invalid depth is 0 or NaN, as in ROS REP 118.
"""
from __future__ import annotations

import numpy as np

THETA_PER_PIXEL = 1.0   # calibrate later; use a negative value for ROS's left-positive convention
PROXIMITY_SCALE = 1.0   # depth units -> proximity units, e.g. 0.001 turns 16UC1 millimetres into metres
PATCH_X = (0.3, 0.7)    # patch columns, as fractions of box width
PATCH_Y = (0.15, 0.6)   # patch rows, as fractions of box height from the top: avoids floor and leg gap
MIN_VALID = 20          # fewest valid depth pixels needed for an estimate


def patch_median(depth: np.ndarray, xyxy) -> float | None:
    """Median valid depth in the central patch of an xyxy box given in depth-image pixels."""
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    H, W = depth.shape
    c1, c2 = max(int(x1 + PATCH_X[0] * w), 0), min(int(np.ceil(x1 + PATCH_X[1] * w)), W)
    r1, r2 = max(int(y1 + PATCH_Y[0] * h), 0), min(int(np.ceil(y1 + PATCH_Y[1] * h)), H)
    patch = depth[r1:r2, c1:c2]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(valid)) if valid.size >= MIN_VALID else None


def locate(tracks, depth: np.ndarray | None, frame_shape, camera_width: int | None = None) -> list[dict]:
    """tracks: ByteTrack output, boxes in frame pixels. depth: HxW array aligned to the frame, or None.
    camera_width: the camera's own width if the frame was downscaled, so theta stays in camera pixels.
    Returns one dict per track, in the same order."""
    h, w = frame_shape[:2]
    to_camera_px = (camera_width or w) / w
    objects = []
    for t in tracks:
        x1, y1, x2, y2 = t.xyxy
        theta = ((x1 + x2) / 2 - w / 2) * to_camera_px * THETA_PER_PIXEL
        proximity = None
        if depth is not None:
            sx, sy = depth.shape[1] / w, depth.shape[0] / h  # frame pixels -> depth pixels
            d = patch_median(depth, (x1 * sx, y1 * sy, x2 * sx, y2 * sy))
            proximity = None if d is None else round(d * PROXIMITY_SCALE, 3)
        objects.append({"id": t.track_id, "class": t.class_name, "conf": round(t.conf, 2),
                        "theta": round(theta, 4), "proximity": proximity})
    return objects
