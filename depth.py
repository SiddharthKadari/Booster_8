"""Depth layer: tracked boxes + masks + aligned depth image -> objects located by (theta, proximity).

    objects = locate(tracks, depth, frame.shape, camera_width)
    # [{"id": 3, "class": "person", "conf": 0.91, "theta": -112.0, "proximity": 1840.0}, ...]

theta      horizontal offset of the box centre from the image centreline, in camera pixels,
           times THETA_PER_PIXEL. Positive = right of centre.
proximity  median depth over the object's segmentation mask, eroded by ERODE_PX so edge pixels
           (where depth smears onto the background) are left out, times PROXIMITY_SCALE.
           If there is no mask (a detect-only model) or it has too few valid depth pixels, the
           median of a central patch of the box is used instead. None if neither has enough.

The depth image must be aligned to the colour image (same viewpoint); its resolution may differ.
Invalid depth is 0 or NaN, as in ROS REP 118.
"""
from __future__ import annotations

import cv2
import numpy as np

THETA_PER_PIXEL = 0.25   # calibrate later; use a negative value for ROS's left-positive convention
PROXIMITY_SCALE = 1.0   # depth units -> proximity units, e.g. 0.001 turns 16UC1 millimetres into metres
ERODE_PX = 2            # pixels trimmed off each mask edge (at 640 px frame width) before taking depth
PATCH_X = (0.3, 0.7)    # fallback patch columns, as fractions of box width
PATCH_Y = (0.15, 0.6)   # fallback patch rows, as fractions of box height from the top: the torso
MIN_VALID = 20          # fewest valid depth pixels needed for an estimate


def median_valid(values: np.ndarray) -> float | None:
    valid = values[np.isfinite(values) & (values > 0)]
    return float(np.median(valid)) if valid.size >= MIN_VALID else None


def mask_median(depth: np.ndarray, mask: np.ndarray) -> float | None:
    """Median valid depth under an HxW bool mask (same size as depth), after eroding its edges."""
    if ERODE_PX:
        kernel = np.ones((2 * ERODE_PX + 1, 2 * ERODE_PX + 1), np.uint8)
        mask = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    return median_valid(depth[mask])


def patch_median(depth: np.ndarray, xyxy) -> float | None:
    """Median valid depth in the central patch of an xyxy box."""
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    H, W = depth.shape
    c1, c2 = max(int(x1 + PATCH_X[0] * w), 0), min(int(np.ceil(x1 + PATCH_X[1] * w)), W)
    r1, r2 = max(int(y1 + PATCH_Y[0] * h), 0), min(int(np.ceil(y1 + PATCH_Y[1] * h)), H)
    return median_valid(depth[r1:r2, c1:c2])


def locate(tracks, depth: np.ndarray | None, frame_shape, camera_width: int | None = None) -> list[dict]:
    """tracks: ByteTrack output, boxes in frame pixels; t.det.mask is used if present.
    depth: HxW array aligned to the frame, or None.
    camera_width: the camera's own width if the frame was downscaled, so theta stays in camera pixels.
    Returns one dict per track, in the same order."""
    h, w = frame_shape[:2]
    to_camera_px = (camera_width or w) / w
    if depth is not None and depth.shape[:2] != (h, w):
        # Nearest neighbour never blends a person's depth with the background behind them.
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    objects = []
    for t in tracks:
        x1, _, x2, _ = t.xyxy
        theta = ((x1 + x2) / 2 - w / 2) * to_camera_px * THETA_PER_PIXEL
        proximity = None
        if depth is not None:
            mask = getattr(getattr(t, "det", None), "mask", None)
            d = mask_median(depth, mask) if mask is not None else None
            if d is None:
                d = patch_median(depth, t.xyxy)
            proximity = None if d is None else round(d * PROXIMITY_SCALE, 3)
        objects.append({"id": t.track_id, "class": t.class_name, "conf": round(t.conf, 2),
                        "theta": round(theta, 4), "proximity": proximity})
    return objects
