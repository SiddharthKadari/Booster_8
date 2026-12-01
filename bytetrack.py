"""Minimal ByteTrack (Zhang et al., ECCV 2022, https://arxiv.org/abs/2110.06864).

    tracker = ByteTrack()
    for frame in video:
        tracks = tracker.update(detector(frame))   # each has track_id, xyxy, conf, class_id

Detections are any objects with .xyxy, .conf and .class_id (object_detect.Detection fits).
Give the tracker low-confidence boxes too (detector conf about 0.1): using them is the point
of ByteTrack. Each frame:

  1. Predict every track forward with a constant-velocity Kalman filter.
  2. Match high-score boxes to tracked and lost tracks by IoU.
  3. Match low-score boxes to the tracked tracks still unmatched. Low scores are often
     partly occluded objects, so this keeps their IDs. Tracks unmatched now become lost.
  4. Match leftover high-score boxes to new tracks seen only once. Unmatched new tracks die.
  5. Start new tracks from leftover high-score boxes. Forget tracks lost for too long.

Two small changes from the reference code: an ID is assigned when a track is confirmed,
so IDs have no gaps, and the duplicate-track cleanup step is left out.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


class KalmanFilter:
    """State (cx, cy, aspect w/h, height) plus their velocities, in pixels per frame.

    Noise scales with box height, as in the ByteTrack and DeepSORT filter.
    """

    POS, VEL = 1 / 20, 1 / 160
    F = np.eye(8) + np.eye(8, k=4)  # x += v each frame
    H = np.eye(4, 8)

    def __init__(self, xyah: np.ndarray):
        h = xyah[3]
        self.x = np.r_[xyah, np.zeros(4)]
        std = [2 * self.POS * h, 2 * self.POS * h, 1e-2, 2 * self.POS * h,
               10 * self.VEL * h, 10 * self.VEL * h, 1e-5, 10 * self.VEL * h]
        self.P = np.diag(np.square(std))

    def predict(self) -> None:
        h = self.x[3]
        std = [self.POS * h, self.POS * h, 1e-2, self.POS * h, self.VEL * h, self.VEL * h, 1e-5, self.VEL * h]
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.diag(np.square(std))

    def update(self, xyah: np.ndarray) -> None:
        h = self.x[3]
        R = np.diag(np.square([self.POS * h, self.POS * h, 1e-1, self.POS * h]))
        S = self.H @ self.P @ self.H.T + R
        K = np.linalg.solve(S, self.H @ self.P).T  # P H^T S^-1, S and P symmetric
        self.x = self.x + K @ (xyah - self.H @ self.x)
        self.P = self.P - K @ S @ K.T


def xyxy_to_xyah(b) -> np.ndarray:
    x1, y1, x2, y2 = b
    w, h = x2 - x1, max(y2 - y1, 1e-6)
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h], dtype=float)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between Nx4 and Mx4 xyxy arrays."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match(tracks: list[Track], dets: list, max_cost: float, use_score: bool):
    """Hungarian matching on 1 - IoU (times det score if use_score). Returns
    (matched pairs, unmatched tracks, unmatched dets)."""
    if not tracks or not dets:
        return [], list(tracks), list(dets)
    sim = iou(np.array([t.xyxy for t in tracks]), np.array([d.xyxy for d in dets], dtype=float))
    if use_score:
        sim = sim * np.array([d.conf for d in dets])[None, :]
    cost = 1.0 - sim
    pairs = [(r, c) for r, c in zip(*linear_sum_assignment(cost)) if cost[r, c] <= max_cost]
    used_t, used_d = {r for r, _ in pairs}, {c for _, c in pairs}
    return ([(tracks[r], dets[c]) for r, c in pairs],
            [t for i, t in enumerate(tracks) if i not in used_t],
            [d for i, d in enumerate(dets) if i not in used_d])


class Track:
    def __init__(self, det, frame: int):
        self.kf = KalmanFilter(xyxy_to_xyah(det.xyxy))
        self.track_id: int | None = None  # set on confirmation
        self.conf, self.class_id = float(det.conf), int(det.class_id)
        self.class_name = getattr(det, "class_name", str(self.class_id))
        self.det = det  # the detection matched most recently, e.g. to reach its mask
        self.last_frame = frame
        self.lost = False

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        cx, cy, a, h = self.kf.x[:4]
        w = a * h
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    def predict(self) -> None:
        if self.lost:
            self.kf.x[7] = 0.0  # stop a coasting box from growing or shrinking
        self.kf.predict()

    def update(self, det, frame: int) -> None:
        self.kf.update(xyxy_to_xyah(det.xyxy))
        self.conf, self.class_id = float(det.conf), int(det.class_id)
        self.class_name = getattr(det, "class_name", self.class_name)
        self.det = det
        self.last_frame = frame
        self.lost = False

    def __repr__(self) -> str:
        return f"Track(id={self.track_id}, {self.class_name}, conf={self.conf:.2f}, xyxy={tuple(round(v) for v in self.xyxy)})"


class ByteTrack:
    def __init__(self, high_thresh: float = 0.5, low_thresh: float = 0.1, new_track_thresh: float = 0.6,
                 match_thresh: float = 0.8, max_lost_frames: int = 30):
        """high_thresh splits high- and low-score boxes; boxes under low_thresh are ignored.
        new_track_thresh: score needed to start a track. match_thresh: largest 1 - IoU*score
        accepted in the first round. max_lost_frames: how long a lost track can come back,
        30 frames is 1 s at 30 fps.
        """
        self.high, self.low, self.new = high_thresh, low_thresh, new_track_thresh
        self.match_thresh, self.max_lost = match_thresh, max_lost_frames
        self.frame = 0
        self.next_id = 1
        self.tracks: list[Track] = []  # confirmed tracks, tracked or lost
        self.tentative: list[Track] = []  # seen once, not yet confirmed

    def _confirm(self, track: Track) -> None:
        track.track_id = self.next_id
        self.next_id += 1

    def update(self, detections) -> list[Track]:
        """Advance one frame. Returns the confirmed tracks matched in this frame."""
        self.frame += 1
        high = [d for d in detections if d.conf >= self.high]
        low = [d for d in detections if self.low <= d.conf < self.high]
        for t in self.tracks + self.tentative:
            t.predict()

        # 1. High-score boxes against all confirmed tracks, lost ones included.
        pairs, unmatched, high = match(self.tracks, high, self.match_thresh, use_score=True)
        for t, d in pairs:
            t.update(d, self.frame)

        # 2. Low-score boxes against tracks that were being tracked until now.
        pairs, unmatched_tracked, _ = match([t for t in unmatched if not t.lost], low, 0.5, use_score=False)
        for t, d in pairs:
            t.update(d, self.frame)
        for t in unmatched_tracked:
            t.lost = True

        # 3. Remaining high-score boxes against tentative tracks; unmatched tentative tracks die.
        pairs, _, high = match(self.tentative, high, 0.7, use_score=True)
        for t, d in pairs:
            t.update(d, self.frame)
            self._confirm(t)
            self.tracks.append(t)

        # 4. New tentative tracks. On the first frame there is no history, so confirm at once.
        self.tentative = [Track(d, self.frame) for d in high if d.conf >= self.new]
        if self.frame == 1:
            for t in self.tentative:
                self._confirm(t)
            self.tracks, self.tentative = self.tentative, []

        self.tracks = [t for t in self.tracks if self.frame - t.last_frame <= self.max_lost]
        return [t for t in self.tracks if t.last_frame == self.frame]
