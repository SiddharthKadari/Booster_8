"""ByteTrack multi-object tracking on top of `Detector` output.

Wraps Ultralytics' built-in ByteTrack (`ultralytics.trackers.byte_tracker.BYTETracker`)
so callers feed it plain `Detection`s and get `Detection`s back with `track_id`
set. Call `update()` once per frame, including frames with no detections, so
lost tracks age out and a briefly missed target keeps its ID.

    detector = Detector("yolo11n.pt", conf=TRACK_CONF, classes=["person"])
    tracker = Tracker()
    for frame in frames:
        for t in tracker.update(detector.detect(frame)):
            print(t.track_id, t.class_name, t.confidence, t.xyxy)

ByteTrack keeps low-confidence boxes (between track_low_thresh and
track_high_thresh) only to continue existing tracks, never to start one, which
is why the detector runs at a low confidence (TRACK_CONF) when tracking.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from booster8_perception.detector import Detection

TRACK_CONF = 0.1  # detector confidence when tracking, so low-score boxes reach ByteTrack's second pass

# ByteTrack settings chosen for the person-follow robot (see perception/README.md).
TRACKER_DEFAULTS = dict(
    track_high_thresh=0.5,  # boxes at or above this are matched first
    track_low_thresh=0.1,  # boxes between low and high only continue existing tracks
    new_track_thresh=0.6,  # an unmatched box needs at least this score to start a track
    track_buffer=30,  # frames a lost track is kept for re-association (at 30 fps)
    match_thresh=0.8,  # Ultralytics default association cost threshold
    fuse_score=True,  # Ultralytics default: weight IoU by detection score
)


class _Boxes:
    """Numpy-backed stand-in for Ultralytics `Boxes`: what BYTETracker.update reads."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    @property
    def xywh(self):
        xy = (self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2
        wh = self.xyxy[:, 2:] - self.xyxy[:, :2]
        return np.concatenate([xy, wh], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return _Boxes(self.xyxy[index], self.conf[index], self.cls[index])

    @classmethod
    def from_detections(cls, detections):
        return cls([d.xyxy for d in detections], [d.confidence for d in detections], [d.class_id for d in detections])


class Tracker:
    """ByteTrack over successive frames' detections.

    Keyword arguments override TRACKER_DEFAULTS (track_high_thresh,
    track_low_thresh, new_track_thresh, track_buffer, match_thresh, fuse_score).
    frame_rate scales track_buffer on Ultralytics versions that support it.
    """

    def __init__(self, frame_rate=30, **settings):
        unknown = set(settings) - set(TRACKER_DEFAULTS)
        if unknown:
            raise TypeError(f"unknown tracker setting(s): {', '.join(sorted(unknown))}")
        self.settings = {**TRACKER_DEFAULTS, **settings}
        from ultralytics.trackers.byte_tracker import BYTETracker  # lazy, like Detector's YOLO import

        args = SimpleNamespace(tracker_type="bytetrack", **self.settings)
        try:
            self._tracker = BYTETracker(args, frame_rate=int(round(frame_rate)))
        except TypeError:  # newer Ultralytics dropped the frame_rate argument
            self._tracker = BYTETracker(args)

    def update(self, detections, image=None):
        """Feed one frame's detections (possibly empty); return the confirmed tracks seen in this frame.

        Each returned Detection carries its track_id, the detection's class and
        score, and the tracker's (Kalman-smoothed) box. Tracks that missed this
        frame are not returned but keep their ID for up to track_buffer frames.
        image (the BGR frame) is optional; ByteTrack does not use it.
        """
        detections = list(detections)
        rows = self._tracker.update(_Boxes.from_detections(detections), image)
        tracked = []
        for row in np.asarray(rows, dtype=float).reshape(len(rows), -1) if len(rows) else []:
            x1, y1, x2, y2, track_id, score, _cls, idx = row[:8]
            det = detections[int(idx)]
            tracked.append(replace(det, confidence=float(score), xyxy=(float(x1), float(y1), float(x2), float(y2)),
                                  track_id=int(track_id)))
        return tracked

    def reset(self):
        """Forget all tracks and restart IDs at 1 (e.g. when switching to a new video)."""
        self._tracker.reset()
