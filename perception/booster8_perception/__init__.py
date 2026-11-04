"""Off-board object detection and tracking for the Booster_8 person-follow project."""
from booster8_perception.detector import DEFAULT_MODEL, Detection, Detector
from booster8_perception.tracker import TRACK_CONF, TRACKER_DEFAULTS, Tracker

__all__ = ["DEFAULT_MODEL", "TRACKER_DEFAULTS", "TRACK_CONF", "Detection", "Detector", "Tracker"]
