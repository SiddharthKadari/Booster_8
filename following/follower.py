"""Convert confirmed Booster_8 person tracks into body-frame velocity requests."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class Decision:
    state: str
    target_id: int | None = None
    offset: float | None = None       # -1 at the left edge, +1 at the right
    range_est_m: float | None = None  # distance used by the controller, in meters
    vx: float = 0.0                   # forward, m/s
    yaw: float = 0.0                  # left turn, rad/s

    def apply(self, commands):
        """Publish ONCE per new observation to the policy's VelocityCommandInput."""
        if self.vx or self.yaw:
            commands.set(self.vx, 0.0, self.yaw)
        else:
            commands.stop()


class Follower:
    def __init__(self, calibration_m=None, goal_m=1.0, target_id=None, allow_reverse=False, max_vx=0.20):
        if not isfinite(goal_m) or goal_m <= 0 or (
            calibration_m is not None and (not isfinite(calibration_m) or calibration_m <= 0)
        ):
            raise ValueError("calibration and goal distances must be positive and finite")
        self.calibration_m = calibration_m
        self.goal_m = goal_m
        self.target_id = target_id
        self.allow_reverse = allow_reverse
        self.max_vx = max_vx  # forward speed limit, m/s; the operator console lowers it
        self.reference_height = None

    def update(self, tracks, width, height):
        """Accept the team's Detection objects from Tracker.update(), once per frame."""
        people = [t for t in tracks if t.class_name == "person" and t.track_id is not None]
        if self.target_id is None and len(people) != 1:
            return Decision("await_single_person")
        selected = self.target_id if self.target_id is not None else people[0].track_id
        target = next((p for p in people if p.track_id == selected), None)
        if target is None:
            return Decision("target_missing", self.target_id)
        x1, y1, x2, y2 = target.xyxy
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return Decision("invalid_box", self.target_id)
        offset = (x1 + x2) / width - 1
        if self.calibration_m is None:
            distance = getattr(target, "distance_m", None)
            if (isinstance(distance, bool) or not isinstance(distance, Real)
                    or not isfinite(distance) or distance <= 0):
                return Decision("range_unavailable", selected, offset)
            self.target_id = selected
        else:
            # Explicit RGB-only mode for older recordings and the synthetic bench.
            if y1 <= 1 or y2 >= height - 1:
                return Decision("clipped_box", self.target_id)
            fraction = (y2 - y1) / height
            if self.reference_height is None:
                self.target_id = selected
                self.reference_height = fraction
                return Decision("calibrated", selected, offset, self.calibration_m)
            distance = self.calibration_m * self.reference_height / fraction

        return self.from_measurement(selected, offset, distance)

    def from_measurement(self, selected, offset, distance):
        """Drive from a tracked person's normalized rightward offset and metric range."""
        if not isfinite(offset) or abs(offset) > 1:
            return Decision("invalid_offset", selected)
        if (isinstance(distance, bool) or not isinstance(distance, Real)
                or not isfinite(distance) or distance <= 0):
            return Decision("range_unavailable", selected, offset)
        yaw = 0.0 if abs(offset) <= 0.08 else max(-0.30, min(0.30, -0.60 * offset))
        error = distance - self.goal_m
        vx = 0.0
        if abs(offset) >= 0.45:
            state = "turn_first"
        elif error > 0.10:
            vx = min(self.max_vx, 0.5 * (error - 0.10))
            state = "approach"
        elif error < -0.10:
            state = "too_close"
            if self.allow_reverse:
                vx = max(-0.10, 0.5 * (error + 0.10))
                state = "back_up"
        else:
            state = "in_band"
        return Decision(state, selected, offset, distance, vx, yaw)
