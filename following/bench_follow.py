"""One-dimensional closed-loop benchmark with an ideal camera and velocity response."""
import sys
from pathlib import Path
from types import SimpleNamespace

from follower import Follower

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "booster8_deploy"))
from velocity_command import DEFAULT_LIMITS, VelocityCommandInput


def run():
    dt = 0.02  # 50 Hz walking policy
    goal = 1.0
    robot_x = 0.0
    person_x = goal
    follower = Follower(goal_m=goal, calibration_m=goal)
    t = 0.0
    commands = VelocityCommandInput(**DEFAULT_LIMITS, clock=lambda: t)
    min_range_after_move = float("inf")
    for tick in range(750):
        t = tick * dt
        # Start on the calibration mark. Walk away at 0.15 m/s from 1 s to 5 s.
        distance = person_x - robot_x
        if tick % 5 == 0:  # 10 Hz ideal, centered, full-height box
            box_height = 300 * goal / distance
            track = SimpleNamespace(class_name="person", track_id=7,
                                    xyxy=(270, 240 - box_height / 2, 370, 240 + box_height / 2))
            follower.update([track], 640, 480).apply(commands)
        vx = float(commands.step(dt)[0])
        robot_x += vx * dt
        if 50 <= tick < 250:
            person_x += 0.15 * dt
        if tick >= 250:
            min_range_after_move = min(min_range_after_move, person_x - robot_x)

    final_range = person_x - robot_x
    overshoot = max(0.0, goal - min_range_after_move)
    return final_range, overshoot


if __name__ == "__main__":
    distance, overshoot = run()
    print(f"At 15 s: true separation {distance:.3f} m, signed error {distance-1.0:+.3f} m.")
    print(f"Overshoot toward person after they stopped: {overshoot:.3f} m.")
    print("Model: ideal full-body boxes, forward velocity integrated exactly; no gait or camera noise.")
