"""Clock a fixed-frame-rate video command log into the existing policy input."""
import csv
import math


class Recording:
    def __init__(self, path, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("B8_FOLLOW_FPS must be the original video's positive frame rate")
        self.fps = fps
        self.samples = []
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                values = tuple(float(row[key]) for key in ("vx_m_s", "vy_m_s", "yaw_rad_s"))
                if not all(math.isfinite(v) for v in values):
                    raise ValueError("nonfinite command in recording")
                self.samples.append(values)
        if not self.samples:
            raise ValueError("empty follower recording")
        self.reset()

    def reset(self):
        self.index = -1

    def update(self, t, commands):
        # Select the newest frame due. Between frames, leave the policy watchdog alone.
        index = min(int(t * self.fps + 1e-9), len(self.samples))
        if index == self.index:
            return
        self.index = index
        if index == len(self.samples) or not any(self.samples[index]):
            commands.stop()
        else:
            commands.set(*self.samples[index])
