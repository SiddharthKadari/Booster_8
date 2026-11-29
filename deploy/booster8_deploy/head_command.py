"""Dynamic head commands (look around) next to the Booster_8 K1 walking policy.

HeadCommandInput shapes the commands; like VelocityCommandInput it is thread-safe
within one process:
    set(head_yaw, head_pitch)  - New head angles, rad from the default pose (yaw + left, pitch + down).
    stop()                     - Ramp back to the default pose until the next set().
    reset()                    - Forget everything (policy (re)start).
    step(dt)                   - Advance one policy step; returns the angles to apply.

HeadControl runs K1Policy.step() with those angles as the two head joint targets. The
policy only trained with its own head motion, so while the head is being commanded it is
fed the default head position and zero head velocity. All 20 other targets stay the policy's.

Safety:
    - Angle limits, rate limit, and a 0.5 s timeout that ramps the head back to center.
    - Invalid inputs are rejected and center the head.
    - Take-over ramps from the policy's last head target; hand-back fades out to the
      policy's own head target. Neither steps the target.
    - Without a head command the policy's observations and targets are untouched.

See "Head commands" in deploy/README.md.
"""
import math
import threading
import time

import numpy as np

if __package__:
    from .velocity_command import ACTIVE, DEFAULT_TIMEOUT_S, STOPPED, TIMEOUT, WAITING
else:
    from velocity_command import ACTIVE, DEFAULT_TIMEOUT_S, STOPPED, TIMEOUT, WAITING

DEFAULT_HEAD_LIMITS = dict(yaw_max=0.8, pitch_min=-0.2, pitch_max=0.5)  # rad; joints: +-1.0, [-0.349, 0.855]
DEFAULT_HEAD_RATE = 1.0  # rad/s
HEAD_JOINTS = ("Head_Yaw", "Head_Pitch")
CENTERED_POS, CENTERED_VEL = 0.1, 0.5  # rad, rad/s: the measured head counts as back at the default pose


class HeadCommandInput:
    def __init__(self, yaw_max=DEFAULT_HEAD_LIMITS["yaw_max"], pitch_min=DEFAULT_HEAD_LIMITS["pitch_min"],
                 pitch_max=DEFAULT_HEAD_LIMITS["pitch_max"], timeout_s=DEFAULT_TIMEOUT_S,
                 max_rate=DEFAULT_HEAD_RATE, clock=time.monotonic):
        values = (yaw_max, pitch_min, pitch_max, timeout_s, max_rate)
        if not all(math.isfinite(v) for v in values) or yaw_max < 0 or pitch_min > 0 or pitch_max < 0 \
                or timeout_s <= 0 or max_rate <= 0:
            raise ValueError("head limits must be finite and contain 0, timeout and rate finite and > 0: "
                             f"(yaw_max, pitch_min, pitch_max, timeout_s, max_rate) = {values}")
        self.yaw_max, self.pitch_min, self.pitch_max = yaw_max, pitch_min, pitch_max
        self.timeout_s, self.max_rate = timeout_s, max_rate
        self.clock = clock
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """Forget the last command and output the default pose (call when the policy (re)starts)."""
        with self._lock:
            self._target = np.zeros(2)
            self._stamp = None
            self._stopped = False
        self.angles = np.zeros(2)  # last step() output
        self.engaged = False  # commanding the head: from the first ACTIVE step until release()
        self.status = WAITING

    def clamp(self, head_yaw, head_pitch):
        # float64 throughout: in float32, 0.8 rounds to just above 0.8.
        return np.array([min(max(head_yaw, -self.yaw_max), self.yaw_max),
                         min(max(head_pitch, self.pitch_min), self.pitch_max)])

    def set(self, head_yaw, head_pitch=0.0):
        """New head angles, rad from the default pose. Returns them clamped."""
        try:
            values = [float(v) for v in (head_yaw, head_pitch)]
        except (TypeError, ValueError):
            values = None
        if values is None or not all(math.isfinite(v) for v in values):
            self.stop()
            raise ValueError(f"invalid head command {(head_yaw, head_pitch)!r}; centering the head")
        target = self.clamp(*values)
        with self._lock:
            self._target, self._stamp, self._stopped = target, self.clock(), False
        return target.copy()

    def stop(self):
        """Center the head until the next set()."""
        with self._lock:
            self._target = np.zeros(2)
            self._stamp, self._stopped = self.clock(), True

    def step(self, dt, start=(0.0, 0.0)):
        """Advance by one policy step of dt seconds; returns the (yaw, pitch) offsets from the default pose.

        start: where the ramp begins if a command takes over on this step. A start outside the
        limits is not clamped (that would step the target); the ramp moves into the limits.
        """
        with self._lock:
            target, stamp, stopped = self._target.copy(), self._stamp, self._stopped
        if stopped:
            self.status = STOPPED
        elif stamp is None:
            self.status = WAITING
        elif self.clock() - stamp > self.timeout_s:
            self.status = TIMEOUT
        else:
            self.status = ACTIVE
        if self.status != ACTIVE:
            target[:] = 0.0
        elif not self.engaged:
            self.engaged = True
            self.angles = np.array(start, dtype=np.float64)
        max_delta = self.max_rate * dt
        # Bounding the target (not adding a clipped difference) lands on it exactly.
        self.angles = np.clip(target, self.angles - max_delta, self.angles + max_delta)
        return self.angles.copy()

    def release(self):
        """The head is centered again and the policy's own head targets take over."""
        self.engaged = False


class HeadControl:
    """K1Policy.step() with the two head joints commanded by a HeadCommandInput while it is engaged."""

    def __init__(self, policy, head):
        self.policy, self.head = policy, head
        missing = [name for name in HEAD_JOINTS if name not in policy.joint_names]
        if missing:
            raise ValueError(f"policy has no joint {', '.join(missing)}; head commands need {HEAD_JOINTS}")
        self.index = np.array([policy.joint_names.index(name) for name in HEAD_JOINTS])
        self.default = policy.default_joint_pos[self.index].astype(np.float64)
        self.reset()

    def reset(self):
        self.head.reset()
        self.last = np.zeros(2)  # head targets of the previous step, from the default pose
        self.residual = np.zeros(2)  # hand-back: added to the policy's head targets, fading to zero

    def step(self, dt, ang_vel_b, quat_wxyz, joint_pos, joint_vel, command):
        """One policy step of dt seconds, otherwise like K1Policy.step()."""
        angles = self.head.step(dt, start=self.last)
        released = False
        if self.head.engaged and self.head.status != ACTIVE and not angles.any() and self._centered(
                joint_pos, joint_vel):
            self.head.release()
            released = True
        if self.head.engaged:
            joint_pos, joint_vel = np.array(joint_pos), np.array(joint_vel)
            joint_pos[self.index] = self.policy.default_joint_pos[self.index]
            joint_vel[self.index] = 0.0
        targets = self.policy.step(ang_vel_b, quat_wxyz, joint_pos, joint_vel, command)
        if self.head.engaged:
            self.residual[:] = 0.0
            targets[self.index] = self.default + angles
        else:
            if released:
                self.residual = self.default + self.last - targets[self.index]
            else:
                max_delta = self.head.max_rate * dt
                self.residual -= np.clip(self.residual, -max_delta, max_delta)
            if self.residual.any():
                targets[self.index] += self.residual
        self.last = targets[self.index] - self.default
        return targets

    def _centered(self, joint_pos, joint_vel):
        # Unmasking early would show the policy a head position or velocity step.
        offset = np.abs(joint_pos[self.index] - self.default)
        return bool(offset.max() <= CENTERED_POS and np.abs(joint_vel[self.index]).max() <= CENTERED_VEL)
