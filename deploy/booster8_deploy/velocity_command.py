"""Dynamic velocity commands for the Booster_8 K1 walking policy.
Main functions:
    reset()  - Clear previous commands and state.
    clamp()  - Limit velocity to the allowed range.
    set()    - Store a new target velocity.
    stop()   - Request a gradual stop.
    step()   - Return the processed velocity for the ONNX policy.

Simulation helpers:
    parse_script()      - Parse timed commands.
    scripted_command()  - Get the command at a given time.
    ScriptedProvider    - Simulate velocity updates at 10 Hz.

Usage:
    commands = VelocityCommandInput(**DEFAULT_LIMITS)
    commands.set(0.3, 0.0, 0.2)  # vx, vy (m/s), yaw_rate (rad/s)
    command = commands.step(policy_dt)
    commands.stop()

Safety:
    - Velocity limits, acceleration smoothing, and default 0.5 s timeout.
    - Invalid inputs are rejected and trigger a controlled stop.
    - stop() is not an emergency stop.

This interface is thread-safe but works only within one process.
External perception controllers need a communication layer.
See deploy/README.md for details.
"""
import math
import threading
import time

import numpy as np

# Defaults shared by the booster8_dynamic_velocity task and `./b8 sim --script`, so both
# run the same command path. Limits for following a person: well inside the training command
# ranges (docs/MDP.md: x [-1, 1.2] m/s, y and yaw [-1, 1] even at the first curriculum stage).
DEFAULT_LIMITS = dict(vx_forward_max=0.5, vx_backward_max=0.2, vy_max=0.2, yaw_rate_max=0.6)
DEFAULT_TIMEOUT_S = 0.5
DEFAULT_MAX_LIN_ACCEL = 1.0  # m/s^2
DEFAULT_MAX_YAW_ACCEL = 2.0  # rad/s^2
SCRIPT_RATE_HZ = 10.0
WAITING, ACTIVE, TIMEOUT, STOPPED = "waiting", "active", "timeout", "stopped"


class VelocityCommandInput:
    def __init__(self, vx_forward_max, vx_backward_max, vy_max, yaw_rate_max,
                 timeout_s=DEFAULT_TIMEOUT_S, max_lin_accel=DEFAULT_MAX_LIN_ACCEL,
                 max_yaw_accel=DEFAULT_MAX_YAW_ACCEL, clock=time.monotonic):
        limits = (vx_forward_max, vx_backward_max, vy_max, yaw_rate_max, timeout_s, max_lin_accel, max_yaw_accel)
        if not all(math.isfinite(v) and v >= 0 for v in limits) or timeout_s == 0:
            raise ValueError(f"limits, timeout and accelerations must be finite and >= 0 (timeout > 0): {limits}")
        self.vx_forward_max, self.vx_backward_max = vx_forward_max, vx_backward_max
        self.vy_max, self.yaw_rate_max = vy_max, yaw_rate_max
        self.timeout_s = timeout_s
        self.max_accel = np.array([max_lin_accel, max_lin_accel, max_yaw_accel], dtype=np.float32)
        self.clock = clock
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """Forget the last command and output zero (call when the policy (re)starts)."""
        with self._lock:
            self._target = np.zeros(3, dtype=np.float32)
            self._stamp = None
            self._stopped = False
        self.target = np.zeros(3, dtype=np.float32)  # what step() is ramping toward (zero unless ACTIVE)
        self.command = np.zeros(3, dtype=np.float32)
        self.status = WAITING

    def clamp(self, vx, vy, yaw_rate):
        return np.array([min(max(vx, -self.vx_backward_max), self.vx_forward_max),
                         min(max(vy, -self.vy_max), self.vy_max),
                         min(max(yaw_rate, -self.yaw_rate_max), self.yaw_rate_max)], dtype=np.float32)

    def set(self, vx, vy=0.0, yaw_rate=0.0):
        """New body-frame command (vx forward, vy left, yaw_rate counter-clockwise). Returns it clamped."""
        try:
            values = [float(v) for v in (vx, vy, yaw_rate)]
        except (TypeError, ValueError):
            values = None
        if values is None or not all(math.isfinite(v) for v in values):
            self.stop()
            raise ValueError(f"invalid velocity command {(vx, vy, yaw_rate)!r}; stopping")
        target = self.clamp(*values)
        with self._lock:
            self._target, self._stamp, self._stopped = target, self.clock(), False
        return target.copy()

    def stop(self):
        """Command zero until the next set()."""
        with self._lock:
            self._target = np.zeros(3, dtype=np.float32)
            self._stamp, self._stopped = self.clock(), True

    def step(self, dt):
        """Advance by one policy step of dt seconds; returns the (vx, vy, yaw_rate) to feed the policy."""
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
        self.target = target
        max_delta = self.max_accel * dt
        self.command = (self.command + np.clip(target - self.command, -max_delta, max_delta)).astype(np.float32)
        return self.command.copy()


def parse_script(text, names=("vx", "vy", "yaw_rate")):
    """"2:0,0,0; 4:0.3,0,0; 3:-" -> [(2.0, (0, 0, 0)), (4.0, (0.3, 0, 0)), (3.0, None)].

    Each segment is "<seconds>:<vx>,<vy>,<yaw_rate>"; "-" means the provider sends nothing
    (to exercise the timeout). names: the values of one command (head scripts have two).
    """
    segments = []
    example = ",".join(f"<{name}>" for name in names)
    for part in filter(None, (p.strip() for p in text.split(";"))):
        try:
            seconds, values = part.split(":")
            seconds = float(seconds)
            command = None if values.strip() == "-" else tuple(float(v) for v in values.split(","))
            if not (math.isfinite(seconds) and seconds > 0) or (command is not None and len(command) != len(names)):
                raise ValueError
        except ValueError:
            raise ValueError(
                f"bad script segment {part!r}; expected '<seconds>:{example}' or '<seconds>:-'") from None
        segments.append((seconds, command))
    if not segments:
        raise ValueError("empty command script")
    return segments


def scripted_command(t, segments):
    """Command the simulated provider sends at time t: a tuple of values, or None (send nothing, also after the end)."""
    for seconds, command in segments:
        if t < seconds:
            return command
        t -= seconds
    return None


class ScriptedProvider:
    """Simulated follow controller: calls commands.set() from a parse_script() timeline at rate_hz.

    Driven by policy-step time, so `./b8 sim --script` and the booster8_dynamic_velocity
    task send the same commands at the same rate. `commands` may be any input whose set()
    takes one segment's values (`./b8 sim --head-script` passes a HeadCommandInput).
    """

    def __init__(self, segments, policy_dt, rate_hz=SCRIPT_RATE_HZ):
        self.segments = segments
        self.policy_dt = policy_dt
        self.every = max(1, round(1.0 / (rate_hz * policy_dt)))  # policy steps between set() calls

    def update(self, t, commands):
        """Call once per policy step at t seconds; returns what was sent (None if nothing this step)."""
        if round(t / self.policy_dt) % self.every:
            return None
        sent = scripted_command(t, self.segments)
        if sent is not None:
            commands.set(*sent)
        return sent
