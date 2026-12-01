"""One UDP request per observation. The policy owns the request deadline.

The poll carries the measured head and body angles and their age, and a session
id that changes when the policy (re)starts. The reply carries the velocity and
the target head angles. Angles are radians, positive to the left (pitch: down).
"""
import math
import secrets
import socket
import struct
import time
from typing import NamedTuple

PORT = 8765
WINDOW = 0.45
MAX_RATE_HZ = 10
REQUEST = struct.Struct("!4s16s8sdddd")  # magic, nonce, session, Readings
REPLY = struct.Struct("!4s16sdddd")  # magic, nonce, vx, yaw, target head yaw, target head pitch
ASK = b"B8Q2"  # version 1 had no head or body angles
ANSWER = b"B8A2"

VX_MAX = 0.20
YAW_MAX_WALKING = 0.30
YAW_MAX_STANDING = 0.60  # search turns
HEAD_YAW_MAX = 0.8


class Readings(NamedTuple):
    measured_head_yaw: float  # from the default pose, like the head targets
    measured_head_pitch: float
    measured_body_yaw: float
    age: float  # seconds since the raw readings last changed; inf if they have not been seen to change


class Poll(NamedTuple):
    nonce: bytes
    session: bytes
    readings: Readings


def parse_poll(request):
    magic, nonce, session, *readings = REQUEST.unpack(request)
    if magic != ASK:
        raise ValueError("unrecognized poll")
    return Poll(nonce, session, Readings(*readings))


def reply_to(request, decision, target_head_yaw=0.0, target_head_pitch=0.0):
    return REPLY.pack(ANSWER, parse_poll(request).nonce, decision.vx, decision.yaw,
                      target_head_yaw, target_head_pitch)


def yaw_from_quat(quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class ReadingAge:
    """Age of the raw readings. booster_deploy keeps the last ones, untimed, when /low_state stops."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.reset()

    def reset(self):
        self.last = None
        self.changed = -math.inf

    def update(self, *arrays):
        """Call once per policy tick with every raw reading; returns the age in seconds."""
        now = self.clock()
        raw = [a.tobytes() for a in arrays]  # bytes, so a frozen NaN counts as unchanged
        if self.last is not None and raw != self.last:
            self.changed = now
        self.last = raw
        return now - self.changed


class PolicyLink:
    def __init__(self, laptop, port=PORT, clock=time.monotonic):
        self.peer = (socket.gethostbyname(laptop), port)
        self.clock = clock
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", 0))  # Let Windows assign a local UDP port.
        self.sock.setblocking(False)
        self.reset()

    def reset(self):
        self.pending = None
        self.sent = -math.inf
        self.session = secrets.token_bytes(8)  # in every poll, so a lost one cannot hide the restart
        self.target_head = (0.0, 0.0)  # from the last reply

    def close(self):
        self.sock.close()

    def update(self, commands, head, readings):
        """Once per policy tick. Commands and head are the policy's inputs, readings the current ones."""
        now = self.clock()
        if self.pending is not None and now - self.sent >= WINDOW:
            self.pending = None
            commands.stop()  # not the head: one slow frame would interrupt a look, and it has its own timeout
        # Bound the work done on a policy tick. Malformed or unrequested data cannot refresh a command.
        for _ in range(8):
            try:
                packet, addr = self.sock.recvfrom(256)
            except BlockingIOError:
                break
            except OSError:
                self.pending = None
                commands.stop()
                break
            if addr != self.peer or len(packet) != REPLY.size or self.pending is None:
                continue
            magic, nonce, vx, yaw, target_head_yaw, target_head_pitch = REPLY.unpack(packet)
            if magic != ANSWER or nonce != self.pending:
                continue
            self.pending = None
            # NaN fails every comparison.
            if not (0 <= vx <= VX_MAX and abs(yaw) <= (YAW_MAX_WALKING if vx > 0 else YAW_MAX_STANDING)
                    and abs(target_head_yaw) <= HEAD_YAW_MAX
                    and head.pitch_min <= target_head_pitch <= head.pitch_max):
                commands.stop()
                head.stop()
                self.target_head = (0.0, 0.0)
                continue
            if vx == 0 and yaw == 0:
                commands.stop()
            else:
                commands.set(vx, 0.0, yaw)
            head.set(target_head_yaw, target_head_pitch)
            self.target_head = (target_head_yaw, target_head_pitch)
        if self.pending is None and now - self.sent >= 1 / MAX_RATE_HZ:
            self.pending = secrets.token_bytes(16)
            self.sent = now
            try:
                self.sock.sendto(REQUEST.pack(ASK, self.pending, self.session, *readings), self.peer)
            except OSError:
                commands.stop()
