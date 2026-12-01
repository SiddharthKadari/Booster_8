"""One UDP request per observation. The policy owns the request deadline."""
import math
import secrets
import socket
import struct
import time

PORT = 8765
WINDOW = 0.45
MAX_RATE_HZ = 10
REQUEST = struct.Struct("!4s16s")
REPLY = struct.Struct("!4s16sdd")
ASK = b"B8Q1"
ANSWER = b"B8A1"


def reply_to(request, decision):
    magic, nonce = REQUEST.unpack(request)
    if magic != ASK:
        raise ValueError("unrecognized poll")
    return REPLY.pack(ANSWER, nonce, decision.vx, decision.yaw)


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

    def close(self):
        self.sock.close()

    def update(self, commands):
        now = self.clock()
        if self.pending is not None and now - self.sent >= WINDOW:
            self.pending = None
            commands.stop()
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
            magic, nonce, vx, yaw = REPLY.unpack(packet)
            if magic != ANSWER or nonce != self.pending:
                continue
            self.pending = None
            if not (0 <= vx <= 0.20 and abs(yaw) <= 0.30) or (vx == 0 and yaw == 0):
                commands.stop()
            else:
                commands.set(vx, 0.0, yaw)
        if self.pending is None and now - self.sent >= 1 / MAX_RATE_HZ:
            self.pending = secrets.token_bytes(16)
            self.sent = now
            try:
                self.sock.sendto(REQUEST.pack(ASK, self.pending), self.peer)
            except OSError:
                commands.stop()
