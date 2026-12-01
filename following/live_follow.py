"""Perception and decision side of K1 live following. Use with the team's /stream.mjpg endpoint.

Runs on the robot next to the camera relay and the policy. The search
(booster8_perception/search.py) decides who to follow and when to look around,
and Follower how to walk while it tracks someone. See LIVE.md.
"""
import argparse
from email.parser import BytesHeaderParser
from http.client import HTTPException
import math
import socket
import sys
import threading
import time
from pathlib import Path
from urllib.request import urlopen

from follower import Decision, Follower

# Import only the wire format. The adjacent task package initializer requires booster_deploy.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "booster8_live_follow"))
from protocol import ASK, PORT, REQUEST, WINDOW, parse_poll, reply_to

# Found in the copied repo, without installing it.
sys.path.insert(0, str(HERE.parent / "perception"))
from booster8_perception.search import Frame, PersonSearch, State


def next_relay_jpeg(url, timeout=WINDOW):
    # The first part can be cached. The team's relay waits for a higher frame sequence
    # before writing its second part. Opening after the poll also avoids a buffered backlog.
    with urlopen(url, timeout=timeout) as stream:
        if stream.headers.get_param("boundary") != "b8frame":
            raise ValueError("expected Booster_8 /stream.mjpg")
        for _ in range(2):
            if stream.readline(128).strip() != b"--b8frame":
                raise ValueError("missing b8frame boundary")
            header = bytearray()
            while len(header) < 1024:
                line = stream.readline(256)
                if line == b"\r\n":
                    break
                if not line:
                    raise ValueError("incomplete relay header")
                header.extend(line)
            else:
                raise ValueError("oversized relay header")
            length = int(BytesHeaderParser().parsebytes(header)["Content-Length"])
            if not 0 < length <= 4_000_000:
                raise ValueError("invalid JPEG size")
            data = stream.read(length)
            if len(data) != length or stream.read(2) != b"\r\n":
                raise ValueError("incomplete relay frame")
        return data


def next_poll(sock, policy_ip):
    # Drop superseded requests if inference took longer than a poll interval.
    packet, addr = sock.recvfrom(256)
    latest = None
    sock.setblocking(False)
    try:
        for count in range(32):
            if addr[0] == policy_ip and len(packet) == REQUEST.size and packet[:4] == ASK:
                latest = packet, addr
            if count == 31:
                break
            try:
                packet, addr = sock.recvfrom(256)
            except BlockingIOError:
                break
    finally:
        sock.setblocking(True)
    return latest


class Brain:
    """One PersonSearch step, and one Follower step while it tracks, per poll."""

    def __init__(self, follower, fx, cx=None, clock=time.monotonic):
        self.follower, self.fx, self.cx = follower, fx, cx
        self.search = PersonSearch()
        self.clock = clock
        self.session = None
        self.sent_yaw = 0.0
        self.out = None
        self.reported = None

    def reset(self):
        """Operator call: start the search over. Keeps the head command."""
        self.search.reset()
        self.sent_yaw = 0.0

    def answer(self, packet, received, observe):
        """(reply, decision) for a poll received at this time. observe() returns (tracks, width, height)."""
        frame, height = None, 0
        try:
            tracks, width, height = observe()
            frame = Frame(received, tracks, width, self.fx, self.cx)  # fetched after the poll, so no older than this
        except (OSError, ValueError, HTTPException) as exc:
            print(f"Camera unavailable: {exc}", file=sys.stderr)
        def follow():
            return self.follower.update(frame.detections, frame.width, height)

        return self.answer_frame(packet, received, frame, follow)

    def answer_frame(self, packet, received, frame, follow):
        """Answer from a frame timestamped at acquisition, in the same clock as received."""
        poll = parse_poll(packet)
        if poll.session != self.session:
            self.session = poll.session
            self.search = PersonSearch(self.search.settings)
            self.sent_yaw = 0.0
            print("Policy (re)started: the search starts over.", flush=True)
        measured = poll.readings
        read_at = received - measured.age
        if not measured.age <= self.search.settings.stale_s:
            measured = measured._replace(measured_head_yaw=math.nan, measured_head_pitch=math.nan)
        out = self.out = self.search.step(
            self.clock(), frame=frame, head_yaw=measured.measured_head_yaw, head_pitch=measured.measured_head_pitch,
            joint_time=read_at, body_yaw=measured.measured_body_yaw, body_time=read_at,
            track_yaw_rate=self.sent_yaw)
        if out.state is not State.TRACK:
            decision = Decision(out.state.value, out.target_id, vx=0.0, yaw=out.yaw_rate)
        elif out.stale:
            decision = Decision("stale_observation", out.target_id)
        elif frame is None:
            decision = Decision("camera_error", out.target_id)
        else:
            self.follower.target_id = out.target_id
            decision = follow()
        self.sent_yaw = decision.yaw
        return reply_to(packet, decision, out.head_yaw, out.head_pitch), decision

    def report(self, decision):
        """Print every decision while following, and otherwise only changes."""
        previous, self.reported = self.reported, (self.out.state, self.out.stale)
        if self.out.state is State.TRACK or self.reported != previous:
            stale = " (stale camera or robot readings: holding still)" if self.out.stale else ""
            distance = "" if decision.range_est_m is None else f" range={decision.range_est_m:.2f}m"
            print(f"ID {decision.target_id} {decision.state}{distance}: vx={decision.vx:+.3f}, yaw={decision.yaw:+.3f}{stale}",
                  flush=True)
        if self.out.state is State.GIVE_UP and (previous is None or previous[0] is not State.GIVE_UP):
            print("The search gave up. Type r and press Enter here to start over.", flush=True)


def watch_operator(lines, requested):
    """Set `requested` for every line that says r, until the end of the input."""
    try:
        for line in lines:
            if line.strip().lower() == "r":
                requested.set()
    except OSError:
        pass  # the terminal went away


def start_operator_input(requested):
    try:
        # Not sys.stdin: a thread blocked on it can abort the interpreter at exit.
        lines = open(0, errors="replace", closefd=False)
    except OSError:
        return  # no terminal
    threading.Thread(target=watch_operator, args=(lines, requested), daemon=True).start()


def positive(text):
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be positive and finite")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8080/stream.mjpg",
                        help="head camera relay URL ending in /stream.mjpg (default %(default)s)")
    parser.add_argument("--policy-ip", default="127.0.0.1",
                        help="source IPv4 address of the policy host (default %(default)s)")
    parser.add_argument("--bind", default="127.0.0.1", help="IPv4 address to listen on (default %(default)s)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--goal-m", required=True, type=positive, help="desired following distance in meters")
    parser.add_argument("--fx", required=True, type=positive,
                        help="camera focal length in pixels at the streamed image width (see LIVE.md)")
    parser.add_argument("--cx", type=positive,
                        help="camera center column in pixels at the streamed image width (default: the middle)")
    args = parser.parse_args(argv)

    from booster8_perception import Detector, Tracker, TRACK_CONF
    import cv2
    import numpy as np

    policy_ip = socket.gethostbyname(args.policy_ip)
    detector = Detector(args.model, conf=TRACK_CONF, classes=["person"], device=args.device)
    tracker = Tracker()
    follower = Follower(goal_m=args.goal_m)

    def observe():
        jpeg = next_relay_jpeg(args.url)
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("could not decode relay frame")
        detections = detector.detect(frame)
        return tracker.update(detections, frame), frame.shape[1], frame.shape[0]

    print("Waiting for one tracked person with a valid perception distance_m ...", flush=True)
    while True:
        ready = follower.update(*observe())
        if ready.range_est_m is not None:
            break
    input(f"Perception ready: ID {ready.target_id} at {ready.range_est_m:.2f} m. "
          "Press Enter to start the person search. ")
    brain = Brain(follower, args.fx, args.cx)
    reset_requested = threading.Event()
    start_operator_input(reset_requested)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((args.bind, args.port))
        print(f"Listening on {sock.getsockname()} for policy {policy_ip}. Type r and Enter to start the search over.",
              flush=True)
        while True:
            poll = next_poll(sock, policy_ip)
            if poll is None:
                continue
            received = time.monotonic()
            packet, addr = poll
            if reset_requested.is_set():
                reset_requested.clear()
                brain.reset()
                print("Operator reset: the search starts over.", flush=True)
            reply, decision = brain.answer(packet, received, observe)
            sock.sendto(reply, addr)
            brain.report(decision)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
