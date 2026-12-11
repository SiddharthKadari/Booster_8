"""Perception and decision side of K1 live following. Reads the head camera's ROS 2 topic.

Runs on the robot next to the policy. The search
(booster8_perception/search.py) decides who to follow and when to look around,
and Follower how to walk while it tracks someone. See LIVE.md.
"""
import argparse
import atexit
from http.client import HTTPException
import math
import socket
import sys
import threading
import time
from pathlib import Path

from follower import Decision, Follower

# Import only the wire format. The adjacent task package initializer requires booster_deploy.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "booster8_live_follow"))
from protocol import ASK, PORT, REQUEST, WINDOW, parse_poll, reply_to

# Found in the copied repo, without installing it.
sys.path.insert(0, str(HERE.parent / "perception"))
from booster8_perception.search import Frame, PersonSearch, State


class HeadCamera:
    """Newest sensor_msgs/Image of a ROS 2 topic, received in a background thread."""

    def __init__(self, topic):
        import rclpy  # lazy: the module has to import without ROS
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import QoSProfile, qos_profile_sensor_data as sensor
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image

        self.topic = topic
        self.arrived = threading.Condition()
        self.sequence, self.msg = 0, None
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl-C stays with the main program
        node = rclpy.create_node("b8_live_follow")
        qos = QoSProfile(history=sensor.history, depth=1, reliability=sensor.reliability, durability=sensor.durability)
        node.create_subscription(Image, topic, self.store, qos)

        def spin():
            try:
                rclpy.spin(node)
            except ExternalShutdownException:
                pass

        thread = threading.Thread(target=spin, daemon=True)
        thread.start()

        def close():
            rclpy.try_shutdown()
            thread.join(1)
        atexit.register(close)

    def store(self, msg):
        with self.arrived:
            self.msg = msg
            self.sequence += 1
            self.arrived.notify_all()

    def next_image(self, timeout=WINDOW):
        """A message that arrives after this call, never a stored one."""
        with self.arrived:
            before = self.sequence
            if not self.arrived.wait_for(lambda: self.sequence > before, timeout):
                raise TimeoutError(f"no new image on {self.topic} within {timeout} s")
            return self.msg


def image_to_bgr(msg):
    """sensor_msgs/Image -> HxWx3 BGR array, without cv_bridge."""
    import cv2
    import numpy as np

    height, width, encoding = msg.height, msg.width, msg.encoding.lower()
    if encoding not in ("nv12", "bgr8", "rgb8"):
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if encoding == "nv12":  # full-res Y plane, then a half-height interleaved UV plane
        if not height or not width or height % 2 or width % 2 or msg.step < width:
            raise ValueError(f"invalid nv12 image: {width}x{height}, step {msg.step}")
        yuv = data.reshape(height * 3 // 2, msg.step)[:, :width]
        return cv2.cvtColor(np.ascontiguousarray(yuv), cv2.COLOR_YUV2BGR_NV12)
    pixels = data.reshape(height, msg.step)[:, :width * 3].reshape(height, width, 3)
    return np.ascontiguousarray(pixels[:, :, ::-1] if encoding == "rgb8" else pixels)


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
    parser.add_argument("--topic", default="/boostercamera/head/rgb",
                        help="head camera sensor_msgs/Image topic (default %(default)s)")
    parser.add_argument("--policy-ip", default="127.0.0.1",
                        help="source IPv4 address of the policy host (default %(default)s)")
    parser.add_argument("--bind", default="127.0.0.1", help="IPv4 address to listen on (default %(default)s)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--goal-m", required=True, type=positive, help="desired following distance in meters")
    parser.add_argument("--fx", required=True, type=positive,
                        help="camera focal length in pixels, camera_info k[0] (see LIVE.md)")
    parser.add_argument("--cx", type=positive,
                        help="camera center column in pixels, camera_info k[2] (default: the middle)")
    parser.add_argument("--controller", choices=["keyboard"],
                        help="follow only whom the operator confirms, with a pad emulated by this terminal's "
                             "keys (see CONTROLLER.md); default: follow anyone, as before")
    parser.add_argument("--bindings", default="",
                        help='controller bindings to change, e.g. "STOP=BACK,RS; CANCEL=DPAD_LEFT" (CONTROLLER.md)')
    args = parser.parse_args(argv)
    if args.controller:
        from controller_input import ControllerInput, XBOX, check_bindings, parse_bindings
        try:
            bindings = parse_bindings(args.bindings)
            check_bindings(bindings, XBOX)  # the keyboard has every position an Xbox-layout pad has
        except ValueError as exc:
            parser.error(str(exc))
        if not 1.0 <= args.goal_m <= 3.0:
            parser.error("--goal-m must be within 1.0 .. 3.0 m with --controller (the console adjusts it there)")

    from booster8_perception import Detector, Tracker, TRACK_CONF

    policy_ip = socket.gethostbyname(args.policy_ip)
    detector = Detector(args.model, conf=TRACK_CONF, classes=["person"], device=args.device)
    tracker = Tracker()
    follower = Follower(goal_m=args.goal_m)

    camera = HeadCamera(args.topic)
    try:
        camera.next_image(timeout=10.0)  # ROS discovery
    except TimeoutError as exc:
        sys.exit(f"Camera not found: {exc}. Is the topic right, and publishing?")

    def observe():
        frame = image_to_bgr(camera.next_image())
        detections = detector.detect(frame)
        return tracker.update(detections, frame), frame.shape[1], frame.shape[0]

    reset_requested = threading.Event()
    if args.controller:
        from keyboard_controller import KeyboardController, help_text
        from operator_console import ControllerBrain
        controller = ControllerInput(bindings)
        input("Camera ready. The robot stands until you choose and confirm a person. Press Enter to start. ")
        brain = ControllerBrain(follower, args.fx, args.cx, controller=controller)
        print("Controller keys:\n" + help_text(bindings), flush=True)
        KeyboardController(controller).start(threading.Event())
    else:
        print("Waiting for one tracked person with a valid perception distance_m ...", flush=True)
        while True:
            ready = follower.update(*observe())
            if ready.range_est_m is not None:
                break
        input(f"Perception ready: ID {ready.target_id} at {ready.range_est_m:.2f} m. "
              "Press Enter to start the person search. ")
        brain = Brain(follower, args.fx, args.cx)
        start_operator_input(reset_requested)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((args.bind, args.port))
        hint = "" if args.controller else " Type r and Enter to start the search over."
        print(f"Listening on {sock.getsockname()} for policy {policy_ip}.{hint}", flush=True)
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
