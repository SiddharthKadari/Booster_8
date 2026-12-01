"""Run beside the unmodified K1 tracker and consume its /team8/objects JSON lists."""
import argparse
from dataclasses import dataclass
import json
import math
import socket
import threading
import time

from live_follow import Brain, Decision, Follower, PORT, next_poll, positive, reply_to, start_operator_input


@dataclass(frozen=True)
class Person:
    track_id: int
    confidence: float
    offset: float           # normalized horizontal displacement, positive right
    bearing: float          # optical bearing, radians positive left
    distance_m: float | None
    class_name = "person"


@dataclass(frozen=True)
class ObjectsFrame:
    time: float
    detections: tuple
    head_yaw = None
    body_yaw = None

    def valid(self):
        return math.isfinite(self.time)  # decode_objects validates each detection

    def camera_bearing(self, person):
        return person.bearing

    def follow(self, follower):
        target_id = follower.target_id
        if target_id is None:
            if len(self.detections) != 1:
                return Decision("await_single_person")
            target_id = self.detections[0].track_id
        for person in self.detections:
            if person.track_id == target_id:
                return follower.from_measurement(target_id, person.offset, person.distance_m)
        return Decision("target_missing", target_id)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def decode_objects(data, stamp, width, fx, cx, theta_per_pixel, meters_per_unit):
    objects = json.loads(data)
    if not isinstance(objects, list):
        raise ValueError("expected a JSON list on /team8/objects")
    tracks = []
    for obj in objects:
        if obj["class"] != "person":
            continue
        identity, confidence, theta, proximity = (obj[k] for k in ("id", "conf", "theta", "proximity"))
        if type(identity) is not int or not number(confidence) or not 0 <= confidence <= 1 or not number(theta):
            raise ValueError("invalid person ID, confidence or theta")
        dx = theta / theta_per_pixel  # teammate publishes native-camera pixels times THETA_PER_PIXEL
        offset = dx / (width / 2)
        if abs(offset) > 1:
            raise ValueError("person center outside native image; check width and theta scale")
        bearing = math.atan2(cx - (width / 2 + dx), fx)
        distance = proximity * meters_per_unit if number(proximity) and proximity > 0 else None
        tracks.append(Person(identity, confidence, offset, bearing, distance))
    return ObjectsFrame(stamp, tuple(tracks))


def fresh(frame, now, max_age):
    return frame is not None and 0 <= now - frame.time <= max_age


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal-m", required=True, type=positive)
    parser.add_argument("--proximity-unit", required=True, choices=("m", "mm"),
                        help="units of the published proximity after perception calibration")
    parser.add_argument("--camera-width", required=True, type=positive, help="native RGB camera width in pixels")
    parser.add_argument("--fx", required=True, type=positive, help="native RGB focal length in pixels")
    parser.add_argument("--cx", type=positive, help="native RGB principal point (default: width/2)")
    parser.add_argument("--theta-per-pixel", default=1.0, type=float,
                        help="signed THETA_PER_PIXEL used by the running tracker (branch default: 1.0)")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    if not math.isfinite(args.theta_per_pixel) or args.theta_per_pixel == 0:
        parser.error("--theta-per-pixel must be finite and nonzero")
    cx = args.cx if args.cx is not None else args.camera_width / 2
    meters_per_unit = 0.001 if args.proximity_unit == "mm" else 1.0

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = rclpy.create_node("team8_objects_follower")
    brain = Brain(Follower(goal_m=args.goal_m), args.fx, cx)
    frame = None

    updated = threading.Event()

    def receive(message):
        nonlocal frame
        try:
            stamp = time.monotonic()  # the publisher carries no camera timestamps
            frame = decode_objects(message.data, stamp, args.camera_width, args.fx, cx,
                                   args.theta_per_pixel, meters_per_unit)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            frame = None
            node.get_logger().warning(f"Invalid /team8/objects message: {exc}")

        updated.set()

    node.create_subscription(String, "/team8/objects", receive, 1)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    worker = threading.Thread(target=executor.spin, daemon=True)
    worker.start()
    try:
        print("Waiting for one person with a valid /team8/objects proximity ...", flush=True)
        while rclpy.ok():
            updated.wait(0.1)
            updated.clear()
            snapshot = frame
            if fresh(snapshot, time.monotonic(), brain.search.settings.stale_s):
                ready = snapshot.follow(brain.follower)
                if ready.range_est_m is not None:
                    break
        else:
            return
        input(f"ID {ready.target_id}, range {ready.range_est_m:.2f} m. Press Enter to enable replies. ")
        requested = threading.Event()
        start_operator_input(requested)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("127.0.0.1", args.port))
            print(f"Listening on {sock.getsockname()}. Type r and Enter to reset search.", flush=True)
            unavailable = False
            while rclpy.ok():
                sock.settimeout(0.1)
                try:
                    poll = next_poll(sock, "127.0.0.1")
                except socket.timeout:
                    poll = None
                received = time.monotonic()
                if poll is None:
                    continue
                if requested.is_set():
                    requested.clear()
                    brain.reset()
                packet, addr = poll
                snapshot = frame
                if fresh(snapshot, time.monotonic(), brain.search.settings.stale_s):
                    unavailable = False
                    reply, decision = brain.answer_frame(packet, received, snapshot,
                                                         lambda: snapshot.follow(brain.follower))
                    brain.report(decision)
                else:
                    if not unavailable:
                        brain.reset()
                        brain.reported = None
                        print("Objects unavailable or stale: holding still.", flush=True)
                        unavailable = True
                    reply = reply_to(packet, Decision("objects_unavailable"))
                sock.sendto(reply, addr)
    finally:
        executor.shutdown()
        worker.join()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
