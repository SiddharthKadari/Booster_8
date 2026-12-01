"""Laptop side of K1 live following. Use with the team's /stream.mjpg endpoint."""
import argparse
from email.parser import BytesHeaderParser
import socket
import sys
from pathlib import Path
from urllib.request import urlopen

from follower import Decision, Follower

# Import only the wire format. The adjacent task package initializer requires booster_deploy.
sys.path.insert(0, str(Path(__file__).resolve().parent / "booster8_live_follow"))
from protocol import ASK, PORT, REQUEST, WINDOW, reply_to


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


def main():
    from booster8_perception import Detector, Tracker, TRACK_CONF
    import cv2
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="head camera relay URL ending in /stream.mjpg")
    parser.add_argument("--policy-ip", required=True, help="source IPv4 address of the policy host")
    parser.add_argument("--bind", default="127.0.0.1", help="laptop LAN IPv4 address for remote policy")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--target-id", type=int)
    parser.add_argument("--calibration-m", required=True, type=float)
    parser.add_argument("--goal-m", required=True, type=float)
    args = parser.parse_args()
    policy_ip = socket.gethostbyname(args.policy_ip)
    detector = Detector(args.model, conf=TRACK_CONF, classes=["person"], device=args.device)
    tracker = Tracker()
    follower = Follower(args.calibration_m, args.goal_m, args.target_id)

    def observe():
        jpeg = next_relay_jpeg(args.url)
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("could not decode relay frame")
        detections = detector.detect(frame)
        return tracker.update(detections, frame), frame.shape[1], frame.shape[0]

    # Calibrate before accepting any policy requests. The operator judges visibility.
    input(f"Stand fully in frame at {args.calibration_m:g} m, then press Enter to calibrate. ")
    while follower.reference_height is None:
        decision = follower.update(*observe())
        print(f"Calibration: {decision.state}", flush=True)
    input(f"Locked ID {follower.target_id}. Press Enter to start serving fresh observations. ")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((args.bind, args.port))
        print(f"Listening on {sock.getsockname()} for policy {policy_ip}", flush=True)
        while True:
            poll = next_poll(sock, policy_ip)
            if poll is None:
                continue
            packet, addr = poll
            try:
                decision = follower.update(*observe())
            except (OSError, ValueError) as exc:
                print(f"Camera unavailable: {exc}", file=sys.stderr)
                decision = Decision("camera_error", follower.target_id)
            sock.sendto(reply_to(packet, decision), addr)
            print(f"ID {decision.target_id} {decision.state}: vx={decision.vx:+.3f}, yaw={decision.yaw:+.3f}",
                  flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
