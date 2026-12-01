"""Hardware-free tests of the real wire protocol and the team's command input."""
import http.server
from pathlib import Path
import socket
import sys
import threading
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "following"), str(ROOT / "deploy/booster8_deploy")]
from live_follow import next_poll, next_relay_jpeg
from protocol import PolicyLink, Readings, REPLY, ANSWER, WINDOW, parse_poll, reply_to
from follower import Follower, Decision
from head_command import HeadCommandInput
from velocity_command import DEFAULT_LIMITS, VelocityCommandInput


def person(h):
    return SimpleNamespace(class_name="person", track_id=1, xyxy=(220, 240-h/2, 420, 240+h/2))


class LiveBridgeTest(unittest.TestCase):
    def setUp(self):
        self.t = 0.
        self.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(self.sender.close)
        self.sender.bind(("127.0.0.1", 0))
        self.link = PolicyLink("127.0.0.1", self.sender.getsockname()[1], clock=lambda: self.t)
        self.addCleanup(self.link.close)
        self.cmd = VelocityCommandInput(**DEFAULT_LIMITS, clock=lambda: self.t)
        self.head = HeadCommandInput(clock=lambda: self.t)
        self.follow = Follower()
        self.follow.update([person(300)], 640, 480)

    def tick(self):
        self.link.update(self.cmd, self.head, Readings(0., 0., 0., 0.))
        return self.cmd.step(.02)

    def poll(self):
        self.tick()
        self.sender.settimeout(1)
        return next_poll(self.sender, "127.0.0.1")

    def test_live_follow_loss_and_silence(self):
        for t, tracks, expected in [(0, [person(180)], "active"), (.12, [], "stopped"),
                                    (.24, [person(180)], "active")]:
            self.t = t
            request, addr = self.poll()
            self.sender.sendto(reply_to(request, self.follow.update(tracks, 640, 480)), addr)
            self.tick()
            self.assertEqual(self.cmd.status, expected)
            self.assertAlmostEqual(self.cmd.target[0], .2 if tracks else 0., places=5)
        for i in range(13, 60):
            self.t = i * .02
            out = self.tick()
        self.assertIn(self.cmd.status, ("stopped", "timeout"))
        self.assertEqual(list(out), [0, 0, 0])

    def test_late_duplicate_and_prior_session(self):
        old, addr = self.poll()
        move = Decision("approach", vx=.2)
        late = reply_to(old, move)
        self.t = WINDOW + .01
        self.sender.sendto(late, addr)
        self.tick()
        self.assertEqual(self.cmd.target[0], 0)
        new, addr = next_poll(self.sender, "127.0.0.1")
        self.sender.sendto(reply_to(new, Decision("target_missing")), addr)
        self.sender.sendto(reply_to(new, move), addr)
        self.tick()
        self.assertEqual(self.cmd.target[0], 0)
        self.link.reset()
        self.sender.sendto(late, addr)
        self.tick()
        self.assertEqual(self.cmd.target[0], 0)

    def test_wrong_peer_and_bad_command(self):
        request, addr = self.poll()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stranger:
            stranger.sendto(reply_to(request, Decision("approach", vx=.2)), addr)
        self.tick()
        self.assertEqual(self.cmd.status, "waiting")
        self.sender.sendto(REPLY.pack(ANSWER, parse_poll(request).nonce, float("nan"), .1, 0., 0.), addr)
        self.tick()
        self.assertEqual(self.cmd.status, "stopped")

    def test_first_cached_frame_skipped(self):
        class Camera(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=b8frame")
                self.end_headers()
                for jpeg in (b"cached", b"fresh"):
                    self.wfile.write(b"--b8frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            def log_message(self, *args):
                pass

        with http.server.HTTPServer(("127.0.0.1", 0), Camera) as server:
            thread = threading.Thread(target=server.handle_request, daemon=True)
            thread.start()
            try:
                self.assertEqual(next_relay_jpeg(f"http://127.0.0.1:{server.server_port}/stream.mjpg"), b"fresh")
            finally:
                thread.join(timeout=2)
