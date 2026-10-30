"""Head-camera relay tests: fake frames, localhost server; no robot, boosteros or rclpy."""
import importlib.util
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

_spec = importlib.util.spec_from_file_location("head_cam_relay", Path(__file__).parents[1] / "robot" / "head_cam_relay.py")
relay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(relay)


def red_rgb(h=480, w=1280):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[..., 0] = 255  # R in RGB order
    return frame


def decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def test_encode_downscales_keeping_aspect_and_converts_rgb():
    img = decode(relay.encode_jpeg(red_rgb(720, 1280), rgb=True, width=640, height=480, quality=90))
    assert img.shape == (360, 640, 3)
    b, g, r = img[180, 320]
    assert r > 200 and b < 50 and g < 50


def test_encode_never_upscales_and_keeps_bgr():
    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # blue in BGR order
    img = decode(relay.encode_jpeg(bgr, rgb=False, width=640, height=480, quality=90))
    assert img.shape == (100, 120, 3) and img[50, 60, 0] > 200 and img[50, 60, 2] < 50


def test_sink_rate_limits_and_swap_rb():
    latest = relay.LatestFrame()
    sink = relay.FrameSink(latest, fps=1.0, swap_rb=True)
    assert sink.push(red_rgb(), rgb=True)
    assert not sink.push(red_rgb(), rgb=True)  # within 1 s of the last frame: dropped
    seq, jpeg = latest.get(0, timeout=0)
    assert seq == 1
    b, g, r = decode(jpeg)[100, 100]
    assert b > 200 and r < 50  # swapped


def test_latest_frame_keeps_only_newest():
    latest = relay.LatestFrame()
    for i in range(3):
        latest.put(bytes([i]))
    assert latest.get(0, timeout=0) == (3, b"\x02")
    assert latest.get(3, timeout=0.01) == (3, None)


def test_ros_image_to_array_handles_step_padding_and_encodings():
    h, w = 2, 3
    rgb = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    padded = np.zeros((h, w * 3 + 4), dtype=np.uint8)
    padded[:, : w * 3] = rgb.reshape(h, -1)
    msg = SimpleNamespace(encoding="rgb8", height=h, width=w, step=w * 3 + 4, data=padded.tobytes())
    frame, is_rgb = relay.ros_image_to_array(msg)
    assert is_rgb and np.array_equal(frame, rgb)
    mono = SimpleNamespace(encoding="mono8", height=h, width=w, step=w, data=bytes(range(h * w)))
    frame, is_rgb = relay.ros_image_to_array(mono)
    assert not is_rgb and frame.shape == (h, w, 3)
    with pytest.raises(ValueError):
        relay.ros_image_to_array(SimpleNamespace(encoding="16UC1", height=1, width=1, step=2, data=b"\0\0"))


def test_boosteros_polls_head_camera_and_backs_off_without_frames(monkeypatch):
    calls = []

    class FakeRobot:
        def get_image(self, camera_id, img_type):
            calls.append((camera_id, img_type))
            return red_rgb(48, 64) if len(calls) == 3 else None

    monkeypatch.setitem(sys.modules, "boosteros", SimpleNamespace(BoosterRobot=FakeRobot))
    latest, stop = relay.LatestFrame(), threading.Event()
    sink = relay.FrameSink(latest, fps=20.0)
    t = threading.Thread(target=relay.run_boosteros, args=("head", sink, stop), daemon=True)
    t.start()
    seq, jpeg = latest.get(0, timeout=5)
    time.sleep(0.3)
    stop.set()
    t.join(timeout=5)
    assert not t.is_alive()
    assert seq == 1 and decode(jpeg).shape == (48, 64, 3)
    assert set(calls) == {("head", "rgb")}
    assert len(calls) < 30  # None from get_image waits ~1/fps instead of spinning


@pytest.fixture
def server():
    latest = relay.LatestFrame()
    srv = relay.make_server(latest, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    stop = threading.Event()
    sink = relay.FrameSink(latest, fps=50.0)

    def feed():  # fake camera: frames whose pixel value counts up
        i = 0
        while not stop.is_set():
            sink.push(np.full((48, 64, 3), (i * 40) % 256, dtype=np.uint8))
            i += 1
            time.sleep(0.02)

    threading.Thread(target=feed, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    stop.set()
    srv.stopping = True
    srv.shutdown()
    srv.server_close()


def read_mjpeg_frames(resp, n):
    frames = []
    while len(frames) < n:
        line = resp.readline()
        assert line, "stream ended"
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":")[1])
            resp.readline()  # blank line after the part headers
            frames.append(resp.read(length))
    return frames


def test_stream_serves_mjpeg_and_survives_viewer_disconnect(server):
    for _ in range(2):  # second viewer connects after the first hung up
        with urllib.request.urlopen(server + "/stream.mjpg", timeout=5) as resp:
            assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
            frames = read_mjpeg_frames(resp, 3)
        assert all(decode(f).shape == (48, 64, 3) for f in frames)
        assert len(set(frames)) == 3  # each part is a new frame, not a repeat
    with urllib.request.urlopen(server + "/snapshot.jpg", timeout=5) as resp:
        assert resp.headers["Content-Type"] == "image/jpeg" and decode(resp.read()) is not None
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(server + "/nope", timeout=5)


def test_b8_detect_iter_frames_reads_relay_stream(server):
    from booster8_perception.cli import iter_frames

    try:
        it = iter_frames(server + "/stream.mjpg")
        name, frame, fps, is_stream = next(it)
    except RuntimeError as e:  # this OpenCV build can't open HTTP streams
        pytest.skip(str(e))
    it.close()
    assert name == "stream_000000" and is_stream and frame.shape == (48, 64, 3)



@pytest.fixture
def counting_server():
    """Relay fed ~100 frames/s; each frame's sequence number is drawn as 12 black/white squares."""
    latest = relay.LatestFrame()
    srv = relay.make_server(latest, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    stop, produced = threading.Event(), [0]
    noise = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)  # ~170 KB incompressible JPEGs

    def feed():
        while not stop.is_set():
            produced[0] += 1
            frame = noise.copy()
            frame[:16, :96] = np.repeat([255 * ((produced[0] >> b) & 1) for b in range(12)], 8)[None, :, None]
            latest.put(relay.encode_jpeg(frame, False, 640, 480, 70))
            time.sleep(0.01)

    threading.Thread(target=feed, daemon=True).start()
    yield srv.server_address[1], produced
    stop.set()
    srv.stopping = True
    srv.shutdown()
    srv.server_close()


def frame_seq(img):
    return sum(1 << b for b in range(12) if img[8, b * 8 + 4].mean() > 127)


def test_relay_skips_frames_for_a_viewer_on_a_slow_network(counting_server):
    port, produced = counting_server
    sock = socket.socket()
    sock.settimeout(5)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024)  # slow link: the receive window stays small
    sock.connect(("127.0.0.1", port))
    sock.sendall(b"GET /stream.mjpg HTTP/1.0\r\n\r\n")
    resp = sock.makefile("rb")
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            (jpeg,) = read_mjpeg_frames(resp, 1)
            behind = produced[0] - frame_seq(decode(jpeg))
            time.sleep(0.1)  # drains ~1 frame per 0.1 s against ~100 frames/s
    finally:
        resp.close()
        sock.close()
    assert behind < 30, f"last frame read was {behind} frames (~{behind / 100:.1f} s) behind the newest"


def test_b8_detect_slow_consumer_gets_recent_stream_frames(counting_server):
    from booster8_perception.cli import iter_frames

    port, produced = counting_server
    it = iter_frames(f"http://127.0.0.1:{port}/stream.mjpg")
    try:
        try:
            next(it)
        except RuntimeError as e:  # this OpenCV build can't open HTTP streams
            pytest.skip(str(e))
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            time.sleep(0.1)  # slow detection: ~10 fps against ~100 fps
            _, frame, _, is_stream = next(it)
            behind = produced[0] - frame_seq(frame)
    finally:
        it.close()
    assert is_stream
    assert behind < 30, f"last frame read was {behind} frames (~{behind / 100:.1f} s) behind the newest"
