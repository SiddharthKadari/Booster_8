#!/usr/bin/env python3
"""Serve the robot's head camera as an MJPEG stream over HTTP (runs ON the robot).

    python3 head_cam_relay.py --source boosteros                 # Booster SDK, camera "head"
    python3 head_cam_relay.py --source ros2 --topic /boostercamera/head/rgb
    python3 head_cam_relay.py --source 0                         # off-robot test: webcam 0 or a video file

Then on the laptop:  b8-detect http://<robot-ip>:8080/stream.mjpg --show
Endpoints: /stream.mjpg (multipart/x-mixed-replace), /snapshot.jpg, / (index).

Frames are downscaled to fit --width x --height (aspect kept, never upscaled),
JPEG-encoded at most --fps times a second, and only the newest frame is kept, so
a viewer on a slow network skips frames instead of building up lag (b8-detect
also keeps only the newest frame it has received). Needs OpenCV + numpy, plus
`boosteros` or `rclpy` only for the source you pick (imported lazily).

Read-only: it only reads images. It never calls a motion, mode, joint or
velocity API and creates at most one BoosterRobot, so it can run alongside
booster_deploy and the walking policy.
"""
import argparse
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

BOUNDARY = "b8frame"
STREAM_SNDBUF = 64 * 1024  # bytes; about two 640x480 JPEGs


class LatestFrame:
    """Holds only the newest JPEG; viewers wait for a sequence number newer than theirs."""

    def __init__(self):
        self._cond = threading.Condition()
        self._jpeg, self._seq = None, 0

    def put(self, jpeg):
        with self._cond:
            self._jpeg, self._seq = jpeg, self._seq + 1
            self._cond.notify_all()

    def get(self, after_seq=0, timeout=None):
        """Return (seq, jpeg) newer than after_seq, or (after_seq, None) on timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after_seq, timeout):
                return after_seq, None
            return self._seq, self._jpeg


class FrameSink:
    """Rate-limits, resizes and JPEG-encodes incoming frames into a LatestFrame."""

    def __init__(self, latest, width=640, height=480, quality=70, fps=15.0, swap_rb=False):
        self.latest, self.width, self.height, self.quality = latest, width, height, quality
        self.min_dt = 1.0 / fps if fps > 0 else 0.0
        self.swap_rb = swap_rb
        self._last = -float("inf")

    def ready(self):
        """True if enough time has passed for another frame (skip decoding otherwise)."""
        return time.monotonic() - self._last >= self.min_dt

    def push(self, frame, rgb=False):
        """Encode an HxWx3 (or HxW gray) uint8 frame; rgb=True if channels are R,G,B."""
        if not self.ready() or frame is None:
            return False
        self._last = time.monotonic()
        self.latest.put(encode_jpeg(frame, rgb != self.swap_rb, self.width, self.height, self.quality))
        return True


def encode_jpeg(frame, rgb, width, height, quality):
    frame = np.asarray(frame)
    if frame.ndim == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR if rgb else cv2.COLOR_BGRA2BGR)
    elif frame.ndim == 3 and rgb:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    h, w = frame.shape[:2]
    scale = min(width / w, height / h, 1.0)
    if scale < 1.0:
        frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


# --- frame sources: each runs forever, pushing frames into the sink ---------------------

def run_opencv(source, sink, stop):
    """Webcam index or video file (video files loop), for testing off the robot."""
    webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if webcam else source)
    if not cap.isOpened():
        raise RuntimeError(f"could not open {source}")
    rewound = False
    try:
        while not stop.is_set():
            if not webcam and not sink.ready():
                time.sleep(0.002)  # play a file at --fps; a webcam is read continuously to stay fresh
                continue
            ok, frame = cap.read()
            if not ok:
                if webcam or rewound:
                    raise RuntimeError(f"{source} stopped delivering frames")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                rewound = True
                continue
            rewound = False
            sink.push(frame)
    finally:
        cap.release()


def _sdk_image_to_array(img):
    """boosteros returns a numpy RGB image or a JPEG CompressedImage with .to_numpy()."""
    if img is None:
        return None
    if hasattr(img, "to_numpy"):
        img = img.to_numpy()
    return np.asarray(img)


def run_boosteros(camera, sink, stop):
    """Booster SDK: poll get_image(camera_id=camera, img_type="rgb")."""
    from boosteros import BoosterRobot  # lazy: only needed for this source

    robot = BoosterRobot()  # the only instance; used for images only
    while not stop.is_set():
        if not sink.ready():
            time.sleep(0.002)
        elif not sink.push(_sdk_image_to_array(robot.get_image(camera_id=camera, img_type="rgb")), rgb=True):
            stop.wait(max(sink.min_dt, 0.005))


def ros_image_to_array(msg):
    """sensor_msgs/Image -> (HxWxC uint8 array, is_rgb) without cv_bridge."""
    enc = msg.encoding.lower()
    if enc == "nv12":  # full-res Y plane, then a half-height interleaved UV plane
        rows = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height * 3 // 2, msg.step)
        yuv = np.ascontiguousarray(rows[:, : msg.width])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12), False
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1, "8uc1": 1, "8uc3": 3}.get(enc)
    if channels is None:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    rows = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)
    frame = rows[:, : msg.width * channels].reshape(msg.height, msg.width, channels)
    if channels == 1:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame, enc.startswith("rgb")


def run_ros2(topic, sink, stop, msg_type="auto"):
    """ROS 2 subscription to sensor_msgs/Image or sensor_msgs/CompressedImage."""
    import rclpy  # lazy: only needed for this source
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image

    compressed = msg_type == "compressed" or (msg_type == "auto" and "compressed" in topic.lower())

    def on_msg(msg):
        if not sink.ready():
            return  # skip decoding frames we would drop anyway
        if compressed:
            sink.push(cv2.imdecode(np.frombuffer(bytes(msg.data), dtype=np.uint8), cv2.IMREAD_COLOR))
        else:
            sink.push(*ros_image_to_array(msg))

    rclpy.init()
    node = rclpy.create_node("b8_head_cam_relay")
    node.create_subscription(CompressedImage if compressed else Image, topic, on_msg, qos_profile_sensor_data)
    try:
        while not stop.is_set() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


# --- HTTP server ------------------------------------------------------------------------

def make_handler(latest, frame_timeout=5.0):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/stream.mjpg":
                self._stream()
            elif path == "/snapshot.jpg":
                _, jpeg = latest.get(0, frame_timeout)
                if jpeg is None:
                    self.send_error(503, "no frame yet")
                    return
                self._send(200, "image/jpeg", jpeg)
            elif path == "/":
                self._send(200, "text/html", b'<a href="/stream.mjpg">stream.mjpg</a> | <a href="/snapshot.jpg">snapshot.jpg</a>')
            else:
                self.send_error(404)

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self):
            # Small send buffer: a slow viewer blocks the write below, and the next
            # get() then skips straight to the newest frame instead of the kernel
            # queueing megabytes of old frames for it.
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, STREAM_SNDBUF)
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while not self.server.stopping:
                    seq, jpeg = latest.get(seq, 1.0)
                    if jpeg is None:
                        continue
                    self.wfile.write(
                        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode()
                        + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # viewer went away

        def log_message(self, fmt, *args):
            pass  # one line per frame would flood the robot's console

    return Handler


def make_server(latest, host="0.0.0.0", port=8080):
    server = ThreadingHTTPServer((host, port), make_handler(latest))
    server.daemon_threads = True
    server.stopping = False
    return server


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", default="boosteros",
                   help="boosteros, ros2, or (off-robot test) a webcam index / video file (default boosteros)")
    p.add_argument("--camera", default="head", help="boosteros camera_id (default head)")
    p.add_argument("--topic", default="/boostercamera/head/rgb", help="ros2 image topic (default /boostercamera/head/rgb)")
    p.add_argument("--msg-type", choices=["auto", "image", "compressed"], default="auto",
                   help="ros2 message type; auto = CompressedImage if the topic name contains 'compressed'")
    p.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0, all interfaces)")
    p.add_argument("--port", type=int, default=8080, help="HTTP port (default 8080)")
    p.add_argument("--width", type=int, default=640, help="max output width (default 640)")
    p.add_argument("--height", type=int, default=480, help="max output height (default 480)")
    p.add_argument("--quality", type=int, default=70, help="JPEG quality 1-100 (default 70)")
    p.add_argument("--fps", type=float, default=15.0, help="max frames per second (default 15)")
    p.add_argument("--swap-rb", action="store_true", help="swap red/blue if colors look wrong on the laptop")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    latest, stop = LatestFrame(), threading.Event()
    sink = FrameSink(latest, args.width, args.height, args.quality, args.fps, args.swap_rb)
    if args.source == "boosteros":
        target, src_args = run_boosteros, (args.camera, sink, stop)
    elif args.source == "ros2":
        target, src_args = run_ros2, (args.topic, sink, stop, args.msg_type)
    else:
        target, src_args = run_opencv, (args.source, sink, stop)

    server = make_server(latest, args.host, args.port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"serving {args.source} on http://{args.host}:{server.server_address[1]}/stream.mjpg (Ctrl+C stops)", flush=True)
    try:
        target(*src_args)  # the source runs on the main thread (rclpy and most SDKs prefer that)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.stopping = True
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
