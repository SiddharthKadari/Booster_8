#!/usr/bin/env python3
"""Detect, track and locate objects on the K1 camera; publish them and stream the annotated view.

Pipeline: colour image -> YOLO -> ByteTrack -> depth layer -> list of objects, published on
OBJECTS_TOPIC as JSON: [{"id", "class", "conf", "theta", "proximity"}, ...] (see depth.py).

    python3 k1_track.py                         # robot: reads CAMERA_TOPIC below
    python3 k1_track.py --no-detect             # robot: camera only (no YOLO install needed)
    python3 k1_track.py --source clip.mp4       # laptop: video file (loops), webcam index, or URL
    python3 k1_track.py --source http://<robot-ip>:8080/stream.mjpg --port 8081   # laptop does the detection

Then open http://<host>:<port> in a browser. Publishes perception only: never commands the robot.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from depth import locate

# ---- ROS 2 settings: check on the robot with `ros2 topic list -t`, then set these ----
CAMERA_TOPIC = "/boostercamera/head/rgb"   # seen in `ros2 topic list` on our K1
CAMERA_TYPE = "sensor_msgs/msg/Image"      # type not yet confirmed; or "sensor_msgs/msg/CompressedImage"
DEPTH_TOPIC = "/boostercamera/head/depth"  # seen on our K1; type/alignment to the colour image not yet confirmed
OBJECTS_TOPIC = "/team8/objects"           # we publish std_msgs/msg/String holding a JSON list
NODE_NAME = "team8_k1_track"


class Latest:
    """Holds only the newest item, so a slow consumer drops frames instead of lagging."""

    def __init__(self):
        self.cond, self.item, self.seq = threading.Condition(), None, 0

    def put(self, item):
        with self.cond:
            self.item, self.seq = item, self.seq + 1
            self.cond.notify_all()

    def wait(self, seq, timeout=5.0):
        """Wait for an item newer than seq. Returns (item, seq), or (None, seq) on timeout."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.seq != seq, timeout):
                return None, seq
            return self.item, self.seq


FRAMES, JPEGS = Latest(), Latest()  # camera frames in, annotated JPEGs out


# ---- Frames in: ROS 2 topic (robot) or OpenCV source (laptop) ----

def ros_to_bgr(msg):
    """sensor_msgs Image or CompressedImage -> HxWx3 BGR array."""
    if hasattr(msg, "format"):  # CompressedImage
        return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    enc, h, w = msg.encoding.lower(), msg.height, msg.width
    rows = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.step)
    if enc == "nv12":  # what the K1 head camera is reported to publish
        return cv2.cvtColor(np.ascontiguousarray(rows[:h * 3 // 2, :w]), cv2.COLOR_YUV2BGR_NV12)
    if enc in ("bgr8", "rgb8"):
        img = rows[:h, :w * 3].reshape(h, w, 3)
        return img.copy() if enc == "bgr8" else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc in ("yuyv", "yuv422_yuy2"):
        return cv2.cvtColor(rows[:h, :w * 2].reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
    if enc in ("uyvy", "yuv422"):
        return cv2.cvtColor(rows[:h, :w * 2].reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
    if enc == "mono8":
        return cv2.cvtColor(np.ascontiguousarray(rows[:h, :w]), cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unsupported encoding {msg.encoding!r}")


def ros_depth(msg):
    """Depth sensor_msgs Image -> HxW array in the camera's units (REP 118: 16UC1 mm, 32FC1 m)."""
    dtype = {"16uc1": np.uint16, "mono16": np.uint16, "32fc1": np.float32}.get(msg.encoding.lower())
    if dtype is None:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    return np.frombuffer(msg.data, dtype).reshape(msg.height, -1)[:, :msg.width]


def start_ros():
    """Subscribe to colour and depth, and return a function that publishes the object list."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image
    from std_msgs.msg import String

    latest_depth = [None]

    def on_depth(msg):
        try:
            latest_depth[0] = ros_depth(msg)
        except ValueError as e:
            print(e)

    def on_image(msg):
        try:
            FRAMES.put((ros_to_bgr(msg), latest_depth[0]))  # pair each colour frame with the newest depth
        except ValueError as e:
            print(e)

    rclpy.init()
    node = rclpy.create_node(NODE_NAME)
    msg_type = CompressedImage if CAMERA_TYPE.endswith("CompressedImage") else Image
    node.create_subscription(msg_type, CAMERA_TOPIC, on_image, qos_profile_sensor_data)
    node.create_subscription(Image, DEPTH_TOPIC, on_depth, qos_profile_sensor_data)
    publisher = node.create_publisher(String, OBJECTS_TOPIC, 10)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print(f"reading {CAMERA_TOPIC} [{CAMERA_TYPE}] and {DEPTH_TOPIC}, publishing {OBJECTS_TOPIC}")
    return lambda objects: publisher.publish(String(data=json.dumps(objects)))


def start_opencv(source):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {source}")
    is_file = Path(source).is_file()
    dt = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else 0.0

    def run():
        while True:
            ok, frame = cap.read()
            if ok:
                FRAMES.put((frame, None))  # no depth from OpenCV sources
                time.sleep(dt)  # play files at their real frame rate, like a live camera
            elif is_file:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the file
            else:
                print(f"{source} stopped sending frames")
                return

    threading.Thread(target=run, daemon=True).start()
    print(f"reading {source}")


# ---- Annotated frames out: MJPEG over HTTP ----

class Stream(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body = b"<body style='margin:0;background:#000'><img src='/stream.mjpg' style='max-width:100%'>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path != "/stream.mjpg":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        seq = 0
        try:
            while True:
                jpg, seq = JPEGS.wait(seq)
                if jpg is not None:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def color(track_id):
    return tuple(int(v) for v in np.random.default_rng(track_id * 7 + 3).integers(64, 256, 3))


def draw(img, xyxy, label, bgr):
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y1 = max(y1, th + 4)
    cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw + 4, y1), bgr, -1)
    cv2.putText(img, label, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file, webcam index or stream URL instead of ROS")
    ap.add_argument("--no-detect", action="store_true", help="stream the camera only")
    ap.add_argument("--model", help="YOLO weights (default yolo11n.pt next to this file)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO input size; 320 is faster")
    ap.add_argument("--classes", nargs="+", help="keep only these COCO classes, e.g. person")
    ap.add_argument("--device", help="cpu, cuda:0, mps; auto by default")
    ap.add_argument("--width", type=int, default=640, help="downscale frames to this width (0 = keep)")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    publish = None  # only the ROS path publishes
    if args.source is not None:
        start_opencv(args.source)
    else:
        publish = start_ros()

    detector = tracker = None
    if not args.no_detect:
        from bytetrack import ByteTrack
        from object_detect import DEFAULT_MODEL, ObjectDetector
        # ByteTrack also uses low-score boxes, so detect down to 0.1.
        detector = ObjectDetector(args.model or DEFAULT_MODEL, conf=0.1, imgsz=args.imgsz,
                                  classes=args.classes, device=args.device)
        tracker = ByteTrack(max_lost_frames=30)

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Stream)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"view at http://<this-machine-ip>:{args.port}   (Ctrl+C to stop)")

    seq, count, fps, last = 0, 0, 0.0, time.time()
    try:
        while True:
            item, seq_new = FRAMES.wait(seq)
            if seq_new == seq:
                print("no camera frames for 5 s")
                continue
            seq = seq_new
            frame, depth = item
            camera_width = frame.shape[1]
            if args.width and frame.shape[1] > args.width:
                frame = cv2.resize(frame, (args.width, frame.shape[0] * args.width // frame.shape[1]))

            tracks = tracker.update(detector(frame)) if detector else []
            objects = locate(tracks, depth, frame.shape, camera_width)
            if publish:
                publish(objects)

            for t, o in zip(tracks, objects):
                mask = getattr(t.det, "mask", None)
                if mask is not None:  # tint the object's pixels in its track colour
                    frame[mask] = (0.6 * frame[mask] + 0.4 * np.array(color(o["id"]))).astype(np.uint8)
                prox = "-" if o["proximity"] is None else f"{o['proximity']:.4g}"
                draw(frame, t.xyxy, f"#{o['id']} {o['class']} th={o['theta']:.4g} d={prox}", color(o["id"]))
            for bgr, thick in (((0, 0, 0), 5), ((0, 255, 0), 2)):  # green text, black outline
                cv2.putText(frame, f"{fps:.1f} fps  {len(tracks)} tracks", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, bgr, thick, cv2.LINE_AA)
            JPEGS.put(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())

            count += 1
            if time.time() - last >= 1.0:
                fps, count, last = count / (time.time() - last), 0, time.time()
                depth_info = "no depth" if depth is None else f"depth {depth.shape[1]}x{depth.shape[0]}"
                print(f"{fps:5.1f} fps  {frame.shape[1]}x{frame.shape[0]}  {depth_info}  {json.dumps(objects)}",
                      flush=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
