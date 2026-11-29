"""Run YOLO detection on an image, a folder of images, a video file, a webcam or a stream URL.

    b8-detect photo.jpg --classes person --save out/
    b8-detect frames/ --json out/detections.jsonl
    b8-detect walk.mp4 --model yolov8n.pt --device cuda --save out/
    b8-detect 0 --show                     # webcam index 0, live window (q quits)
    b8-detect http://192.168.10.102:8080/stream.mjpg --show   # robot head-camera relay
    b8-detect walk.mp4 --classes person --track --show        # ByteTrack IDs across frames

Prints one line per frame (name, count, detections); --json also writes one
JSON object per frame: {"frame": ..., "detections": [Detection.to_dict(), ...]}.
With --track, each frame's entries are the confirmed ByteTrack tracks and carry
a track_id (printed and drawn as "#<id>").
"""
import argparse
import json
import re
import sys
import threading
from pathlib import Path

from booster8_perception.detector import DEFAULT_MODEL, Detector, draw_detections
from booster8_perception.tracker import TRACK_CONF, Tracker

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
STREAM_URL = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)  # http://, https://, rtsp://, udp://, ...


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="b8-detect", description=__doc__.split("\n")[0])
    p.add_argument("source", help="image file, folder of images, video file, webcam index (e.g. 0), "
                   "or stream URL (e.g. http://<robot-ip>:8080/stream.mjpg, rtsp://...)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"YOLOv8/YOLO11 weights or model name (default {DEFAULT_MODEL})")
    p.add_argument("--conf", type=float, default=None,
                   help=f"confidence threshold (default 0.25, or {TRACK_CONF} with --track)")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size (default 640)")
    p.add_argument("--device", default=None, help="cpu, cuda, cuda:0, ... (default: Ultralytics picks)")
    p.add_argument("--classes", nargs="+", default=None, help="keep only these classes, by name or id (e.g. person)")
    p.add_argument("--save", type=Path, default=None, help="folder for annotated images / video")
    p.add_argument("--json", type=Path, default=None, help="write detections as JSON lines to this file")
    p.add_argument("--show", action="store_true", help="show annotated frames in a window (q quits)")
    p.add_argument("--quiet", action="store_true", help="don't print detections")
    p.add_argument("--track", action="store_true", help="track objects across frames with ByteTrack (adds track IDs)")
    args = p.parse_args(argv)
    if args.conf is None:
        args.conf = TRACK_CONF if args.track else 0.25
    return args


def iter_frames(source):
    """Yield (name, frame_bgr, fps_or_None, is_stream) for an image, folder, video, webcam or stream URL."""
    import cv2

    if STREAM_URL.match(source):
        yield from _iter_capture(_NewestFrameCapture(cv2.VideoCapture(source)), "stream")
        return
    path = Path(source)
    if source.isdigit() and not path.exists():
        yield from _iter_capture(cv2.VideoCapture(int(source)), f"webcam{source}")
        return
    if not path.exists():
        raise FileNotFoundError(source)
    if path.is_dir():
        files = sorted(f for f in path.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"no images in {path}")
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        files = [path]
    else:
        yield from _iter_capture(cv2.VideoCapture(str(path)), path.stem)
        return
    for f in files:
        frame = cv2.imread(str(f))
        if frame is None:
            print(f"skipping unreadable image {f}", file=sys.stderr)
            continue
        yield f.name, frame, None, False


def _iter_capture(cap, stem):
    import cv2

    if not cap.isOpened():
        raise RuntimeError(f"could not open {stem}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"{stem}_{i:06d}", frame, fps, True
            i += 1
    finally:
        cap.release()


class _NewestFrameCapture:
    """VideoCapture wrapper for live streams: a background thread keeps reading and
    read() returns only the newest frame, so slow detection skips frames instead of
    falling further and further behind (socket buffers would otherwise queue them)."""

    def __init__(self, cap):
        self.cap, self.isOpened, self.get = cap, cap.isOpened, cap.get
        self._cond = threading.Condition()
        self._frame, self._ended, self._stop, self._thread = None, False, False, None

    def _grab(self):
        try:
            while not self._stop:
                ok, frame = self.cap.read()
                if not ok:
                    break
                with self._cond:
                    self._frame = frame
                    self._cond.notify()
        finally:
            self.cap.release()
            with self._cond:
                self._ended = True
                self._cond.notify()

    def read(self):
        if self._thread is None:  # started lazily so isOpened()/get() never race the reader
            self._thread = threading.Thread(target=self._grab, daemon=True)
            self._thread.start()
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None or self._ended)
            frame, self._frame = self._frame, None
        return frame is not None, frame

    def release(self):
        self._stop = True  # the reader thread releases the capture when it exits
        if self._thread is None:
            self.cap.release()


def main(argv=None):
    args = parse_args(argv)
    import cv2

    detector = Detector(args.model, conf=args.conf, imgsz=args.imgsz, device=args.device, classes=args.classes)
    tracker = Tracker() if args.track else None
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
    json_file = open(args.json, "w") if args.json else None
    writer = None
    try:
        for name, frame, fps, is_stream in iter_frames(args.source):
            detections = detector.detect(frame)
            if tracker is not None:
                detections = tracker.update(detections, frame)  # every frame, even with no detections
            if not args.quiet:
                summary = ", ".join(f"{d.label()} [{', '.join(f'{v:.0f}' for v in d.xyxy)}]" for d in detections)
                kind = "track(s)" if tracker is not None else "detection(s)"
                print(f"{name}: {len(detections)} {kind}{': ' + summary if summary else ''}")
            if json_file:
                json_file.write(json.dumps({"frame": name, "detections": [d.to_dict() for d in detections]}) + "\n")
            if args.save or args.show:
                annotated = draw_detections(frame, detections)
            if args.save:
                if is_stream:
                    if writer is None:
                        out = args.save / (name.rsplit("_", 1)[0] + "_detect.mp4")
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    writer.write(annotated)
                else:
                    cv2.imwrite(str(args.save / name), annotated)
            if args.show:
                cv2.imshow("b8-detect", annotated)
                if cv2.waitKey(0 if not is_stream else 1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if json_file:
            json_file.close()
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
