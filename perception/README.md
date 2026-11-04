# Perception: YOLO object detection and ByteTrack tracking

Off-board object detection for the person-follow project: run Ultralytics
YOLO (YOLO11 or YOLOv8 weights) on camera frames on a laptop or lab PC, and
optionally track objects across frames with Ultralytics' built-in ByteTrack
(`--track`). The follow controller comes later and should consume the plain
`Detection` output below (with `track_id` set when tracking).

This folder has **its own environment** (`perception/pyproject.toml` +
`uv.lock`). Don't install ultralytics or OpenCV into the pinned training
environment (`vendor/booster_mjlab`); `./b8` doesn't use this folder.

## Setup

```bash
uv sync --project perception          # once per machine; pulls torch (CUDA build on Linux, ~GBs)
```

Weights download on first use (e.g. `yolo11n.pt`, 5 MB) into the current
directory. `*.pt` is git-ignored: never commit weights or output media.

## Command line

```bash
uv run --project perception b8-detect photo.jpg --save out/           # annotated image -> out/photo.jpg
uv run --project perception b8-detect frames/ --json out/dets.jsonl   # folder of images, JSON lines
uv run --project perception b8-detect walk.mp4 --classes person --save out/   # -> out/walk_detect.mp4
uv run --project perception b8-detect 0 --classes person --show       # webcam 0, live window, q quits
uv run --project perception b8-detect http://<robot-ip>:8080/stream.mjpg --classes person --show   # robot head camera
uv run --project perception b8-detect http://<robot-ip>:8080/stream.mjpg --classes person --track --show   # + track IDs
```

The source can be an image, a folder of images, a video file, a webcam index,
or a stream URL (`http://`, `https://`, `rtsp://`, ...), which OpenCV opens as a
live stream like a webcam.

| Option | Default | |
|---|---|---|
| `--model` | `yolo11n.pt` | any YOLO11/YOLOv8 weights or name (`yolov8n.pt`, `yolo11s.pt`, a local path) |
| `--conf` | 0.25 (0.1 with `--track`) | confidence threshold |
| `--imgsz` | 640 | inference size |
| `--device` | auto | `cpu`, `cuda`, `cuda:0`, ... |
| `--classes` | all | keep only these classes, by name or COCO id (`person` = 0) |
| `--save DIR` | off | annotated images (same name) or video (`<stem>_detect.mp4`) |
| `--json FILE` | off | one line per frame: `{"frame": ..., "detections": [...]}` |
| `--show` / `--quiet` | off | display window / don't print per-frame lines |
| `--track` | off | ByteTrack across frames: adds `track_id` to every output (see below) |

## Tracking (`--track`)

`--track` runs ByteTrack (Ultralytics' `BYTETracker`, no extra library) on
every frame's detections, including frames with none, so a person keeps one ID
while they stay in view and through short misses. Output changes only by the ID:

- printed lines read `frame: N track(s): #3 person 0.91 [x1, y1, x2, y2], ...`;
- `--json` entries gain `"track_id": 3` (all other fields unchanged);
- `--show`/`--save` boxes are labelled `#3 person 0.91`, one color per track.

Each frame lists the confirmed tracks seen in that frame, with the tracker's
smoothed box. A track that misses a frame isn't listed, but keeps its ID for up
to `track_buffer` frames and gets it back when the person reappears.

Settings (`TRACKER_DEFAULTS` in `booster8_perception/tracker.py`):

| Setting | Value | Meaning |
|---|---|---|
| detector `--conf` | 0.1 | low, so weak boxes (partial occlusion, motion blur) reach the tracker |
| `track_high_thresh` | 0.5 | boxes at or above this are matched to tracks first |
| `track_low_thresh` | 0.1 | boxes between 0.1 and 0.5 only continue an existing track |
| `new_track_thresh` | 0.6 | an unmatched box needs at least this to start a new track |
| `track_buffer` | 30 | frames a lost track is remembered (~2 s at the relay's 15 fps) |

So a low-confidence box on its own never creates a track; it can only keep an
existing one alive. A new track is listed from its second frame (or on the
first frame of the run). When a track is lost there is no search behavior: the
follow plan stops, then goes idle and waits for a fresh lock.

Ultralytics' tracker needs the small `lap` package; Ultralytics installs it into
the environment automatically on the first tracking run (needs network once),
or install it ahead of time with `uv pip install --python perception/.venv lap`.

## Robot head camera

The K1's head camera isn't a laptop webcam: on the robot, Booster's camera
service publishes it as ROS 2 images. Raw frames over Wi-Fi (~27 MB/s) are too
fragile, so `robot/head_cam_relay.py` runs **on the robot**, downscales frames to
fit 640x480, JPEG-encodes them (quality 70, max 15 fps, newest frame only, so
no lag builds up) and serves an MJPEG stream that `b8-detect` opens by URL.
`b8-detect` reads a stream URL on a background thread and runs detection on the
newest frame, so a laptop slower than `--fps` skips frames instead of lagging.

It is a single file that needs only OpenCV + numpy plus the library of the
source you pick (no ultralytics/torch). It only reads images: no motion, mode,
joint or velocity calls, at most one `BoosterRobot`, so it can run alongside
booster_deploy and the walking policy.

```bash
scp perception/robot/head_cam_relay.py <user>@<robot-ip>:~
# on the robot, pick one source:
python3 head_cam_relay.py --source boosteros                       # SDK get_image(camera_id="head", img_type="rgb")
python3 head_cam_relay.py --source ros2 --topic /boostercamera/head/rgb   # sensor_msgs/Image (no cv_bridge needed)
python3 head_cam_relay.py --source ros2 --topic <...>/compressed   # sensor_msgs/CompressedImage (auto from name, or --msg-type)
# on the laptop:
uv run --project perception b8-detect http://<robot-ip>:8080/stream.mjpg --classes person --show
```

Also `http://<robot-ip>:8080/snapshot.jpg` (one frame, handy in a browser).
Flags: `--host`/`--port` (default `0.0.0.0:8080`), `--width`/`--height`,
`--quality`, `--fps`, `--camera` (SDK camera id), and `--swap-rb` if red and
blue look swapped. Off the robot, `--source 0` or `--source some.mp4` relays a
webcam or a looping video file for testing.

**Untested on hardware:** the `boosteros` and `ros2` sources follow Booster's
docs but haven't run on the K1 yet. Confirm in the lab:

- the camera topic and its type: `ros2 topic list | grep -i camera`,
  `ros2 topic info <topic>` (the name varies by camera and firmware);
- whether `boosteros` is installed (`python3 -c "import boosteros"`) and which
  Python has OpenCV (`python3 -c "import cv2"`);
- the robot's IP, that the laptop can reach port 8080 (same network, no
  firewall), and the frame rate/resolution actually delivered;
- that colors look right (otherwise `--swap-rb`).

## Python API

```python
from booster8_perception import Detector

detector = Detector("yolo11n.pt", conf=0.4, device="cuda", classes=["person"])
for d in detector.detect(frame_bgr):          # HxWx3 uint8; pass rgb=True for RGB frames
    print(d.class_id, d.class_name, d.confidence, d.xyxy)   # xyxy: pixel box (x1, y1, x2, y2)
```

`Detection` is a frozen dataclass of plain Python types (`to_dict()` for JSON);
nothing from Ultralytics leaks out. Code: `booster8_perception/detector.py`.

Tracking, for the follow node (call `update` once per frame, even with no detections):

```python
from booster8_perception import TRACK_CONF, Detector, Tracker

detector = Detector("yolo11n.pt", conf=TRACK_CONF, classes=["person"])
tracker = Tracker()                           # TRACKER_DEFAULTS; override e.g. Tracker(track_buffer=15)
for frame_bgr in frames:
    for t in tracker.update(detector.detect(frame_bgr)):
        print(t.track_id, t.class_name, t.confidence, t.xyxy)   # Detection with track_id set
tracker.reset()                               # forget tracks, IDs restart at 1
```

Code: `booster8_perception/tracker.py`. Not here yet (follow-ups): the follow
controller, the lock/coast/lost/idle state machine, velocity commands, and
per-frame capture timestamps.

## Tests

No GPU, robot or weights needed (the model and camera are faked; tracker tests
run the real ByteTrack on synthetic boxes and need `lap`, see above):

```bash
uv run --project perception pytest perception/tests -q
```
