# Perception: YOLO object detection and ByteTrack tracking

Off-board object detection for the person-follow project: run Ultralytics
YOLO (YOLO11 or YOLOv8 weights) on camera frames on a laptop or lab PC, and
optionally track objects across frames with Ultralytics' built-in ByteTrack
(`--track`). The follow controller ([following/](../following/README.md)) consumes the plain
`Detection` output below (with `track_id` set when tracking). For following, all of this
runs on the robot instead ([following/LIVE.md](../following/LIVE.md)).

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

`--track` runs ByteTrack (Ultralytics' `BYTETracker`) on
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
first frame of the run). The tracker itself does not look for a lost person;
see [Looking for a lost person](#looking-for-a-lost-person).

Ultralytics' tracker needs the small `lap` package; it is a declared dependency
(installed from the lockfile), so `--track` works offline on the robot's LAN.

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

Code: `booster8_perception/tracker.py`. Not here yet (follow-up): per-frame capture
timestamps.

## Looking for a lost person

`booster8_perception/search.py` (`PersonSearch`) holds the follow controller's
lost-person states. `following/live_follow.py` calls it on every poll from the
walking policy and sends on its velocity and head angles (see
[following/LIVE.md](../following/LIVE.md)). It has not run on the robot. It is plain Python (no ROS, sockets, threads or clock reads);
`step(now, ...)` is called once per control cycle.

| State | Enters when | Does |
|---|---|---|
| `TRACK` | the followed ID is in view and the head is centered | velocity 0 here: the follow controller drives |
| `COAST` | missing, up to 0.5 s | walking stops, turning fades out |
| `WAIT` | missing over 0.5 s; also the start state | stands still |
| `HEAD_SEARCH` | 10 s since the person was last seen | looks at 0, 23, 46 degrees on the last-seen side, then the other side, 0.6 s each (up to 2 s while a person is being confirmed); an angle not reached in 4 s is passed over; body still |
| `BODY_SEARCH` | head search found nobody | centers the head, turns 90 degrees toward that side by measured yaw, settles, then head search again; at most 3 turns |
| `FOUND` | a person seen for 5 frames in a row (score at least 0.6) at a consistent bearing | turns toward them by measured yaw while the head recenters, then `TRACK` |
| `GIVE_UP` | turns or the 90 s budget used up | head centered, stands until `reset()` |

- **Resume is automatic** from every state but `GIVE_UP`. **The robot cannot tell
  people apart and may resume on a different person.** `COAST` counts only the
  original ID, but `WAIT` accepts anyone: about 1 s after the followed person
  leaves, the robot can go on to follow a bystander who was in view all along.
- **The original ID** goes back to `TRACK` at once in `COAST` and `WAIT`, at any
  score (through `FOUND` if the head is turned). In `HEAD_SEARCH` and
  `BODY_SEARCH` it needs the 5 frames like anyone else.
- **Several people** never block the search or the resume. Of those confirmed, it
  picks the one nearest the last-seen heading, or nearest straight ahead if
  nobody has been seen yet. `FOUND` and `TRACK` then stay with that person while
  they are visible. If they go missing for over 0.5 s in `FOUND`, it goes back to
  `HEAD_SEARCH` if it was searching, otherwise to `WAIT`.
- **Head and body move separately**, except in `FOUND`. A head that cannot
  center holds the body still (the turn is not counted) and never leads to
  `TRACK`.
- **Turns end only on measured yaw**, never on time. The 90 s budget ends a stuck
  one in `GIVE_UP`. It starts with the search, or with `FOUND` if that comes
  first, and only `TRACK` or `reset()` restarts it.
- **Stale or non-finite input** (frames, head or body readings): zero velocity,
  head held, `stale` set. All search timers pause, including the delay and the
  budget; `TRACK` becomes `COAST`.

Inputs to `step` (radians, positive to the robot's left; seconds on one clock):
`frame` (newest `Frame`: capture time, `Tracker` output, image width, `fx` in pixels,
and if known `cx` and the head and body yaw at capture), `head_yaw`, `head_pitch`
and their `joint_time`, measured `body_yaw` and its `body_time`, and
`track_yaw_rate` (last commanded while tracking). Call `reset()` whenever the
`Tracker` is reset.

Output (`SearchOutput`): `state`, `vx`, `vy` (always 0), `yaw_rate` (nonzero only
in `COAST`, `BODY_SEARCH` and `FOUND`), `head_yaw` (within +-0.8), `head_pitch`,
`stale`, `target_id` (in `FOUND`, the person being turned toward),
`target_bearing`. In `TRACK` the caller uses its own velocity and may walk; the
head stays centered.

Settings (`SearchSettings`, main ones; the rest are in the code):
`search_delay_s` 10, `budget_s` 90, `coast_s` 0.5, `stale_s` 0.5, `min_score` 0.6,
`confirm_frames` 5, `head_angles` (0, 0.4, 0.8), `head_rate` 0.8, `dwell_s` 0.6,
`dwell_max_s` 2, `head_timeout_s` 4, `turn_rate` 0.6, `max_turns` 3.

## Tests

No GPU, robot or weights needed (the model and camera are faked; tracker tests
run the real ByteTrack on synthetic boxes):

```bash
uv run --project perception pytest perception/tests -q
```
