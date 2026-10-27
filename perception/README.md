# Perception: YOLO object detection

Off-board object detection for the person-follow project: run Ultralytics
YOLO (YOLO11 or YOLOv8 weights) on camera frames on a laptop or lab PC.
Detection only; tracking (ByteTrack / BoT-SORT) and the follow controller come
later and should consume the plain `Detection` output below.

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
```

| Option | Default | |
|---|---|---|
| `--model` | `yolo11n.pt` | any YOLO11/YOLOv8 weights or name (`yolov8n.pt`, `yolo11s.pt`, a local path) |
| `--conf` | 0.25 | confidence threshold |
| `--imgsz` | 640 | inference size |
| `--device` | auto | `cpu`, `cuda`, `cuda:0`, ... |
| `--classes` | all | keep only these classes, by name or COCO id (`person` = 0) |
| `--save DIR` | off | annotated images (same name) or video (`<stem>_detect.mp4`) |
| `--json FILE` | off | one line per frame: `{"frame": ..., "detections": [...]}` |
| `--show` / `--quiet` | off | display window / don't print per-frame lines |

## Python API

```python
from booster8_perception import Detector

detector = Detector("yolo11n.pt", conf=0.4, device="cuda", classes=["person"])
for d in detector.detect(frame_bgr):          # HxWx3 uint8; pass rgb=True for RGB frames
    print(d.class_id, d.class_name, d.confidence, d.xyxy)   # xyxy: pixel box (x1, y1, x2, y2)
```

`Detection` is a frozen dataclass of plain Python types (`to_dict()` for JSON);
nothing from Ultralytics leaks out. Code: `booster8_perception/detector.py`.

## Tests

No GPU, network or weights needed (the model is faked):

```bash
uv run --project perception pytest perception/tests -q
```
