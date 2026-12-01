"""YOLO object detection on single frames, returning plain Python detections.

Wraps an Ultralytics YOLO model (YOLOv8 or YOLO11 weights, e.g. "yolo11n.pt"
or "yolov8n.pt") so callers get `Detection` tuples instead of Ultralytics
types. Later stages (tracker.py, the follow controller) should only depend on this
module's output format.

    detector = Detector("yolo11n.pt", classes=["person"])
    for d in detector.detect(frame_bgr):
        print(d.class_name, d.confidence, d.xyxy)
"""
from dataclasses import asdict, dataclass

import numpy as np

DEFAULT_MODEL = "yolo11n.pt"


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]  # pixels: x1, y1, x2, y2
    track_id: int | None = None  # set by Tracker; None for plain detections
    distance_m: float | None = None  # calibrated perception range for this person in this frame

    def to_dict(self):
        d = asdict(self)
        d["xyxy"] = list(self.xyxy)
        if self.track_id is None:
            del d["track_id"]  # detection-only output keeps its original fields
        if self.distance_m is None:
            del d["distance_m"]  # keep RGB-only JSON compatible
        return d

    def label(self):
        """Short text label: "person 0.91", or "#3 person 0.91" when tracked."""
        text = f"{self.class_name} {self.confidence:.2f}"
        return text if self.track_id is None else f"#{self.track_id} {text}"


def _numpy(x):
    """Ultralytics tensor (possibly on GPU) or array-like -> numpy array."""
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def _names_list(names):
    """Ultralytics model.names (dict id -> name, or list) -> dict id -> name."""
    return dict(names) if isinstance(names, dict) else dict(enumerate(names))


def resolve_classes(classes, names):
    """Class filter given as names and/or ids -> sorted list of ids, or None for all classes."""
    if not classes:
        return None
    names = _names_list(names)
    by_name = {name: i for i, name in names.items()}
    ids = set()
    for c in classes:
        if isinstance(c, (int, np.integer)) or (isinstance(c, str) and c.isdigit()):
            c = int(c)
            if c not in names:
                raise ValueError(f"unknown class id {c}; model class ids are {min(names)}-{max(names)}")
            ids.add(c)
        elif c in by_name:
            ids.add(by_name[c])
        else:
            raise ValueError(f"unknown class {c!r}; model classes include {sorted(by_name)[:10]}...")
    return sorted(ids)


def result_to_detections(result, class_ids=None):
    """One Ultralytics `Results` object -> list of Detection, optionally keeping only class_ids."""
    names = _names_list(result.names)
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = _numpy(boxes.xyxy).reshape(-1, 4)
    conf = _numpy(boxes.conf).reshape(-1)
    cls = _numpy(boxes.cls).reshape(-1).astype(int)
    keep = None if class_ids is None else set(class_ids)
    detections = []
    for box, c, k in zip(xyxy, conf, cls):
        k = int(k)
        if keep is not None and k not in keep:
            continue
        detections.append(Detection(k, names.get(k, str(k)), float(c), tuple(float(v) for v in box)))
    return detections


class Detector:
    """YOLO detector for one image at a time.

    model: weights path or Ultralytics model name (downloaded on first use),
        or an already-built model object with `.names` and `.predict(...)`.
    classes: optional filter, names ("person") or ids (0); None keeps all.
    device: "cpu", "cuda", "cuda:0", ... or None to let Ultralytics choose.
    """

    def __init__(self, model=DEFAULT_MODEL, conf=0.25, imgsz=640, device=None, classes=None):
        if isinstance(model, str):
            from ultralytics import YOLO  # imported lazily so tests run without it

            model = YOLO(model)
        self.model = model
        self.names = _names_list(model.names)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.class_ids = resolve_classes(classes, self.names)

    def detect(self, image, rgb=False):
        """image: HxWx3 uint8 array, BGR (OpenCV) by default or RGB with rgb=True."""
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 image, got shape {image.shape}")
        if rgb:
            image = np.ascontiguousarray(image[:, :, ::-1])  # Ultralytics expects BGR arrays
        kwargs = dict(conf=self.conf, imgsz=self.imgsz, classes=self.class_ids, verbose=False)
        if self.device is not None:
            kwargs["device"] = self.device
        result = self.model.predict(image, **kwargs)[0]
        return result_to_detections(result, self.class_ids)


def draw_detections(image_bgr, detections):
    """Copy of image_bgr with boxes and labels drawn (needs OpenCV)."""
    import cv2

    out = image_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d.xyxy)
        seed = d.class_id if d.track_id is None else 1000 + d.track_id  # tracked: one color per track
        color = tuple(int(v) for v in np.random.default_rng(seed).integers(64, 256, 3))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = d.label()
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(y1 - th - 6, 0)), (x1 + tw + 4, max(y1, th + 6)), color, -1)
        cv2.putText(out, label, (x1 + 2, max(y1 - 4, th + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return out
