"""YOLO object detection on one in-memory image.

    detector = ObjectDetector("models/yolo11n.pt")
    for det in detector(frame):          # frame: HxWx3 uint8 BGR array, as cv2 returns
        print(det.class_name, det.conf, det.xyxy)

Works with any Ultralytics detect or segment model: .pt weights, or an .onnx / .engine export.
Segment models (*-seg.pt) also fill det.mask: an HxW bool array, True on the object's pixels.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent / "yolo11n-seg.pt"


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]  # pixels in the input image: x1, y1, x2, y2
    conf: float  # 0 to 1
    class_id: int
    class_name: str
    mask: np.ndarray | None = None  # HxW bool, same size as the input image; None for detect models


class ObjectDetector:
    def __init__(self, model: str | Path = DEFAULT_MODEL, conf: float = 0.25, iou: float = 0.7,
                 imgsz: int = 640, classes: Iterable[str | int] | None = None, device: str | None = None):
        """conf: drop boxes below this score. iou: NMS overlap limit. imgsz: network input size.
        classes: keep only these COCO names or ids, e.g. ["person"]. device: "cpu", "mps", "0", or auto.
        """
        from ultralytics import YOLO  # imported here so other modules can use Detection without torch

        self.model = YOLO(str(model), task="detect")
        self.names: dict[int, str] = dict(self.model.names)
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        self.class_ids = None if classes is None else [self._class_id(c) for c in classes]

    def _class_id(self, c: str | int) -> int:
        if isinstance(c, str) and not c.isdigit():
            ids = [i for i, name in self.names.items() if name == c]
            if not ids:
                raise ValueError(f"unknown class {c!r}")
            return ids[0]
        if int(c) not in self.names:
            raise ValueError(f"unknown class id {c}")
        return int(c)

    def __call__(self, image: np.ndarray) -> list[Detection]:
        """Detect objects in one BGR image. Returns detections sorted by confidence, highest first."""
        if not (isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3):
            raise ValueError("expected an HxWx3 BGR numpy array")
        result = self.model.predict(image, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                    classes=self.class_ids, device=self.device, verbose=False,
                                    retina_masks=True)[0]  # masks at input-image size, not network size
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        masks = [None] * len(xyxy) if result.masks is None else result.masks.data.cpu().numpy().astype(bool)
        return [Detection(tuple(float(v) for v in b), float(s), int(k), self.names[int(k)], m)
                for b, s, k, m in zip(xyxy, conf, cls, masks)]

    detect = __call__
