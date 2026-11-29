"""Detector tests with a fake model: no GPU, no ultralytics import, no weight download."""
import numpy as np
import pytest

from booster8_perception.detector import Detection, Detector, resolve_classes, result_to_detections

NAMES = {0: "person", 1: "bicycle", 2: "car"}


class FakeTensor:
    """Stands in for a torch tensor on the GPU: only .cpu().numpy() gives the data."""

    def __init__(self, data):
        self._data = np.asarray(data, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._data


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = FakeTensor(xyxy), FakeTensor(conf), FakeTensor(cls)

    def __len__(self):
        return len(self.conf.numpy())


class FakeResult:
    def __init__(self, boxes, names=NAMES):
        self.boxes, self.names = boxes, names


class FakeModel:
    names = NAMES

    def __init__(self, result):
        self.result = result
        self.calls = []

    def predict(self, image, **kwargs):
        self.calls.append((image, kwargs))
        return [self.result]


def three_boxes():
    return FakeResult(FakeBoxes(
        xyxy=[[10, 20, 110, 220], [5.5, 6.5, 50, 60], [0, 0, 640, 480]],
        conf=[0.9, 0.5, 0.3],
        cls=[0, 2, 0],
    ))


def test_result_to_detections_plain_types():
    dets = result_to_detections(three_boxes())
    assert [d.class_name for d in dets] == ["person", "car", "person"]
    d = dets[1]
    assert d == Detection(2, "car", pytest.approx(0.5), (5.5, 6.5, 50.0, 60.0))
    assert type(d.class_id) is int and type(d.confidence) is float
    assert all(type(v) is float for v in d.xyxy)
    assert d.to_dict() == {"class_id": 2, "class_name": "car", "confidence": 0.5, "xyxy": [5.5, 6.5, 50.0, 60.0]}


def test_result_to_detections_empty_and_none():
    assert result_to_detections(FakeResult(FakeBoxes(np.zeros((0, 4)), [], []))) == []
    assert result_to_detections(FakeResult(None)) == []


def test_result_to_detections_list_names_and_unknown_id():
    dets = result_to_detections(FakeResult(FakeBoxes([[0, 0, 1, 1]], [0.7], [5]), names=["person"]))
    assert dets[0].class_name == "5"


def test_result_to_detections_class_filter():
    dets = result_to_detections(three_boxes(), class_ids=[0])
    assert [d.class_id for d in dets] == [0, 0]
    assert result_to_detections(three_boxes(), class_ids=[1]) == []


def test_resolve_classes():
    assert resolve_classes(None, NAMES) is None
    assert resolve_classes([], NAMES) is None
    assert resolve_classes(["person"], NAMES) == [0]
    assert resolve_classes(["car", "0", 1], NAMES) == [0, 1, 2]
    with pytest.raises(ValueError, match="unknown class"):
        resolve_classes(["dog"], NAMES)
    with pytest.raises(ValueError, match="unknown class id 5"):
        resolve_classes([5], NAMES)
    with pytest.raises(ValueError, match="unknown class id 3"):
        resolve_classes(["person", "3"], NAMES)


def test_detector_filters_and_passes_options():
    model = FakeModel(three_boxes())
    detector = Detector(model, conf=0.4, imgsz=320, device="cpu", classes=["person"])
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = detector.detect(image)
    assert [d.class_name for d in dets] == ["person", "person"]
    _, kwargs = model.calls[0]
    assert kwargs == {"conf": 0.4, "imgsz": 320, "classes": [0], "verbose": False, "device": "cpu"}


def test_detector_no_filter_and_default_device():
    model = FakeModel(three_boxes())
    dets = Detector(model).detect(np.zeros((4, 4, 3), dtype=np.uint8))
    assert len(dets) == 3
    _, kwargs = model.calls[0]
    assert kwargs["classes"] is None and "device" not in kwargs


def test_detector_rgb_is_flipped_to_bgr():
    model = FakeModel(three_boxes())
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[..., 0] = 255  # red channel in RGB
    Detector(model).detect(image, rgb=True)
    seen, _ = model.calls[0]
    assert seen[0, 0].tolist() == [0, 0, 255]


def test_detector_rejects_non_color_image():
    with pytest.raises(ValueError, match="HxWx3"):
        Detector(FakeModel(three_boxes())).detect(np.zeros((4, 4), dtype=np.uint8))


def test_detection_track_id_is_optional_in_dict_and_label():
    d = Detection(0, "person", 0.912, (1.0, 2.0, 3.0, 4.0))
    assert "track_id" not in d.to_dict() and d.label() == "person 0.91"
    t = Detection(0, "person", 0.912, (1.0, 2.0, 3.0, 4.0), track_id=7)
    assert t.to_dict()["track_id"] == 7 and t.label() == "#7 person 0.91"
