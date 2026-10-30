"""CLI frame-source tests (need OpenCV, not ultralytics or weights)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from booster8_perception.cli import iter_frames, parse_args  # noqa: E402


def test_iter_frames_folder_sorted_images_only(tmp_path):
    for name in ["b.png", "a.jpg"]:
        cv2.imwrite(str(tmp_path / name), np.zeros((8, 8, 3), dtype=np.uint8))
    (tmp_path / "notes.txt").write_text("not an image")
    frames = list(iter_frames(str(tmp_path)))
    assert [f[0] for f in frames] == ["a.jpg", "b.png"]
    assert all(f[1].shape == (8, 8, 3) and not f[3] for f in frames)


def test_iter_frames_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(iter_frames(str(tmp_path / "missing.jpg")))


@pytest.mark.parametrize("url", ["http://192.168.10.102:8080/stream.mjpg", "https://cam/x", "RTSP://cam:554/live"])
def test_iter_frames_stream_url_opens_live_capture(monkeypatch, url):
    opened = []

    class FakeCapture:
        def __init__(self, src):
            opened.append(src)
            self.left = 2

        def isOpened(self):
            return True

        def get(self, prop):
            return 15.0

        def read(self):
            self.left -= 1
            return self.left >= 0, np.full((4, 4, 3), max(self.left, 0), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    frames = list(iter_frames(url))
    assert opened == [url]  # the URL string itself, not a Path or int
    # live stream: only the newest frame is kept, so a frame read before the consumer asked may be skipped
    assert [f[0] for f in frames] == [f"stream_{i:06d}" for i in range(len(frames))] and 1 <= len(frames) <= 2
    assert frames[-1][1][0, 0, 0] == 0  # the last frame the capture produced
    assert all(f[2] == 15.0 and f[3] for f in frames)


def test_parse_args_defaults_and_classes():
    args = parse_args(["0", "--classes", "person", "car"])
    assert args.model == "yolo11n.pt" and args.conf == 0.25 and args.imgsz == 640 and args.device is None
    assert args.classes == ["person", "car"]
