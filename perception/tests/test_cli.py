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


def test_parse_args_defaults_and_classes():
    args = parse_args(["0", "--classes", "person", "car"])
    assert args.model == "yolo11n.pt" and args.conf == 0.25 and args.imgsz == 640 and args.device is None
    assert args.classes == ["person", "car"]
