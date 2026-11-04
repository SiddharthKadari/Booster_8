"""Tracker tests on synthetic detections: real Ultralytics ByteTrack, no GPU, model weights or robot."""
import json

import numpy as np
import pytest

pytest.importorskip("ultralytics.trackers.byte_tracker")

from booster8_perception import cli  # noqa: E402
from booster8_perception.detector import Detection  # noqa: E402
from booster8_perception.tracker import TRACK_CONF, TRACKER_DEFAULTS, Tracker  # noqa: E402


def person(x, conf=0.9, y=100.0, w=80.0, h=200.0):
    return Detection(0, "person", conf, (x, y, x + w, y + h))


def test_settings_match_the_chosen_bytetrack_config():
    assert TRACK_CONF == 0.1
    assert {k: TRACKER_DEFAULTS[k] for k in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer")} == {
        "track_high_thresh": 0.5, "track_low_thresh": 0.1, "new_track_thresh": 0.6, "track_buffer": 30}
    assert Tracker(track_buffer=10).settings["track_buffer"] == 10
    with pytest.raises(TypeError, match="unknown tracker setting"):
        Tracker(track_bufer=10)


def test_track_has_detection_fields_and_id():
    (t,) = Tracker().update([person(100)])
    assert t.track_id == 1 and type(t.track_id) is int
    assert t.class_id == 0 and t.class_name == "person" and t.confidence == pytest.approx(0.9)
    assert t.xyxy == pytest.approx((100, 100, 180, 300), abs=1)
    assert t.to_dict()["track_id"] == 1


def test_id_persists_across_a_missed_frame():
    tracker = Tracker()
    ids = [tracker.update([person(100 + 5 * i)])[0].track_id for i in range(5)]
    assert tracker.update([]) == []  # target missed this frame: no output, but the track is kept
    (t,) = tracker.update([person(130)])
    assert set(ids) == {t.track_id}


def test_two_people_get_distinct_stable_ids():
    tracker = Tracker()
    for i in range(4):
        out = tracker.update([person(50 + 4 * i), person(400 - 4 * i)])
    by_x = sorted(out, key=lambda t: t.xyxy[0])
    assert len({t.track_id for t in by_x}) == 2
    out = tracker.update([person(400 - 16), person(50 + 16)])  # input order swapped
    assert {t.track_id: t.xyxy[0] < 200 for t in out} == {t.track_id: t.xyxy[0] < 200 for t in by_x}


@pytest.mark.parametrize("conf", [0.3, 0.55])  # below track_high_thresh, or below new_track_thresh
def test_low_confidence_box_alone_never_starts_a_track(conf):
    tracker = Tracker()
    for _ in range(10):
        assert tracker.update([person(100, conf=conf)]) == []


def test_low_confidence_box_continues_an_existing_track():
    tracker = Tracker()
    for i in range(3):
        (t,) = tracker.update([person(100 + 5 * i)])
    (low,) = tracker.update([person(115, conf=0.2)])  # ByteTrack's second association keeps the ID
    assert low.track_id == t.track_id and low.confidence == pytest.approx(0.2)


def test_reset_restarts_ids():
    tracker = Tracker()
    tracker.update([person(100)])
    tracker.update([person(300)])
    tracker.reset()
    assert tracker.update([person(500)])[0].track_id == 1


def test_parse_args_track_lowers_default_conf():
    assert cli.parse_args(["0"]).conf == 0.25 and not cli.parse_args(["0"]).track
    assert cli.parse_args(["0", "--track"]).conf == TRACK_CONF
    assert cli.parse_args(["0", "--track", "--conf", "0.3"]).conf == 0.3


def test_cli_track_json_and_print(tmp_path, monkeypatch, capsys):
    cv2 = pytest.importorskip("cv2")
    frames = tmp_path / "frames"
    frames.mkdir()
    script = [[person(100)], [person(105)], [], [person(110)]]  # third frame: target missed
    for i in range(len(script)):
        cv2.imwrite(str(frames / f"f{i}.png"), np.zeros((480, 640, 3), dtype=np.uint8))

    class FakeDetector:
        def __init__(self, model, conf, **kwargs):
            self.conf, self.frames = conf, iter(script)

        def detect(self, image):
            return next(self.frames)

    seen = {}
    monkeypatch.setattr(cli, "Detector", lambda *a, **k: seen.setdefault("d", FakeDetector(*a, **k)))
    out = tmp_path / "tracks.jsonl"
    assert cli.main([str(frames), "--track", "--json", str(out), "--save", str(tmp_path / "ann")]) == 0
    assert seen["d"].conf == TRACK_CONF
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [len(r["detections"]) for r in records] == [1, 1, 0, 1]
    assert {r["detections"][0]["track_id"] for r in records if r["detections"]} == {1}
    assert set(records[0]["detections"][0]) == {"class_id", "class_name", "confidence", "xyxy", "track_id"}
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("f0.png: 1 track(s): #1 person 0.90 [") and printed[2] == "f2.png: 0 track(s)"
    assert len(list((tmp_path / "ann").iterdir())) == 4
