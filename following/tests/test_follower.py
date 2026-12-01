import csv
import io
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "following"), str(ROOT / "perception"), str(ROOT / "deploy" / "booster8_deploy")]
from booster8_perception import Detection
from follower import Follower
from run_follow import replay_frames
from bench_follow import run
sys.path.insert(0, str(ROOT / "following" / "booster8_follow_replay"))
from recording import Recording
from velocity_command import DEFAULT_LIMITS, VelocityCommandInput, parse_script


def person(id=7, h=300, cx=320):
    return Detection(0, "person", .9, (cx-30, 240-h/2, cx+30, 240+h/2), id)


class FollowTest(unittest.TestCase):
    def setUp(self):
        self.f = Follower(calibration_m=1)
        self.observe([person()])

    def observe(self, tracks):
        return self.f.update(tracks, 640, 480)

    def test_perception_range_controls_velocity_for_an_identical_box(self):
        self.f = Follower(goal_m=1.5)
        track = person()
        for distance, state, vx in [(2., "approach", .2), (1.5, "in_band", 0), (1., "too_close", 0)]:
            result = self.observe([replace(track, distance_m=distance)])
            self.assertEqual((result.state, result.range_est_m, result.vx), (state, distance, vx))
        for distance in (None, 0., -1., float("nan"), float("inf"), True, "2"):
            with self.subTest(distance=distance):
                result = self.observe([replace(person(cx=500), distance_m=distance),
                                       replace(person(id=9), distance_m=3.)])
                self.assertEqual((result.state, result.vx, result.yaw), ("range_unavailable", 0., 0.))

    def test_replay_reads_per_frame_distance_and_stops_on_old_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tracks.jsonl"
            rows = [{"frame": i, "detections": [replace(person(), distance_m=m).to_dict()]}
                    for i, m in enumerate((2., 1.5, None))]
            path.write_text("\n".join(map(json.dumps, rows)))
            follower = Follower(goal_m=1.5)
            states = [follower.update(tracks, w, h).state for _, tracks, w, h in replay_frames(path, 640, 480)]
            self.assertEqual(states, ["approach", "in_band", "range_unavailable"])

    def test_only_lock_one_valid_person(self):
        self.f = Follower(calibration_m=1)
        for tracks in ([], [person(), person(9)], [person(id=None)], [person(id=9, h=480)]):
            self.assertEqual(self.observe(tracks).vx, 0)
            self.assertIsNone(self.f.target_id)
        self.assertEqual(self.observe([person()]).state, "calibrated")

    def test_switching_person(self):
        self.assertEqual(self.observe([person(9)]).state, "target_missing")
        self.assertEqual(self.observe([person(9), person(h=200)]).vx, .2)
        self.assertEqual(self.observe([]).yaw, 0)

    def test_goal_and_gains(self):
        self.assertEqual(self.observe([person(h=285)]).state, "in_band")
        self.assertAlmostEqual(self.observe([person(h=240)]).vx, .075)
        self.assertEqual(self.observe([person(h=375)]).vx, 0)
        self.f = Follower(calibration_m=2, goal_m=1.5, target_id=7, allow_reverse=True)
        self.observe([person(h=150)])
        self.assertEqual(self.observe([person(h=150)]).vx, .2)
        self.assertEqual(self.observe([person(h=300)]).vx, -.1)

    def test_steering_sign_and_turn_first(self):
        for cx, yaw in [(500,-.3), (140,.3)]:
            result = self.observe([person(h=200,cx=cx)])
            self.assertAlmostEqual(result.yaw, yaw)
            self.assertEqual(result.vx, 0)
        centered = self.observe([person(cx=325)])
        self.assertEqual(centered.yaw, 0)

    def test_bad_box(self):
        for h in (float("nan"), float("inf"), 0, 480, 500):
            result = self.observe([person(h=h)])
            self.assertIn(result.state, ("invalid_box", "clipped_box"))
            self.assertEqual((result.vx, result.yaw), (0, 0))

    def test_policy_handoff_missing_and_stalled(self):
        t = 0.0
        cmd = VelocityCommandInput(**DEFAULT_LIMITS, clock=lambda: t)
        self.observe([person(h=200)]).apply(cmd)
        for _ in range(10):
            cmd.step(.02)
        self.assertAlmostEqual(cmd.command[0], .20, places=5)
        self.observe([]).apply(cmd)
        self.assertAlmostEqual(cmd.step(.02)[0], .18, places=5)
        self.assertEqual(cmd.status, "stopped")
        self.observe([person(h=200)]).apply(cmd)
        t += .52  # no new frames; policy keeps stepping on its own clock
        for _ in range(12):
            cmd.step(.02)
        self.assertEqual(cmd.status, "timeout")
        self.assertEqual(tuple(cmd.command), (0,0,0))

    def test_real_detection_jsonl_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tracks.jsonl"
            rows = [{"frame": str(i), "detections": [p.to_dict() for p in tracks]}
                    for i, tracks in enumerate(([person()], [person(h=200)], []))]
            path.write_text("\n".join(map(json.dumps, rows)))
            out = subprocess.check_output([sys.executable, str(ROOT / "following/run_follow.py"),
                                          "replay", str(path), "--width", "640", "--height", "480", "--calibration-m", "1"], text=True)
            data = list(csv.DictReader(io.StringIO(out)))
            self.assertEqual([d["state"] for d in data], ["calibrated", "approach", "target_missing"])
            self.assertEqual(float(data[1]["vx_m_s"]), .2)
            rows[0]["detections"][0].pop("track_id")
            path.write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "record with b8-detect --track"):
                list(replay_frames(path, 640, 480))

    def test_mujoco_script_contract(self):
        out = subprocess.check_output([sys.executable, str(ROOT / "following/run_follow.py"),
                                      "demo", "--sim-script"], text=True)
        segments = parse_script(out)
        self.assertTrue(all(s > 1 for s, cmd in segments))
        self.assertEqual(segments[2], (2, (.2, 0, 0)))
        self.assertEqual(segments[3], (2, (0, 0, -.3)))

    def test_ideal_closed_loop(self):
        final_range, overshoot = run()
        self.assertLess(abs(final_range-1), .11)
        self.assertEqual(overshoot, 0)

    def test_recorded_video_into_existing_command_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video.csv"
            path.write_text("vx_m_s,vy_m_s,yaw_rad_s\n.2,0,0\n0,0,-.3\n")
            recording = Recording(path, fps=1)
        t = 0.
        commands = VelocityCommandInput(**DEFAULT_LIMITS, clock=lambda: t)
        for t in (0., .1, .52, 1., 2., 3.):
            recording.update(t, commands)
            commands.step(.02)
            expected = {0.: "active", .1: "active", .52: "timeout", 1.: "active", 2.: "stopped", 3.: "stopped"}
            self.assertEqual(commands.status, expected[t])
            if t == 1:
                self.assertAlmostEqual(commands.target[2], -.3, places=5)
        commands.reset()
        recording.reset()
        recording.update(0, commands)
        commands.step(.02)
        self.assertAlmostEqual(commands.target[0], .2, places=5)

    def test_camera_adapter_calls_tracker_on_empty_frames(self):
        from unittest.mock import patch
        import numpy as np
        from booster8_perception import TRACK_CONF
        from run_follow import camera_frames
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch("booster8_perception.Detector") as detector, patch("booster8_perception.Tracker") as tracker, \
             patch("booster8_perception.cli.iter_frames", return_value=[("one", frame, 30., True)]):
            detector.return_value.detect.return_value = []
            tracker.return_value.update.return_value = []
            self.assertEqual(list(camera_frames("clip.mp4", "yolo11n.pt", "cpu")), [("one", [], 640, 480)])
            detector.assert_called_once_with("yolo11n.pt", conf=TRACK_CONF, device="cpu", classes=["person"])
            tracker.return_value.update.assert_called_once_with([], frame)
