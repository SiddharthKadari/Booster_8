"""Search and head control connected to the live link: wire rules, brain, policy side and a closed loop over UDP."""
import contextlib
import http.client
import io
import math
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "following"), str(ROOT / "perception"), str(ROOT / "deploy/booster8_deploy")]
import live_follow
import monitor_live
import protocol
from booster8_perception.detector import Detection
from booster8_perception.search import PersonSearch, SearchOutput, SearchSettings, State, wrap
from follower import Decision, Follower
from head_command import HeadCommandInput
from live_follow import Brain, next_poll
from protocol import ANSWER, ASK, PolicyLink, REPLY, REQUEST, Readings, ReadingAge, WINDOW, parse_poll, reply_to
from velocity_command import DEFAULT_LIMITS, VelocityCommandInput

DT = .02
WIDTH, HEIGHT, FX = 640, 480, 480.
STILL = Readings(0., 0., 0., 0.)


def box(u, h, track_id, score=.9, distance_m=2.):
    return Detection(0, "person", score, (u - 40, 240 - h / 2, u + 40, 240 + h / 2), track_id, distance_m)


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return function(*args)


class LinkTest(unittest.TestCase):
    def setUp(self):
        self.t = 0.
        self.brain = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(self.brain.close)
        self.brain.bind(("127.0.0.1", 0))
        self.link = PolicyLink("127.0.0.1", self.brain.getsockname()[1], clock=lambda: self.t)
        self.addCleanup(self.link.close)
        self.cmd = VelocityCommandInput(**DEFAULT_LIMITS, clock=lambda: self.t)
        self.head = HeadCommandInput(clock=lambda: self.t)

    def tick(self, readings=STILL):
        self.link.update(self.cmd, self.head, readings)
        self.head.step(DT)
        return self.cmd.step(DT)

    def poll(self, readings=STILL):
        self.t += .12
        self.tick(readings)
        self.brain.settimeout(1)
        return next_poll(self.brain, "127.0.0.1")

    def answer(self, vx=0., yaw=0., head_yaw=0., head_pitch=0., latency=0.):
        packet, addr = self.poll()
        self.t += latency
        self.brain.sendto(REPLY.pack(ANSWER, parse_poll(packet).nonce, vx, yaw, head_yaw, head_pitch), addr)
        self.tick()

    def test_poll_carries_readings_and_session(self):
        first = parse_poll(self.poll(Readings(.1, -.2, 3., .25))[0])
        self.assertEqual(first.readings, Readings(.1, -.2, 3., .25))
        self.t += WINDOW
        second = parse_poll(self.poll(Readings(math.nan, 0., 0., math.inf))[0])
        self.assertEqual(second.session, first.session)
        self.assertTrue(math.isnan(second.readings.measured_head_yaw))
        self.assertEqual(second.readings.age, math.inf)

    def test_reset_renews_session(self):
        sessions = [parse_poll(self.poll()[0]).session]
        for _ in range(3):
            self.link.reset()
            sessions.append(parse_poll(self.poll()[0]).session)
        self.assertEqual(len(set(sessions)), 4)

    def test_versions_reject_each_other(self):
        packet, addr = self.poll()
        nonce = parse_poll(packet).nonce
        for old in (packet[:4].replace(b"B8Q2", b"B8Q1") + packet[4:], b"B8Q1" + nonce):
            self.brain.sendto(old, self.brain.getsockname())
            self.assertIsNone(next_poll(self.brain, "127.0.0.1"))
        with self.assertRaises(ValueError):
            parse_poll(b"B8Q1" + packet[4:])
        for old in (REPLY.pack(b"B8A1", nonce, .1, 0., 0., 0.), b"B8A1" + nonce + bytes(16)):
            self.brain.sendto(old, addr)
            self.tick()
            self.assertEqual(self.cmd.status, "waiting")
        # What an old end checks a message by: size and magic.
        self.assertNotEqual((REQUEST.size, ASK), (20, b"B8Q1"))
        self.assertNotEqual((REPLY.size, ANSWER), (36, b"B8A1"))

    def test_accepted_replies(self):
        for vx, yaw, head_yaw, head_pitch in [(.2, .3, 0, 0), (.2, -.3, 0, 0), (.01, 0, 0, 0), (0, .6, .8, 0),
                                              (0, -.6, -.8, .5), (0, .31, 0, -.2)]:
            with self.subTest((vx, yaw, head_yaw, head_pitch)):
                self.answer(vx, yaw, head_yaw, head_pitch)
                np.testing.assert_allclose(self.cmd.target, (vx, 0, yaw), rtol=1e-6)
                self.assertEqual(self.head.status, "active")
                self.assertEqual(tuple(self.head._target), (head_yaw, head_pitch))

    def test_zero_velocity_stops_and_still_turns_the_head(self):
        self.answer(.2)
        self.answer(0., 0., .4, .1)
        self.assertEqual((self.cmd.status, self.head.status), ("stopped", "active"))
        self.assertEqual(tuple(self.head._target), (.4, .1))

    def test_rejected_replies_stop_body_and_head(self):
        bad = [(.21, 0, 0, 0), (-.01, 0, 0, 0), (.1, .31, 0, 0), (.1, -.6, 0, 0), (0, .61, 0, 0), (0, -.61, 0, 0),
               (0, 0, .81, 0), (0, 0, -.81, 0), (0, 0, 0, .51), (0, 0, 0, -.21)]
        bad += [tuple(x if i == j else 0. for j in range(4)) for i in range(4)
                for x in (math.nan, math.inf, -math.inf)]
        for reply in bad:
            with self.subTest(reply):
                self.answer(.2, 0., .4, .1)
                self.assertEqual((self.cmd.status, self.head.status), ("active", "active"))
                self.answer(*reply)
                self.assertEqual((self.cmd.status, self.head.status), ("stopped", "stopped"))

    def test_missed_deadline_leaves_the_head_to_its_timeout(self):
        self.answer(0., .6, .4, latency=.1)
        self.answer(0., .6, .4, latency=.1)
        while self.head.angles[0] < .4:
            self.head.step(DT)
        start = self.t
        while self.t - start < WINDOW + DT / 2:
            self.t += DT
            self.tick()
        self.assertEqual((self.cmd.status, self.head.status), ("stopped", "active"))
        self.assertEqual(tuple(self.head.angles), (.4, 0.))
        for _ in range(40):
            self.t += DT
            self.tick()
        self.assertEqual(self.head.status, "timeout")
        self.assertEqual(tuple(self.head.angles), (0., 0.))

    def test_send_and_receive_errors_never_raise(self):
        self.answer(0., .6, .4)
        real = self.link.sock
        self.link.sock = mock.Mock()
        self.link.sock.recvfrom.side_effect = ConnectionResetError
        self.link.sock.sendto.side_effect = OSError
        try:
            self.t += .2
            self.tick()
        finally:
            self.link.sock = real
        self.assertEqual((self.cmd.status, self.head.status), ("stopped", "active"))

    def test_tick_does_not_block_and_reads_a_bounded_number_of_packets(self):
        packet, addr = self.poll()
        self.assertFalse(self.link.sock.getblocking())
        for _ in range(8):
            self.brain.sendto(b"noise", addr)
        self.brain.sendto(reply_to(packet, Decision("approach", vx=.2)), addr)
        self.tick()
        self.assertEqual(self.cmd.status, "waiting")  # eight packets per tick
        self.tick()
        self.assertEqual(self.cmd.status, "active")


class ReadingAgeTest(unittest.TestCase):
    def setUp(self):
        self.t = 5.
        self.age = ReadingAge(clock=lambda: self.t)
        self.raw = [np.zeros(22, np.float32), np.zeros(22, np.float32), np.zeros(4, np.float32),
                    np.zeros(3, np.float32)]

    def update(self):
        self.t += DT
        return self.age.update(*self.raw)

    def test_unknown_until_a_change_is_seen(self):
        self.assertEqual([self.update() for _ in range(3)], [math.inf] * 3)
        self.raw[0][3] += 1e-6
        self.assertEqual(self.update(), 0)

    def test_any_raw_reading_counts_even_written_in_place(self):
        self.update()
        for i in range(4):
            self.raw[i][-1] += .01
            self.assertEqual(self.update(), 0)
            self.assertAlmostEqual(self.update(), DT)

    def test_frozen_grows_even_with_nan(self):
        self.update()
        self.raw[2][:] = math.nan
        self.assertEqual(self.update(), 0)
        for n in range(1, 60):
            self.assertAlmostEqual(self.update(), n * DT)

    def test_reset_forgets(self):
        self.update()
        self.raw[0] += 1
        self.update()
        self.age.reset()
        self.assertEqual(self.update(), math.inf)


class BrainTest(unittest.TestCase):
    """What the brain hands to the search and what it makes of the output."""

    def setUp(self):
        self.calls, self.resets = [], 0
        self.search = SimpleNamespace(step=self.step, reset=self.reset, settings=SearchSettings())
        self.built = []  # the settings of every search the brain makes
        patch = mock.patch("live_follow.PersonSearch", self.build)
        patch.start()
        self.addCleanup(patch.stop)
        self.out = SearchOutput(State.WAIT, 0., 0., 0., 0., 0., False, None, None)
        self.brain = Brain(Follower(goal_m=1.5), FX, clock=lambda: 50.3)
        self.people = [box(320, 200, 7)]

    def step(self, now, **kwargs):
        self.calls.append(dict(kwargs, now=now))
        return self.out

    def build(self, settings=None):
        self.built.append(settings)
        return self.search

    def reset(self):
        self.resets += 1

    def poll(self, readings=STILL, session=b"session1"):
        return REQUEST.pack(ASK, bytes(16), session, *readings)

    def answer(self, observe=None, received=50., **poll):
        observe = observe or (lambda: (self.people, WIDTH, HEIGHT))
        reply, self.decision = quiet(self.brain.answer, self.poll(**poll), received, observe)
        return REPLY.unpack(reply)[2:]

    def output(self, state, yaw=0., head=0., pitch=0., target=None, stale=False):
        self.out = SearchOutput(state, 0., 0., yaw, head, pitch, stale, target, None)

    def test_inputs(self):
        self.answer(readings=Readings(.1, .2, -3., .04))
        call = self.calls[0]
        frame = call["frame"]
        self.assertEqual((call["now"], frame.time, frame.width, frame.fx, frame.cx), (50.3, 50., WIDTH, FX, None))
        self.assertEqual(frame.detections, self.people)
        self.assertEqual((call["head_yaw"], call["head_pitch"], call["body_yaw"]), (.1, .2, -3.))
        self.assertEqual(call["joint_time"], 50. - .04)
        self.assertEqual(call["body_time"], 50. - .04)

    def test_cx(self):
        self.brain.cx = 311.
        self.answer()
        self.assertEqual(self.calls[0]["frame"].cx, 311.)

    def test_stale_readings_hold_still_and_give_no_head_target(self):
        self.search = PersonSearch()
        self.brain.search = self.search
        for readings in (Readings(.8, .4, 0, math.inf), Readings(.8, .4, 0, .6), Readings(.8, .4, 0, math.nan),
                         Readings(math.nan, 0, 0, 0)):
            self.assertEqual(self.answer(readings=readings), (0, 0, 0, 0), readings)
            self.assertTrue(self.brain.out.stale, readings)
        self.assertEqual(self.answer(readings=Readings(.3, .1, 0, 0)), (0, 0, .3, .1))
        self.assertFalse(self.brain.out.stale)
        self.assertEqual(self.answer(readings=Readings(.8, .4, 0, .6)), (0, 0, .3, .1))
        self.assertTrue(self.brain.out.stale)

    def test_track_uses_the_follower_with_the_search_target(self):
        self.output(State.TRACK, target=7)
        vx, yaw, head_yaw, head_pitch = self.answer()
        self.assertEqual((vx, yaw, head_yaw, head_pitch), (.2, 0., 0., 0.))
        self.assertEqual(self.brain.follower.target_id, 7)
        self.output(State.TRACK, target=8)
        self.people = [box(320, 200, 7), box(500, 200, 8)]
        vx, yaw, *_ = self.answer()
        self.assertEqual(vx, 0)
        self.assertAlmostEqual(yaw, -.3)
        self.assertEqual(self.brain.follower.target_id, 8)

    def test_every_other_state_uses_the_search_turn_and_no_vx(self):
        for state in State:
            if state is State.TRACK:
                continue
            for yaw in (0., .6, -.6):
                self.output(state, yaw, .4, .1, target=7)
                self.assertEqual(self.answer(), (0., yaw, .4, .1))

    def test_previous_yaw_is_passed_on(self):
        self.output(State.TRACK, target=7)
        self.people = [box(500, 200, 7)]
        self.answer()
        self.output(State.COAST, yaw=-.1)
        self.answer()
        self.answer()
        self.answer(session=b"session2")
        self.assertEqual([round(c["track_yaw_rate"], 6) for c in self.calls], [0, -.3, -.1, 0])

    def test_camera_failure_steps_without_a_frame(self):
        for error in (OSError("off"), ValueError("bad JPEG"), http.client.BadStatusLine("x")):
            with self.subTest(error):
                self.output(State.HEAD_SEARCH, 0., .4)
                self.assertEqual(self.answer(mock.Mock(side_effect=error)), (0, 0, .4, 0))
                self.assertIsNone(self.calls[-1]["frame"])
                self.output(State.TRACK, target=7)
                self.assertEqual(self.answer(mock.Mock(side_effect=error)), (0, 0, 0, 0))
                self.assertEqual(self.decision.state, "camera_error")

    def test_fresh_search_with_the_same_settings_on_every_new_session_also_the_first(self):
        self.built.clear()
        for session, searches in [(b"aaaaaaaa", 1), (b"aaaaaaaa", 1), (b"bbbbbbbb", 2), (b"bbbbbbbb", 2)]:
            self.answer(session=session)
            self.assertEqual(len(self.built), searches)
            self.assertIs(self.built[-1], self.search.settings)

    def test_operator_reset_keeps_the_search(self):
        self.answer()
        self.built.clear()
        self.brain.reset()
        self.answer()
        self.assertEqual((self.resets, self.built), (1, []))

    def test_range_is_fresh_for_the_search_target_after_reset(self):
        self.output(State.TRACK, target=7)
        self.assertGreater(self.answer()[0], 0.)
        self.brain.reset()
        self.output(State.TRACK, target=8)
        self.people = [box(320, 200, 7), box(500, 200, 8, distance_m=None)]
        self.assertEqual(self.answer(session=b"session2")[:2], (0., 0.))
        self.assertEqual(self.decision.state, "range_unavailable")

    def test_stale_track_cannot_command_motion(self):
        self.output(State.TRACK, target=7, stale=True)
        self.assertEqual(self.answer()[:2], (0., 0.))

    def report(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.brain.report(self.decision)
        return out.getvalue()

    def test_reports_changes_and_how_to_resume(self):
        self.output(State.WAIT)
        self.answer()
        self.assertIn("wait", self.report())
        self.answer()
        self.assertEqual(self.report(), "")
        self.output(State.WAIT, stale=True)
        self.answer()
        self.assertIn("stale", self.report())
        self.output(State.GIVE_UP)
        self.answer()
        self.assertIn("Type r and press Enter", self.report())
        self.answer()
        self.assertEqual(self.report(), "")
        self.output(State.TRACK, target=7)
        for _ in range(2):
            self.answer()
            self.assertIn("approach", self.report())


class OperatorTest(unittest.TestCase):
    def test_only_r_requests_a_reset(self):
        requested = threading.Event()
        live_follow.watch_operator(["", "x\n", "reset\n"], requested)  # and returns at the end of the input
        self.assertFalse(requested.is_set())
        live_follow.watch_operator([" R \n"], requested)
        self.assertTrue(requested.is_set())

    def test_lost_terminal(self):
        def lines():
            yield "r\n"
            raise OSError("EIO")
        requested = threading.Event()
        live_follow.watch_operator(lines(), requested)
        self.assertTrue(requested.is_set())

    def test_no_stdin(self):
        with mock.patch("live_follow.open", create=True, side_effect=OSError):
            live_follow.start_operator_input(threading.Event())

    def test_process_exits_cleanly_with_the_thread_still_reading(self):
        code = ("import sys, threading; sys.path.insert(0, sys.argv[1]); import live_follow; "
                "live_follow.start_operator_input(threading.Event())")
        with subprocess.Popen([sys.executable, "-c", code, str(ROOT / "following")], stdin=subprocess.PIPE,
                              stderr=subprocess.PIPE) as process:
            self.assertEqual(process.wait(30), 0, process.stderr.read())


try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2, "needs OpenCV (the perception environment)")
class MainTest(unittest.TestCase):
    """The real main(), with the model, camera fetch and socket reads replaced."""

    def run_main(self, steps, stdin=""):
        """steps: called in place of each next_poll; main() ends when they run out."""
        image = SimpleNamespace(encoding="bgr8", height=HEIGHT, width=WIDTH, step=WIDTH * 3,
                                data=bytes(HEIGHT * WIDTH * 3))
        self.resets = []
        real_reset = PersonSearch.reset

        def reset(search):
            self.resets.append(threading.current_thread() is threading.main_thread())
            real_reset(search)

        steps = iter(steps)

        def poll(sock, ip):
            try:
                step = next(steps)
            except StopIteration:
                raise KeyboardInterrupt
            return step() if callable(step) else step

        read, write = os.pipe()
        os.write(write, stdin.encode())
        os.close(write)
        real_open = open
        self.addCleanup(os.close, read)
        argv = ["--port", "0", "--goal-m", "1.5", "--fx", "480"]
        with mock.patch("booster8_perception.Detector"), mock.patch("booster8_perception.Tracker") as tracker, \
                mock.patch("builtins.input"), mock.patch("live_follow.HeadCamera") as camera, \
                mock.patch("live_follow.next_poll", poll), mock.patch.object(PersonSearch, "reset", reset), \
                mock.patch("live_follow.open", lambda fd, **kw: real_open(read, **kw), create=True):
            tracker.return_value.update.return_value = [box(320, 300, 1)]
            self.camera, self.fetch = camera, camera.return_value.next_image
            self.fetch.return_value = image
            with contextlib.redirect_stdout(io.StringIO()) as out, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                live_follow.main(argv)
        return out.getvalue()

    def packet(self):
        return REQUEST.pack(ASK, bytes(16), b"session1", *STILL), ("127.0.0.1", 9)

    def test_default_camera_topic(self):
        self.run_main([self.packet()])
        self.assertEqual(self.camera.call_args[0], ("/boostercamera/head/rgb",))

    def test_no_terminal(self):
        out = self.run_main([self.packet()] * 5)
        self.assertIn("ID None wait", out)
        self.assertNotIn("Operator reset", out)

    def test_operator_reset_happens_once_in_the_main_loop(self):
        def wait_for_input():
            for thread in threading.enumerate():
                if thread._target is live_follow.watch_operator:
                    thread.join(5)
            return self.packet()
        out = self.run_main([wait_for_input] + [self.packet()] * 4, stdin="r\n")
        self.assertEqual(out.count("Operator reset"), 1)
        self.assertEqual(self.resets, [True] * 3)  # construction, operator, first session

    def test_camera_failure_keeps_serving(self):
        def fail():
            self.fetch.side_effect = OSError("off")
            return self.packet()
        self.run_main([self.packet(), fail, self.packet(), self.packet()])

    def test_fx_is_required_and_checked(self):
        for extra in ([], ["--fx", "0"], ["--fx", "nan"], ["--fx", "480", "--cx", "-1"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                live_follow.main(["--goal-m", "1.5", *extra])


class CopiedRepoTest(unittest.TestCase):
    def test_runs_from_a_copy_without_installing(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("following", "perception/booster8_perception"):
                shutil.copytree(ROOT / name, Path(directory) / name, ignore=shutil.ignore_patterns("__pycache__"))
            script = Path(directory) / "following/live_follow.py"
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            out = subprocess.check_output([sys.executable, str(script), "--help"], text=True, cwd="/", env=env)
            self.assertIn("--fx", out)
            code = ("import sys; sys.path.insert(0, sys.argv[1]); import live_follow, booster8_perception; "
                    "print(booster8_perception.__file__)")
            out = subprocess.check_output([sys.executable, "-c", code, str(script.parent)], text=True, cwd="/", env=env)
            self.assertTrue(Path(out.strip()).resolve().is_relative_to(Path(directory).resolve()), out)


class FakeTensor:
    """What __init__.py uses of a torch tensor."""

    def __init__(self, values):
        self.values = np.array(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class PolicySideTest(unittest.TestCase):
    """booster8_live_follow/__init__.py with booster_deploy replaced by stand-ins."""

    HEAD_YAW, HEAD_PITCH = 5, 2  # places in robot.data, unlike the policy's order

    def setUp(self):
        test = self

        class DynamicVelocityPolicy:
            def __init__(self, cfg, controller):
                self.controller = controller
                self.commands, self.head = VelocityCommandInput(**DEFAULT_LIMITS), HeadCommandInput()
                self.index = np.array([1, test.HEAD_YAW, test.HEAD_PITCH, 0, 3, 4])
                self.head_control = SimpleNamespace(index=np.array([1, 2]), default=np.array([.1, -.1]))

            def reset(self):
                self.commands.reset()
                self.head.reset()

            def command(self, t):
                return self.commands.step(DT)

        self.registered = {}
        names = ("booster_deploy", "booster_deploy.utils", "booster_deploy.utils.isaaclab",
                 "booster_deploy.utils.isaaclab.configclass", "booster_deploy.utils.registry",
                 "tasks", "tasks.booster8_deploy")
        modules = {name: types.ModuleType(name) for name in names}
        modules["booster_deploy.utils.isaaclab.configclass"].configclass = lambda cls: cls
        modules["booster_deploy.utils.registry"].register_task = self.registered.__setitem__
        deploy = modules["tasks.booster8_deploy"]
        deploy.DynamicVelocityPolicy = DynamicVelocityPolicy
        deploy.DynamicVelocityPolicyCfg = deploy.DynamicVelocityTaskCfg = object
        self.brain = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(self.brain.close)
        self.brain.bind(("127.0.0.1", 0))
        env = {k: v for k, v in os.environ.items() if k != "B8_FOLLOW_LAPTOP"}
        env["B8_FOLLOW_PORT"] = str(self.brain.getsockname()[1])
        patches = [mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, env, clear=True)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        for name in [n for n in sys.modules if n.startswith("booster8_live_follow")]:
            del sys.modules[name]  # patch.dict puts sys.modules back afterwards
        import booster8_live_follow
        self.data = SimpleNamespace(joint_pos=FakeTensor(np.zeros(6)), joint_vel=FakeTensor(np.zeros(6)),
                                    root_quat_w=FakeTensor([1, 0, 0, 0]), root_ang_vel_b=FakeTensor(np.zeros(3)))
        controller = SimpleNamespace(robot=SimpleNamespace(data=self.data))
        self.policy = quiet(booster8_live_follow.LivePolicy, None, controller)
        self.addCleanup(self.policy.link.close)
        self.t = 0.
        self.policy.link.clock = self.policy.reading_age.clock = lambda: self.t
        self.policy.reset()

    def poll(self):
        self.t += .5
        self.policy.command(0.)
        self.brain.settimeout(1)
        packet, self.addr = next_poll(self.brain, "127.0.0.1")
        return parse_poll(packet), packet

    def test_registered_with_loopback_by_default(self):
        self.assertIn("booster8_live_follow", self.registered)
        self.assertEqual(self.policy.link.peer[0], "127.0.0.1")

    def test_readings(self):
        self.data.joint_pos.values[:] = [9, 9, .2, 9, 9, .5]
        for yaw in (.7, -3., 3.1):
            self.data.root_quat_w.values[:] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            r = self.poll()[0].readings
            self.assertAlmostEqual(r.measured_head_yaw, .5 - .1, places=6)  # from the default pose
            self.assertAlmostEqual(r.measured_head_pitch, .2 + .1, places=6)
            self.assertAlmostEqual(r.measured_body_yaw, yaw, places=6)

    def test_yaw_of_a_tilted_body(self):
        yaw, pitch = 1.2, .3
        cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        self.assertAlmostEqual(protocol.yaw_from_quat((cy * cp, -sy * sp, cy * sp, sy * cp)), yaw)

    def test_age_advances_only_while_frozen(self):
        self.assertEqual(self.poll()[0].readings.age, math.inf)
        self.data.joint_vel.values[0] += .1
        self.assertEqual(self.poll()[0].readings.age, 0)
        self.assertAlmostEqual(self.poll()[0].readings.age, .5)
        self.assertAlmostEqual(self.poll()[0].readings.age, 1.)

    def test_reply_reaches_commands_and_head(self):
        _, packet = self.poll()
        self.policy.commands.clock = self.policy.head.clock = lambda: self.t
        self.brain.sendto(reply_to(packet, Decision("found", yaw=.6), .4, .1), self.addr)
        self.policy.command(0.)
        self.assertAlmostEqual(self.policy.commands.target[2], .6, places=6)
        self.assertEqual(tuple(self.policy.head._target), (.4, .1))

    def test_reset_renews_session_and_age(self):
        self.poll()
        self.data.joint_vel.values[0] += .1
        first = self.poll()[0]
        self.assertEqual(first.readings.age, 0)
        self.policy.reset()
        second = self.poll()[0]
        self.assertNotEqual(second.session, first.session)
        self.assertEqual(second.readings.age, math.inf)


class MonitorTest(unittest.TestCase):
    def test_feeds_plausible_readings_and_shows_head_angles(self):
        """A real brain answers the monitor with a left turn and a head target."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        polls, t = [], 0.

        def sleep(seconds):
            nonlocal t
            t += seconds
            sock.settimeout(0)
            try:
                packet, addr = sock.recvfrom(256)
            except BlockingIOError:
                pass
            else:
                polls.append(parse_poll(packet))
                sock.sendto(reply_to(packet, Decision("x", yaw=.5), .3, .1), addr)
            if t > 2:
                raise KeyboardInterrupt

        argv = ["monitor_live.py", "--port", str(sock.getsockname()[1])]
        link = lambda *args: PolicyLink(*args, clock=lambda: t)
        commands = lambda **kw: VelocityCommandInput(**kw, clock=lambda: t)
        head = lambda: HeadCommandInput(clock=lambda: t)
        with mock.patch.object(sys, "argv", argv), mock.patch("time.sleep", sleep), \
                mock.patch.object(monitor_live, "PolicyLink", link), \
                mock.patch.object(monitor_live, "VelocityCommandInput", commands), \
                mock.patch.object(monitor_live, "HeadCommandInput", head), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            monitor_live.main()
        self.assertIn("head=active head_yaw=+0.30 head_pitch=+0.10", out.getvalue())
        first, last = polls[0].readings, polls[-1].readings
        self.assertEqual(first, STILL)
        self.assertEqual((last.measured_head_yaw, last.measured_head_pitch, last.age), (.3, .1, 0))
        self.assertGreater(last.measured_body_yaw, .6)


class Sim:
    """Brain and policy side over loopback UDP at 50 Hz, with a robot and people that answer the commands.

    Checks on every step that velocity comes from one source, and that the head moves only with
    the body still except in Found.
    """

    def __init__(self, test, camera_fx, brain_fx=None, latency=.1):
        self.test, self.latency = test, latency
        self.camera_fx, self.brain_fx = camera_fx, brain_fx or camera_fx
        self.t = 100.
        clock = lambda: self.t
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        test.addCleanup(self.sock.close)
        self.link = PolicyLink("127.0.0.1", self.sock.getsockname()[1], clock=clock)
        test.addCleanup(self.link.close)
        self.cmd = VelocityCommandInput(**DEFAULT_LIMITS, clock=clock)
        self.head_input = HeadCommandInput(clock=clock)
        self.reading_age = ReadingAge(clock)
        self.x = self.y = self.vx = 0.
        self.yaw, self.rate = 0., 0.  # yaw unwrapped
        self.head = 0.
        self.raw = np.zeros(3)
        self.people = {}  # track ID: (x, y)
        self.camera_off = self.frozen = self.brain_dead = False
        self.drop_polls = self.drop_replies = 0
        self.jobs = []  # polls the brain is working on: (due, received, packet, addr)
        self.state = State.WAIT  # of the last reply that reached the policy
        self.sent = {}  # nonce: state
        self.states = []
        self.slack = 1e-9  # head motion allowed while the body moves
        self.start_brain()

    def start_brain(self):
        self.brain = Brain(Follower(goal_m=1.5), self.brain_fx, clock=lambda: self.t)
        self.follower_calls = 0
        update = self.brain.follower.update

        def counted(*args):
            self.follower_calls += 1
            self.followed = update(*args)
            return self.followed

        self.brain.follower.update = counted

    @property
    def heading(self):
        return wrap(self.yaw)

    def place(self, track_id, bearing, distance=2.2):
        a = self.yaw + bearing
        self.people[track_id] = self.x + distance * math.cos(a), self.y + distance * math.sin(a)

    def observe(self):
        if self.camera_off:
            raise OSError("camera off")
        seen = []
        for track_id, (px, py) in self.people.items():
            dx, dy = px - self.x, py - self.y
            bearing = wrap(math.atan2(dy, dx) - self.yaw - self.head)
            if abs(bearing) < 1.2 and 0 <= (u := WIDTH / 2 - self.camera_fx * math.tan(bearing)) <= WIDTH:
                w, h = 40, 300 * 2. / (math.hypot(dx, dy) * math.cos(bearing))
                seen.append(Detection(0, "person", .9, (max(0., u - w), 240 - h / 2, min(WIDTH, u + w), 240 + h / 2),
                                      track_id, distance_m=math.hypot(dx, dy) * math.cos(bearing)))
        return seen, WIDTH, HEIGHT

    def brain_tick(self):
        if self.link.pending is not None and self.link.sent == self.t:  # it has just polled
            self.sock.settimeout(1)
            packet, addr = next_poll(self.sock, "127.0.0.1")
            if self.drop_polls:
                self.drop_polls -= 1
            elif not self.brain_dead:
                self.jobs.append((self.t + self.latency, self.t, packet, addr))
        while self.jobs and self.jobs[0][0] <= self.t:
            _, received, packet, addr = self.jobs.pop(0)
            calls = self.follower_calls
            reply, decision = quiet(self.brain.answer, packet, received, self.observe)
            out = self.brain.out
            _, nonce, vx, yaw, head_yaw, head_pitch = REPLY.unpack(reply)
            # Velocity from exactly one source, head always from the search.
            t = self.test
            t.assertEqual((head_yaw, head_pitch), (out.head_yaw, out.head_pitch))
            if self.follower_calls > calls:
                t.assertIs(out.state, State.TRACK)
                t.assertEqual((out.yaw_rate, out.vx), (0, 0))
                t.assertEqual((vx, yaw), (self.followed.vx, self.followed.yaw))
                t.assertEqual((head_yaw, head_pitch), (0, 0))
            else:
                t.assertEqual((vx, yaw), (0, 0 if out.state is State.TRACK else out.yaw_rate))
            self.sent[nonce] = out.state
            if not self.states or self.states[-1] is not out.state:
                self.states.append(out.state)
            if self.drop_replies:
                self.drop_replies -= 1
            else:
                self.sock.sendto(reply, addr)

    def step(self):
        self.t = round(self.t + DT, 6)
        if not self.frozen:
            self.raw = np.array([self.head, self.heading, self.t])  # the third one always changes
        pending, before = self.link.pending, self.head_input.angles
        self.link.update(self.cmd, self.head_input,
                         Readings(float(self.raw[0]), 0., float(self.raw[1]), self.reading_age.update(self.raw)))
        if pending in self.sent and self.link.pending != pending:
            self.state = self.sent[pending]
        vx, vy, yaw = (float(v) for v in self.cmd.step(DT))
        angles = self.head_input.step(DT)
        moved = np.abs(angles - before).max()
        if moved > 1e-9 and self.state is not State.FOUND and (
                abs(self.rate) > .1 or abs(self.vx) > .03 or abs(yaw) > .1 or vx > .03):
            self.slack -= moved
            self.test.assertGreaterEqual(self.slack, 0, f"head moved with the body in {self.state}")
        self.test.assertTrue(vy == 0 and 0 <= vx <= .2 + 1e-6 and abs(yaw) <= .6 + 1e-6)
        self.brain_tick()
        self.vx += (vx - self.vx) * DT / .2
        self.rate += (yaw - self.rate) * DT / .2
        self.yaw += self.rate * DT
        self.x += self.vx * math.cos(self.yaw) * DT
        self.y += self.vx * math.sin(self.yaw) * DT
        self.head += (angles[0] - self.head) * DT / .1

    def run(self, seconds):
        for _ in range(round(seconds / DT)):
            self.step()

    def until(self, *states, timeout=120.):
        end = self.t + timeout
        while self.t < end:
            self.step()
            if self.brain.out is not None and self.brain.out.state in states:
                return self.brain.out
        raise AssertionError(f"still {self.brain.out.state}, wanted {states}")

    def track(self, bearing=0., track_id=1):
        self.place(track_id, bearing)
        self.until(State.TRACK, timeout=10)
        return self

    def looks(self):
        """Step to the end of the head search. Returns the angles that the head rested at."""
        rested, target, steps = [], None, 0
        while self.brain.out.state is State.HEAD_SEARCH:
            self.step()
            steps = steps + 1 if self.brain.out.head_yaw == target and abs(self.head - target) < .1 else 0
            target = self.brain.out.head_yaw
            if steps == round(.5 / DT):  # dwell_s is 0.6
                rested.append(round(target, 6))
        return rested

    def turning(self):
        end = self.t + 60
        while not (self.brain.out.state is State.BODY_SEARCH and abs(self.rate) > .3):
            self.until(State.BODY_SEARCH)
            self.test.assertLess(self.t, end)
        return self


class ClosedLoop:
    fx = None  # of the camera

    def sim(self, **kwargs):
        return Sim(self, self.fx, **kwargs)

    def test_follow_lose_search_turn_find_and_follow_again(self):
        for latency in (.04, .1, .2, .3):
            for side in (1, -1):
                with self.subTest(latency=latency, side=side):
                    s = self.sim(latency=latency).track()
                    s.place(1, side * .35, 3.5)
                    start = s.x, s.y
                    s.run(3)
                    self.assertGreater(math.hypot(s.x - start[0], s.y - start[1]), .2)  # it walks to them
                    self.assertIs(s.state, State.TRACK)
                    s.place(1, side * .5)
                    s.run(.3)
                    s.people.clear()
                    lost = s.t
                    s.until(State.WAIT, timeout=2)
                    s.until(State.HEAD_SEARCH)
                    self.assertAlmostEqual(s.t - lost, 10, delta=.9)
                    heads, body = [], s.yaw
                    while s.brain.out.state is State.HEAD_SEARCH:
                        s.step()
                        heads.append(side * s.head)
                    self.assertAlmostEqual(max(heads), .8, delta=.1)
                    self.assertAlmostEqual(min(heads), -.8, delta=.1)
                    self.assertLess(int(np.argmax(heads)), int(np.argmin(heads)))  # last seen side first
                    self.assertAlmostEqual(s.yaw, body, delta=.01)
                    s.until(State.HEAD_SEARCH)  # after the body turn
                    self.assertAlmostEqual(side * (s.yaw - body), math.pi / 2, delta=.5)  # up to a reply interval too far
                    s.place(1, side * .5)
                    s.until(State.FOUND, timeout=20)
                    s.until(State.TRACK, timeout=20)
                    s.run(2)
                    self.assertIs(s.state, State.TRACK)
                    self.assertAlmostEqual(wrap(math.atan2(s.people[1][1] - s.y, s.people[1][0] - s.x) - s.yaw), 0,
                                           delta=.25)
                    # With slow replies, Coast can pass within one of them.
                    self.assertEqual([state for state in s.states if state is not State.COAST],
                                     [State.WAIT, State.TRACK, State.WAIT, State.HEAD_SEARCH, State.BODY_SEARCH,
                                      State.HEAD_SEARCH, State.FOUND, State.TRACK])

    def test_head_search_rests_at_all_five_angles(self):
        for latency in (.1, .2):
            for side in (1, -1):
                with self.subTest(latency=latency, side=side):
                    s = self.sim(latency=latency).track()
                    s.place(1, side * .5)
                    s.run(.3)
                    s.people.clear()
                    s.until(State.HEAD_SEARCH)
                    self.assertEqual(s.looks(), [side * a for a in (0, .4, .8, -.4, -.8)])

    def test_different_person_resumes_with_new_id(self):
        s = self.sim().track()
        s.people.clear()
        s.until(State.HEAD_SEARCH)
        s.place(5, .6)
        self.assertEqual(s.until(State.TRACK).target_id, 5)
        s.run(1)
        self.assertEqual(s.brain.follower.target_id, 5)
        self.assertIs(s.state, State.TRACK)

    def test_give_up_then_operator_reset(self):
        s = self.sim().track()
        s.people.clear()
        s.until(State.GIVE_UP, timeout=150)
        s.run(2)
        self.assertEqual(tuple(s.cmd.command), (0, 0, 0))
        self.assertAlmostEqual(s.head, 0, delta=.01)
        s.place(2, .2)
        s.run(10)
        self.assertIs(s.state, State.GIVE_UP)  # not even with someone in view
        s.brain.reset()
        self.assertEqual(s.until(State.TRACK, timeout=10).target_id, 2)

    def restart_policy(self, s):
        # What LivePolicy.reset() and HeadControl.reset() do.
        s.cmd.reset()
        s.head_input.reset()
        s.link.reset()
        s.reading_age.reset()
        s.rate = s.vx = s.head = 0.

    def test_policy_restart_during_a_search_turn(self):
        for drop_polls in (0, 1):
            with self.subTest(drop_polls=drop_polls):
                s = self.sim().track()
                s.people.clear()
                s.turning()
                self.restart_policy(s)
                s.drop_polls = drop_polls  # losing a poll does not lose the restart
                for _ in range(round(9.5 / DT)):
                    s.step()
                    self.assertEqual(float(s.cmd.command[2]), 0)
                self.assertIs(s.brain.out.state, State.WAIT)
                s.until(State.BODY_SEARCH)

    def test_policy_restart_during_a_look_does_not_swing_the_head(self):
        for frozen in (False, True):
            for drop_polls in (0, 1):
                with self.subTest(frozen=frozen, drop_polls=drop_polls):
                    s = self.sim().track()
                    s.people.clear()
                    s.until(State.HEAD_SEARCH)
                    while abs(s.brain.out.head_yaw) < .8 or abs(s.head) < .75:
                        s.step()
                    s.frozen = frozen  # at the old head angle
                    self.restart_policy(s)
                    s.drop_polls = drop_polls
                    for _ in range(round(9.5 / DT)):
                        s.step()
                        self.assertAlmostEqual(s.head, 0)
                    self.assertIs(s.brain.out.state, State.WAIT)
                    s.frozen = False
                    s.until(State.BODY_SEARCH)

    def test_frozen_readings(self):
        for setup in ("track", "turn"):
            with self.subTest(setup):
                s = self.sim()
                s.track().place(1, 0., 4.)
                s.run(1)
                self.assertGreater(s.vx, .1)
                if setup == "turn":
                    s.people.clear()
                    s.turning()
                s.frozen = True
                s.run(1.2)
                self.assertTrue(s.brain.out.stale)
                self.assertIsNot(s.brain.out.state, State.TRACK)
                for _ in range(100):
                    s.step()
                    self.assertEqual(tuple(s.cmd.command), (0, 0, 0))
                s.frozen = False
                if setup == "track":
                    s.until(State.TRACK, timeout=10)
                else:
                    s.until(State.HEAD_SEARCH, timeout=20)

    def test_camera_failure(self):
        s = self.sim().track()
        s.place(1, 0., 4.)
        s.run(1)
        s.camera_off = True
        s.run(1)
        for _ in range(100):
            s.step()
            self.assertEqual(tuple(s.cmd.command), (0, 0, 0))
        self.assertTrue(s.brain.out.stale)
        s.camera_off = False
        s.until(State.TRACK, timeout=10)

    def test_brain_death_stops_and_centers(self):
        for setup in ("track", "turn", "look"):
            with self.subTest(setup):
                s = self.sim().track()
                s.place(1, 0., 4.)
                s.run(1)
                if setup != "track":
                    s.people.clear()
                    s.turning() if setup == "turn" else s.until(State.HEAD_SEARCH)
                    while setup == "look" and abs(s.head) < .7:
                        s.step()
                s.brain_dead, s.jobs = True, []
                s.run(2)
                for _ in range(50):
                    s.step()
                    self.assertEqual(tuple(s.cmd.command), (0, 0, 0))
                    self.assertEqual(tuple(s.head_input.angles), (0, 0))
                self.assertAlmostEqual(s.head, 0, delta=.01)

    def test_one_lost_reply_does_not_interrupt_a_look(self):
        s = self.sim(latency=.04).track()
        s.people.clear()
        s.until(State.HEAD_SEARCH)
        while s.head < .75 and s.head > -.75:
            s.step()
        side = math.copysign(1, s.head)
        s.run(.1)
        s.drop_replies = 1
        for _ in range(25):
            s.step()
            self.assertGreater(side * s.head_input.angles[0], .7)

    def test_late_replies_are_dropped_and_stop_the_robot(self):
        s = self.sim().track()
        s.place(1, 0., 4.)
        s.run(1)
        s.latency = WINDOW + .1
        s.run(1.2)
        for _ in range(200):
            s.step()
            self.assertEqual(tuple(s.cmd.command), (0, 0, 0))
            self.assertEqual(tuple(s.head_input.angles), (0, 0))
        s.latency = .1
        s.run(8)
        self.assertIs(s.state, State.TRACK)

    def test_random_losses(self):
        """Whole search with lost polls, lost replies and slow frames. Never two sources, never both moving."""
        for seed in range(6):
            with self.subTest(seed):
                rng = random.Random(seed)
                s = self.sim().track()
                s.people.clear()
                while not (State.HEAD_SEARCH in s.states and State.BODY_SEARCH in s.states[:-1]):
                    self.assertLess(s.t, 300)
                    s.latency = rng.choice([.04, .1, .1, .2, .5])
                    s.drop_polls, s.drop_replies = int(rng.random() < .1), int(rng.random() < .1)
                    s.run(.5)
                s.place(3, .5)
                while s.state is not State.TRACK:
                    self.assertLess(s.t, 500)
                    s.drop_polls, s.drop_replies = int(rng.random() < .1), int(rng.random() < .1)
                    s.run(.5)
                self.assertEqual(s.brain.follower.target_id, 3)

    def test_wrong_fx_never_breaks_the_motion_rules(self):
        """The rules are checked on every step; whether it finds the person is not."""
        for factor in (.7, 1.3):
            for side in (1, -1):
                with self.subTest(factor=factor, side=side):
                    s = self.sim(brain_fx=self.fx * factor)
                    s.place(1, 0.)
                    s.run(8)
                    s.place(1, side * .4, 3.)
                    s.run(8)
                    s.people.clear()
                    s.until(State.HEAD_SEARCH)
                    s.place(1, side * 1.3)  # beyond what the centered camera sees
                    s.run(20)
                    s.people.clear()
                    s.run(30)
                    s.place(2, -side * .5)
                    s.run(30)


class ClosedLoop90DegreeCameraTest(ClosedLoop, unittest.TestCase):
    fx = 320.


class ClosedLoop73DegreeCameraTest(ClosedLoop, unittest.TestCase):
    fx = 432.


if __name__ == "__main__":
    unittest.main()
