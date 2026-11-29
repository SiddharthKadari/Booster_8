"""Tests for the head command input and its path into the head joint targets and the policy's observation.

Run with the velocity command tests; see test_velocity_command.py for the dependencies.
"""
import contextlib
import importlib.util
import io
import math
import sys
import threading
import unittest
from unittest import mock

import numpy as np

from test_velocity_command import (CHECKPOINT, DT, ROOT, FakeClock, _booster_deploy, _onnxruntime,  # noqa: F401
                                   requires)  # also puts deploy/booster8_deploy on sys.path
from head_command import DEFAULT_HEAD_LIMITS, DEFAULT_HEAD_RATE, HeadCommandInput, HeadControl
from velocity_command import ACTIVE, DEFAULT_TIMEOUT_S, STOPPED, TIMEOUT, WAITING

RATE_STEP = DEFAULT_HEAD_RATE * DT + 1e-12  # float64 rounding of the last addition


def run(head, seconds, clock=None):
    for _ in range(round(seconds / DT)):
        if clock is not None:
            clock.t += DT
        out = head.step(DT)
    return out


class HeadCommandInputTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.head = HeadCommandInput(clock=self.clock)

    def test_defaults(self):
        self.assertEqual(DEFAULT_HEAD_LIMITS, dict(yaw_max=0.8, pitch_min=-0.2, pitch_max=0.5))
        self.assertEqual((self.head.yaw_max, self.head.pitch_min, self.head.pitch_max), (0.8, -0.2, 0.5))
        self.assertEqual((self.head.max_rate, self.head.timeout_s), (1.0, 0.5))

    def test_centered_until_first_command(self):
        np.testing.assert_array_equal(self.head.step(DT, start=(0.3, 0.3)), [0, 0])
        self.assertEqual(self.head.status, WAITING)
        self.assertFalse(self.head.engaged)

    def test_limits_hold_exactly(self):
        for sent, expected in [((2, 2), (0.8, 0.5)), ((-2, -2), (-0.8, -0.2)), ((0.3, -0.1), (0.3, -0.1)),
                               (("0.1", np.float32(0.25)), (0.1, 0.25))]:
            self.assertEqual(tuple(self.head.set(*sent)), expected)
            self.assertEqual(tuple(run(self.head, 2.0)), expected)

    def test_rate_limit(self):
        previous = np.zeros(2)
        for target in [(0.8, 0.5), (-0.8, -0.2), (0.0, 0.0)]:
            self.head.set(*target)
            for _ in range(100):
                out = self.head.step(DT)
                self.assertLessEqual(np.abs(out - previous).max(), RATE_STEP)
                previous = out
            np.testing.assert_array_equal(out, target)

    def check_centers(self, status):
        previous = self.head.angles
        for _ in range(45):
            out = self.head.step(DT)
            self.assertEqual(self.head.status, status)
            self.assertLessEqual(np.abs(out - previous).max(), RATE_STEP)
            self.assertTrue((np.abs(out) <= np.abs(previous)).all())
            previous = out
        np.testing.assert_array_equal(out, [0, 0])

    def test_timeout_centers_and_new_command_resumes(self):
        self.head.set(0.8, 0.5)
        run(self.head, 1.0)
        self.head.set(0.8, 0.5)
        np.testing.assert_array_equal(run(self.head, 0.48, self.clock), [0.8, 0.5])
        self.assertEqual(self.head.status, ACTIVE)
        self.clock.t += 2 * DT
        self.check_centers(TIMEOUT)
        self.head.set(0.4, 0.1)
        np.testing.assert_array_equal(run(self.head, 0.5), [0.4, 0.1])

    def test_regular_updates_never_time_out(self):
        for _ in range(100):
            self.head.set(0.3, 0.0)
            run(self.head, 0.1, self.clock)
            self.assertEqual(self.head.status, ACTIVE)

    def test_stop_centers_until_next_set(self):
        self.head.set(-0.8, 0.5)
        run(self.head, 1.0)
        self.head.stop()
        self.check_centers(STOPPED)
        run(self.head, 1.0, self.clock)
        self.assertEqual(self.head.status, STOPPED)  # does not time out into anything else

    def test_reset_forgets_command(self):
        self.head.set(0.8, 0.5)
        run(self.head, 1.0)
        self.head.reset()
        self.assertEqual((self.head.status, self.head.engaged), (WAITING, False))
        np.testing.assert_array_equal(self.head.step(DT), [0, 0])

    def test_invalid_commands_raise_and_center(self):
        for bad in [(math.nan, 0), (0, math.nan), (math.inf, 0), (0, -math.inf), ("left", 0), (None, 0), ([0.1], 0)]:
            with self.subTest(bad=bad):
                self.head.reset()
                self.head.set(0.8, 0.5)
                run(self.head, 1.0)
                with self.assertRaises(ValueError):
                    self.head.set(*bad)
                self.check_centers(STOPPED)

    def test_rejects_bad_configuration(self):
        for kwargs in [dict(yaw_max=-0.1), dict(yaw_max=math.nan), dict(pitch_min=0.1), dict(pitch_max=-0.1),
                       dict(timeout_s=0.0), dict(max_rate=0.0), dict(max_rate=math.inf)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HeadCommandInput(**kwargs)

    def test_concurrent_writer_and_policy_reader(self):
        """A search thread calling set() while the policy thread steps: outputs never leave the limits."""
        head = HeadCommandInput(timeout_s=10.0, max_rate=1e6)
        done = threading.Event()

        def writer():
            rng = np.random.default_rng(0)
            while not done.is_set():
                head.set(*rng.uniform(-1, 1, 2))

        thread = threading.Thread(target=writer)
        thread.start()
        try:
            outputs = np.array([head.step(DT) for _ in range(5000)])
        finally:
            done.set()
            thread.join()
        self.assertTrue((np.abs(outputs[:, 0]) <= 0.8).all())
        self.assertTrue((outputs[:, 1] >= -0.2).all() and (outputs[:, 1] <= 0.5).all())


class FakePolicy:
    """K1Policy stand-in with the head joints at unusual indices; head targets wander like a real policy's."""

    joint_names = ["Left_Knee_Pitch", "Head_Pitch", "Right_Knee_Pitch", "Head_Yaw"]
    default_joint_pos = np.array([0.8, 0.05, 0.8, -0.1], dtype=np.float32)

    def __init__(self):
        self.seen, self.raw = [], []

    def step(self, ang_vel_b, quat_wxyz, joint_pos, joint_vel, command):
        self.seen.append((np.array(joint_pos), np.array(joint_vel)))
        k = len(self.raw)
        wobble = np.array([0.1, 0.06, -0.1, -0.06]) + 0.02 * np.sin(0.1 * k + np.arange(4))
        self.raw.append((self.default_joint_pos + wobble).astype(np.float32))
        return self.raw[-1].copy()


class HeadControlTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.head = HeadCommandInput(clock=self.clock)
        self.policy = FakePolicy()
        self.control = HeadControl(self.policy, self.head)
        self.joint_pos = np.array([0.7, 0.07, 0.9, -0.08], dtype=np.float32)
        self.joint_vel = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        self.targets = []

    def step(self, steps=1):
        for _ in range(steps):
            self.clock.t += DT
            self.targets.append(self.control.step(DT, np.zeros(3), np.array([1, 0, 0, 0]), self.joint_pos,
                                                  self.joint_vel, np.zeros(3)))
        return self.targets[-1]

    def masked(self):
        """What the policy saw on the last step: True masked, False measured, anything else fails."""
        pos, vel = self.policy.seen[-1]
        masked_pos, masked_vel = self.joint_pos.copy(), self.joint_vel.copy()
        masked_pos[[1, 3]], masked_vel[[1, 3]] = self.policy.default_joint_pos[[1, 3]], 0.0
        if np.array_equal(pos, masked_pos) and np.array_equal(vel, masked_vel):
            return True
        np.testing.assert_array_equal(pos, self.joint_pos)
        np.testing.assert_array_equal(vel, self.joint_vel)
        return False

    def check_no_jump(self):
        # Never faster than the rate limit plus the policy's own motion (0.02 * 0.1 rad per step).
        steps = np.abs(np.diff(np.array(self.targets)[:, [1, 3]], axis=0))
        self.assertLessEqual(steps.max(), DEFAULT_HEAD_RATE * DT + 0.002 + 1e-6)

    def test_joints_found_by_name(self):
        np.testing.assert_array_equal(self.control.index, [3, 1])
        self.policy.joint_names = ["Left_Knee_Pitch", "Head_Pitch"]
        with self.assertRaisesRegex(ValueError, "Head_Yaw"):
            HeadControl(self.policy, self.head)

    def test_nothing_changes_without_a_command(self):
        for prepare in (lambda: None, self.head.stop):
            prepare()
            for _ in range(50):
                np.testing.assert_array_equal(self.step(), self.policy.raw[-1])
                self.assertFalse(self.masked())

    def test_only_head_targets_change_and_are_relative_to_default(self):
        self.head.set(0.4, 0.3)
        self.step(20)
        self.head.set(0.4, 0.3)
        targets = self.step(20)
        np.testing.assert_array_equal(targets[[0, 2]], self.policy.raw[-1][[0, 2]])
        np.testing.assert_allclose(targets[[1, 3]], [0.05 + 0.3, -0.1 + 0.4], atol=1e-6)
        np.testing.assert_array_equal(self.joint_pos, np.array([0.7, 0.07, 0.9, -0.08], np.float32))  # not written to

    def test_masked_exactly_while_active_or_not_centered(self):
        self.step(5)
        self.assertFalse(self.masked())
        self.head.set(0.8, 0.2)
        for _ in range(25):  # up to the timeout; 0.5 s at 1 rad/s reaches 0.5 rad
            self.step()
            self.assertTrue(self.masked())
        for _ in range(100):
            self.step()
            if not self.head.angles.any():
                break
            self.assertTrue(self.masked())
        self.assertFalse(self.masked())  # target centered and the measured head is at center: handed back
        self.assertEqual(self.head.status, TIMEOUT)

    def test_masked_until_the_measured_head_is_centered(self):
        self.head.set(0.1, 0.0)
        self.step(60)  # command timed out and the target is back at center
        self.head.set(0.0, 0.0)
        self.step()
        self.assertTrue(self.masked())  # active at center is still active
        self.joint_pos[3] = 0.3  # 0.4 rad off center: something holds the head
        self.step(100)
        self.assertTrue(self.masked())
        self.assertAlmostEqual(float(self.targets[-1][3]), -0.1, places=6)
        self.joint_pos[3], self.joint_vel[3] = -0.1, 2.0  # passing through center
        self.step()
        self.assertTrue(self.masked())
        self.joint_vel[3] = 0.0
        self.step()
        self.assertFalse(self.masked())

    def test_take_over_and_hand_back_without_a_jump(self):
        self.step(30)  # policy holds its head about 0.06 rad off the default pose
        for end in (self.head.stop, lambda: None):  # explicit stop, then timeout
            for _ in range(12):
                self.head.set(0.8, 0.5)
                self.step(5)
            end()
            self.step(120)
            self.assertFalse(self.head.engaged)
            np.testing.assert_array_equal(self.targets[-1], self.policy.raw[-1])  # fully the policy's again
        self.check_no_jump()

    def test_first_step_takes_over_from_the_default_pose(self):
        self.head.set(0.8, 0.5)
        np.testing.assert_allclose(self.step()[[1, 3]] - self.policy.default_joint_pos[[1, 3]], [0.02, 0.02], atol=1e-6)

    def test_command_during_hand_back(self):
        self.head.set(0.0, 0.0)
        self.step(5)
        self.head.stop()
        self.step()  # released: the hand-back starts at the target sent last
        self.assertFalse(self.head.engaged)
        self.assertTrue(self.control.residual.any())
        self.head.set(-0.5, 0.0)
        self.step(10)
        self.assertTrue(self.masked())
        self.assertFalse(self.control.residual.any())
        self.check_no_jump()

    def test_take_over_from_outside_the_limits_ramps_in(self):
        self.control.last = np.array([0.9, 0.0])
        self.head.set(0.8, 0.0)
        np.testing.assert_allclose([self.step()[3] + 0.1 for _ in range(6)], [.88, .86, .84, .82, .8, .8], atol=1e-6)

    def test_reset(self):
        self.head.set(0.8, 0.5)
        self.step(20)
        self.control.reset()
        np.testing.assert_array_equal(self.step(), self.policy.raw[-1])
        self.assertFalse(self.masked())


@requires(_onnxruntime() and _booster_deploy(),
          "needs onnxruntime and booster_deploy on PYTHONPATH (see test_velocity_command.py)")
class HeadTaskTest(unittest.TestCase):
    """booster8_dynamic_velocity routes head_provider's commands to the two head joints, with the real ONNX."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "deploy"))
        import booster8_deploy  # noqa: F401
        import torch
        from booster_deploy.controllers.base_controller import BoosterRobot
        from booster_deploy.utils.registry import get_task
        cls.BoosterRobot, cls.get_task, cls.torch = BoosterRobot, staticmethod(get_task), torch

    def make_policy(self, task="booster8_dynamic_velocity", **overrides):
        """Returns the policy, its controller, and the list its 75-value ONNX observations land in."""
        cfg = self.get_task(task).copy()
        cfg.policy.checkpoint_path = str(CHECKPOINT)
        for key, value in overrides.items():
            setattr(cfg.policy, key, value)
        robot = self.BoosterRobot(cfg.robot)
        robot.data.root_quat_w[:] = self.torch.tensor([1.0, 0, 0, 0])
        controller = type("C", (), {"cfg": cfg, "robot": robot, "stopped": False,
                                    "stop": lambda self: setattr(self, "stopped", True)})()
        policy = cfg.policy.constructor(cfg.policy, controller)
        policy.reset()
        seen = []
        run_onnx = policy.policy.session.run
        policy.policy.session = type("S", (), {"run": staticmethod(
            lambda names, feeds: (seen.append(next(iter(feeds.values()))[0].copy()), run_onnx(names, feeds))[1])})()
        return policy, controller, seen

    def move(self, *robots):
        """Same random joint state for every robot, near the default pose."""
        n = len(robots[0].default_joint_pos)
        pos, vel = 0.05 * self.torch.randn(n), 0.1 * self.torch.randn(n)
        for robot in robots:
            robot.data.joint_pos[:] = robot.default_joint_pos + pos
            robot.data.joint_vel[:] = vel

    def test_unchanged_without_a_head_command(self):
        """Exactly K1Policy.step() on the measured state, with and without an idle provider."""
        from k1_policy import K1Policy
        for provider in (None, lambda head: None):
            policy, controller, seen = self.make_policy(head_provider=provider)
            reference = K1Policy(CHECKPOINT)
            policy.commands.set(0.3, 0.0, 0.1)
            for _ in range(50):
                self.move(controller.robot)
                targets = policy.inference()
                data = controller.robot.data
                expected = reference.step(data.root_ang_vel_b.numpy(), data.root_quat_w.numpy(),
                                          data.joint_pos[policy.index].numpy(), data.joint_vel[policy.index].numpy(),
                                          policy.commands.command)
                np.testing.assert_array_equal(targets[policy.index].numpy(), expected)
                np.testing.assert_array_equal(seen[-1][6:28], data.joint_pos[policy.index].numpy()
                                              - reference.default_joint_pos)

    def test_provider_turns_only_the_head(self):
        attached = []
        policy, controller, seen = self.make_policy(head_provider=attached.append)
        self.assertIs(attached[0], policy.head)
        plain, plain_controller, plain_seen = self.make_policy()
        names = controller.robot.cfg.joint_names
        head_joints = [names.index("aahead_yaw_joint"), names.index("aahead_pitch_joint")]
        body = [i for i in range(22) if i not in head_joints]
        attached[0].set(2.0, 2.0)
        previous = np.zeros(2)
        for _ in range(60):
            policy.head.set(2.0, 2.0)
            self.move(controller.robot, plain_controller.robot)
            # The plain policy gets the masked state as if measured: all its body targets must match.
            for i in head_joints:
                plain_controller.robot.data.joint_pos[i] = plain_controller.robot.default_joint_pos[i]
                plain_controller.robot.data.joint_vel[i] = 0.0
            targets, plain_targets = policy.inference().numpy(), plain.inference().numpy()
            np.testing.assert_array_equal(seen[-1], plain_seen[-1])
            np.testing.assert_array_equal(targets[body], plain_targets[body])
            self.assertLessEqual(np.abs(targets[head_joints] - previous).max(), 0.02 + 1e-6)
            previous = targets[head_joints]
        np.testing.assert_allclose(previous, [0.8, 0.5], atol=1e-6)

    def test_reset_centers(self):
        policy, _, _ = self.make_policy()
        policy.head.set(0.8, 0.5)
        policy.inference()
        self.assertTrue(policy.head.engaged)
        policy.reset()
        policy.inference()
        self.assertFalse(policy.head.engaged)

    def test_task_defaults_match_sim(self):
        head = self.make_policy()[0].head
        self.assertEqual(dict(yaw_max=head.yaw_max, pitch_min=head.pitch_min, pitch_max=head.pitch_max),
                         DEFAULT_HEAD_LIMITS)
        self.assertEqual((head.max_rate, head.timeout_s), (DEFAULT_HEAD_RATE, DEFAULT_TIMEOUT_S))

    def test_fall_stop_while_head_is_commanded(self):
        policy, controller, _ = self.make_policy()
        policy.head.set(0.8, 0.0)
        policy.inference()
        self.assertFalse(controller.stopped)
        controller.robot.data.root_quat_w[:] = self.torch.tensor([0.7, 0.7, 0.0, 0.0])  # 90 deg roll
        policy.inference()
        self.assertTrue(controller.stopped)

    def test_walk_forward_has_no_head_input(self):
        policy, _, _ = self.make_policy("booster8_walk_forward")
        self.assertFalse(hasattr(policy, "head"))


@requires(all(importlib.util.find_spec(name) for name in ("mujoco", "mjlab", "booster_mjlab", "onnxruntime")),
          "needs mujoco, mjlab and onnxruntime (run through ./b8)")
class HeadScriptSimTest(unittest.TestCase):
    """`./b8 sim --head-script` scores what was commanded, so a lost head command is a FAIL."""

    def sim(self, *argv):
        """Returns the exit code, the ok column of the head segments, and stderr."""
        sys.path.insert(0, str(ROOT / "deploy"))
        import sim_walk_forward
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["sim_walk_forward.py", str(CHECKPOINT), *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as end:
            sim_walk_forward.main()
        _, _, table = out.getvalue().partition("  head segment ")
        rows = table.partition("  head yaw:")[0].splitlines()[1:]
        return end.exception.code, [row.split()[-1] for row in rows], err.getvalue()

    def test_held_commands_pass(self):
        # 0.83 s starts the later segments between two provider updates.
        self.assertEqual(self.sim("--head-script", "0.83:-; 3:0.8,0; 3:-0.8,0.2; 0.7:-; 3:2,0; 3:-")[:2],
                         (0, ["-", "yes", "yes", "-", "yes", "yes"]))

    def test_command_timeout_fails(self):
        self.assertEqual(self.sim("--head-script", "4:0.8,0", "--timeout", "0.05")[:2], (1, ["NO"]))

    def test_dropout_that_recovers_before_the_segment_ends_fails(self):
        send = HeadCommandInput.set

        def lossy(head, *angles):
            if not 1.0 <= head.clock() < 1.7:
                send(head, *angles)

        with mock.patch.object(HeadCommandInput, "set", lossy):
            self.assertEqual(self.sim("--head-script", "5:0.8,0; 3:-0.1,0")[:2], (1, ["NO", "yes"]))

    def test_command_that_never_reaches_head_control_fails(self):
        with mock.patch.object(HeadCommandInput, "set", lambda head, *angles: None):
            self.assertEqual(self.sim("--head-script", "4:0.8,0; 3:0,0; 3:-")[:2], (1, ["NO", "NO", "yes"]))

    def test_measured_head_that_does_not_follow_fails(self):
        step = HeadControl.step

        def stuck(control, *args):
            targets = step(control, *args)
            targets[control.index] = control.default
            return targets

        with mock.patch.object(HeadControl, "step", stuck):
            self.assertEqual(self.sim("--head-script", "4:0.8,0")[:2], (1, ["NO"]))

    def test_segments_too_short_to_reach_their_target_are_rejected(self):
        for script, needed in [("1.8:0.8,0", "1.8"), ("3:0.8,0; 2.5:-0.8,0", "2.6"), ("3:0.8,0; 0.1:-; 2.5:-0.8,0", "2.6"),
                               ("3:0,0.5; 1.5:0,0", "1.5"), ("1:0,0", "1")]:
            with self.subTest(script=script):
                code, rows, err = self.sim("--head-script", script)
                self.assertEqual((code, rows), (2, []))
                self.assertIn(f"needs more than {needed} s", err)


if __name__ == "__main__":
    unittest.main()
