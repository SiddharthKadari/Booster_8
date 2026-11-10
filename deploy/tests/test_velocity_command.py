"""Tests for the dynamic velocity command input and its path into K1Policy.step().

    ./b8 python -m unittest discover -s deploy/tests -v

The VelocityCommandInput tests need only numpy. The ONNX test needs onnxruntime
(./b8 adds it); the task test also needs booster_deploy on PYTHONPATH (its repo
root, the folder with booster_deploy/ and scripts/). Missing ones are skipped
with the reason, so "OK (skipped=N)" is not a full run. Before a PR, run them all;
B8_REQUIRE_ALL_TESTS=1 turns a missing dependency into an error instead of a skip:

    B8_REQUIRE_ALL_TESTS=1 PYTHONPATH=<booster_deploy> ./b8 python -m unittest discover -s deploy/tests -v
"""
from pathlib import Path
import math
import os
import sys
import threading
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy" / "booster8_deploy"))
from velocity_command import (  # noqa: E402
    ACTIVE, DEFAULT_LIMITS, DEFAULT_MAX_LIN_ACCEL, DEFAULT_MAX_YAW_ACCEL, DEFAULT_TIMEOUT_S, STOPPED, TIMEOUT,
    WAITING, ScriptedProvider, VelocityCommandInput, parse_script, scripted_command)

CHECKPOINT = ROOT / "checkpoints" / "hw3_ckpt2_tall.onnx"
DT = 0.02


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(clock=None, **kwargs):
    limits = dict(vx_forward_max=0.5, vx_backward_max=0.2, vy_max=0.2, yaw_rate_max=0.6, timeout_s=0.5,
                  max_lin_accel=1.0, max_yaw_accel=2.0)
    limits.update(kwargs)
    return VelocityCommandInput(**limits, clock=clock or FakeClock())


def run(commands, seconds, clock=None):
    """Step for `seconds` (advancing clock if given); returns the last output."""
    for _ in range(round(seconds / DT)):
        if clock is not None:
            clock.t += DT
        out = commands.step(DT)
    return out


class VelocityCommandInputTest(unittest.TestCase):
    def test_zero_until_first_command(self):
        commands = make()
        np.testing.assert_array_equal(commands.step(DT), [0, 0, 0])
        self.assertEqual(commands.status, WAITING)

    def test_clamps_each_axis_with_asymmetric_vx(self):
        commands = make()
        np.testing.assert_allclose(commands.set(2.0, 1.0, 3.0), [0.5, 0.2, 0.6])
        np.testing.assert_allclose(commands.set(-2.0, -1.0, -3.0), [-0.2, -0.2, -0.6])
        np.testing.assert_allclose(commands.set(0.3, -0.1, 0.25), [0.3, -0.1, 0.25], rtol=1e-6)

    def test_ramps_to_target_within_accel_limits(self):
        clock = FakeClock()
        commands = make(clock)
        commands.set(0.4, 0.0, -0.6)
        previous = np.zeros(3)
        for _ in range(10):
            out = commands.step(DT)
            self.assertLessEqual(abs(out[0] - previous[0]), 1.0 * DT + 1e-6)
            self.assertLessEqual(abs(out[2] - previous[2]), 2.0 * DT + 1e-6)
            previous = out
        out = run(commands, 0.4)  # 0.4 m/s at 1 m/s^2 and 0.6 rad/s at 2 rad/s^2 need < 0.4 s
        np.testing.assert_allclose(out, [0.4, 0.0, -0.6], atol=1e-6)
        self.assertEqual(commands.status, ACTIVE)

    def test_large_accel_steps_in_one_tick(self):
        commands = make(max_lin_accel=1e6, max_yaw_accel=1e6)  # infinite is rejected; large means "no ramp"
        commands.set(0.3, 0.1, 0.2)
        np.testing.assert_allclose(commands.step(DT), [0.3, 0.1, 0.2], rtol=1e-6)

    def test_timeout_ramps_to_zero_and_new_command_resumes(self):
        clock = FakeClock()
        commands = make(clock)
        commands.set(0.3, 0.0, 0.0)
        run(commands, 0.48, clock)  # just under timeout_s old: still active
        self.assertEqual(commands.status, ACTIVE)
        out = run(commands, 2 * DT, clock)
        self.assertEqual(commands.status, TIMEOUT)
        self.assertLess(out[0], 0.3)  # decelerating, not jumping
        self.assertGreater(out[0], 0.0)
        np.testing.assert_allclose(run(commands, 0.5, clock), [0, 0, 0], atol=1e-7)
        commands.set(0.2, 0.0, 0.0)
        self.assertEqual(run(commands, 0.3, clock)[0], np.float32(0.2))
        self.assertEqual(commands.status, ACTIVE)

    def test_regular_updates_never_time_out(self):
        clock = FakeClock()
        commands = make(clock)
        for _ in range(100):  # 10 Hz provider, 4 s
            commands.set(0.3, 0.0, 0.1)
            run(commands, 0.1, clock)
            self.assertEqual(commands.status, ACTIVE)

    def test_stop_ramps_to_zero_until_next_set(self):
        clock = FakeClock()
        commands = make(clock)
        commands.set(0.5, 0.0, 0.0)
        run(commands, 0.6)  # clock held: reach 0.5 without timing out
        commands.stop()
        out = commands.step(DT)
        self.assertEqual(commands.status, STOPPED)
        self.assertAlmostEqual(float(out[0]), 0.5 - 1.0 * DT, places=6)
        np.testing.assert_array_equal(run(commands, 0.6, clock), [0, 0, 0])
        self.assertEqual(commands.status, STOPPED)  # stop does not time out into anything else
        commands.set(0.1, 0.0, 0.0)
        commands.step(DT)
        self.assertEqual(commands.status, ACTIVE)

    def test_invalid_commands_raise_and_stop(self):
        for bad in [(math.nan, 0, 0), (0.2, math.inf, 0), (0.2, 0, -math.inf), ("fast", 0, 0), (None, 0, 0),
                    ([0.1], 0, 0)]:
            with self.subTest(bad=bad):
                clock = FakeClock()
                commands = make(clock)
                commands.set(0.3, 0.0, 0.0)
                run(commands, 0.4, clock)
                with self.assertRaises(ValueError):
                    commands.set(*bad)
                np.testing.assert_array_equal(run(commands, 0.5, clock), [0, 0, 0])
                self.assertEqual(commands.status, STOPPED)

    def test_numeric_strings_and_numpy_values_are_accepted(self):
        commands = make()
        np.testing.assert_allclose(commands.set("0.1", np.float64(0.05), np.float32(0.2)), [0.1, 0.05, 0.2], rtol=1e-6)

    def test_reset_forgets_command(self):
        clock = FakeClock()
        commands = make(clock)
        commands.set(0.3, 0.0, 0.0)
        run(commands, 0.4, clock)
        commands.reset()
        self.assertEqual(commands.status, WAITING)
        np.testing.assert_array_equal(commands.step(DT), [0, 0, 0])

    def test_rejects_bad_configuration(self):
        for kwargs in [dict(vx_forward_max=-0.1), dict(vy_max=math.nan), dict(timeout_s=0.0),
                       dict(max_lin_accel=math.inf)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make(**kwargs)

    def test_concurrent_writer_and_policy_reader(self):
        """A tracker thread calling set() while the policy thread steps: outputs stay finite and in limits."""
        commands = VelocityCommandInput(0.5, 0.2, 0.2, 0.6, timeout_s=10.0, max_lin_accel=1e6, max_yaw_accel=1e6)
        done = threading.Event()

        def writer():
            rng = np.random.default_rng(0)
            while not done.is_set():
                commands.set(*rng.uniform(-1, 1, 3))

        thread = threading.Thread(target=writer)
        thread.start()
        try:
            outputs = np.array([commands.step(DT) for _ in range(20000)])
        finally:
            done.set()
            thread.join()
        self.assertTrue(np.isfinite(outputs).all())
        self.assertTrue((outputs[:, 0] <= 0.5).all() and (outputs[:, 0] >= -0.2).all())
        self.assertTrue((np.abs(outputs[:, 1]) <= 0.2).all() and (np.abs(outputs[:, 2]) <= 0.6).all())


class ScriptTest(unittest.TestCase):
    def test_parse_and_lookup(self):
        segments = parse_script("2:0,0,0; 3:0.3,0,0.2 ;1.5:-")
        self.assertEqual(segments, [(2.0, (0.0, 0.0, 0.0)), (3.0, (0.3, 0.0, 0.2)), (1.5, None)])
        self.assertEqual(scripted_command(0.0, segments), (0.0, 0.0, 0.0))
        self.assertEqual(scripted_command(2.0, segments), (0.3, 0.0, 0.2))
        self.assertIsNone(scripted_command(5.5, segments))
        self.assertIsNone(scripted_command(100.0, segments))  # silent after the end

    def test_rejects_bad_segments(self):
        for text in ["", "2", "2:0.3,0", "0:0,0,0", "-1:0,0,0", "x:0,0,0", "2:a,b,c", "nan:0,0,0"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_script(text)

    def test_provider_sends_at_10_hz(self):
        """Like a tracker: one set() every 0.1 s of policy time, nothing while the segment is silent."""
        provider = ScriptedProvider(parse_script("1:0.3,0,0; 1:-"), DT)
        clock = FakeClock()
        commands = make(clock)
        sent_at = []
        for step in range(100):
            clock.t = step * DT
            if provider.update(step * DT, commands) is not None:
                sent_at.append(step)
        self.assertEqual(sent_at, list(range(0, 50, 5)))
        commands.step(DT)
        self.assertEqual(commands.status, TIMEOUT)  # 1 s silent > timeout


class DefaultsTest(unittest.TestCase):
    def test_input_defaults_are_the_shared_defaults(self):
        commands = VelocityCommandInput(**DEFAULT_LIMITS)
        self.assertEqual(commands.timeout_s, DEFAULT_TIMEOUT_S)
        np.testing.assert_array_equal(commands.max_accel,
                                      [DEFAULT_MAX_LIN_ACCEL, DEFAULT_MAX_LIN_ACCEL, DEFAULT_MAX_YAW_ACCEL])


def _onnxruntime():
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def requires(available, reason):
    """skipUnless, except under B8_REQUIRE_ALL_TESTS=1, where a missing dependency is an error."""
    if available or os.environ.get("B8_REQUIRE_ALL_TESTS") != "1":
        return unittest.skipUnless(available, reason)

    def missing(cls):
        def setUpClass(_):
            raise RuntimeError(f"B8_REQUIRE_ALL_TESTS=1 but {reason}")
        cls.setUpClass = classmethod(setUpClass)
        return cls
    return missing


@requires(_onnxruntime(), "onnxruntime not installed (run through ./b8, which adds it)")
class K1PolicyCommandTest(unittest.TestCase):
    """The shaped command ends up as the last 3 of the 75 observations, unscaled, as in training."""

    def test_command_is_last_three_observations(self):
        from k1_policy import K1Policy

        policy = K1Policy(CHECKPOINT)
        seen = []
        run_onnx = policy.session.run

        def capture(names, feeds):
            seen.append(next(iter(feeds.values())).copy())
            return run_onnx(names, feeds)

        policy.session.run = capture
        clock = FakeClock()
        commands = make(clock, max_lin_accel=1e6, max_yaw_accel=1e6)
        n = len(policy.joint_names)
        state = (np.zeros(3, np.float32), np.array([1, 0, 0, 0], np.float32), policy.default_joint_pos,
                 np.zeros(n, np.float32))
        for sent, expected in [((0.3, 0.0, 0.0), (0.3, 0.0, 0.0)), ((0.0, 0.0, 0.5), (0.0, 0.0, 0.5)),
                               ((0.3, 0.1, 0.3), (0.3, 0.1, 0.3)), ((1.0, 0.0, -2.0), (0.5, 0.0, -0.6)),
                               ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))]:
            commands.set(*sent)
            targets = policy.step(*state, commands.step(DT))
            self.assertEqual(seen[-1].shape, (1, 9 + 3 * n))
            np.testing.assert_allclose(seen[-1][0, -3:], expected, rtol=1e-6)
            self.assertTrue(np.isfinite(targets).all())
        clock.t += 1.0  # provider silent -> timeout -> zero command
        policy.step(*state, commands.step(DT))
        np.testing.assert_array_equal(seen[-1][0, -3:], [0, 0, 0])


def _booster_deploy():
    try:
        import booster_deploy  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


@requires(_onnxruntime() and _booster_deploy(),
          "needs onnxruntime and booster_deploy on PYTHONPATH (see module docstring)")
class DynamicVelocityTaskTest(unittest.TestCase):
    """The registered booster8_dynamic_velocity task routes command_provider's commands into K1Policy.step()."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "deploy"))
        import booster8_deploy
        from booster_deploy.controllers.base_controller import BoosterRobot
        from booster_deploy.utils.registry import get_task

        cls.module = booster8_deploy
        cls.BoosterRobot = BoosterRobot
        cls.get_task = staticmethod(get_task)

    def make_policy(self, controller_name="BoosterRobotController", **policy_overrides):
        """controller_name: "MujocoController" stands in for --mujoco; anything else for the real robot."""
        cfg = self.get_task("booster8_dynamic_velocity").copy()
        cfg.policy.checkpoint_path = str(CHECKPOINT)
        for key, value in policy_overrides.items():
            setattr(cfg.policy, key, value)
        robot = self.BoosterRobot(cfg.robot)
        robot.data.root_quat_w[:] = robot.data.root_quat_w.new_tensor([1, 0, 0, 0])
        robot.data.joint_pos[:] = robot.default_joint_pos

        def stop(controller):
            controller.stopped = True

        # What Policy uses from booster_deploy's BaseController.
        controller = type(controller_name, (), {"cfg": cfg, "robot": robot, "stopped": False, "stop": stop})()
        policy = cfg.policy.constructor(cfg.policy, controller)
        seen = []
        step = policy.policy.step
        policy.policy.step = lambda *a: (seen.append(np.array(a[-1])), step(*a))[1]
        policy.reset()
        return policy, controller, seen

    def test_both_tasks_registered(self):
        from booster_deploy.utils.registry import list_tasks
        self.assertIn("booster8_walk_forward", list_tasks())
        self.assertIn("booster8_dynamic_velocity", list_tasks())

    def test_provider_commands_reach_policy_step(self):
        attached = []
        policy, controller, seen = self.make_policy(command_provider=attached.append, max_lin_accel=1e6,
                                                    max_yaw_accel=1e6)
        self.assertIs(attached[0], policy.commands)
        policy.inference()
        np.testing.assert_array_equal(seen[-1], [0, 0, 0])  # nothing sent yet: stand
        attached[0].set(0.3, 0.0, 0.4)
        targets = policy.inference()
        np.testing.assert_allclose(seen[-1], [0.3, 0.0, 0.4], rtol=1e-6)
        self.assertEqual(tuple(targets.shape), (22,))
        attached[0].set(5.0, 0.0, 0.0)  # clamped to the task's limits
        policy.inference()
        np.testing.assert_allclose(seen[-1], [0.5, 0.0, 0.0], rtol=1e-6)
        self.assertFalse(controller.stopped)

    def run_script(self, policy, steps):
        # The task times out on the wall clock (a stalled tracker); here, steps take no real time.
        policy.commands.clock = lambda: policy.step_count * 0.02
        sets = []
        set_command = policy.commands.set
        policy.commands.set = lambda *a: (sets.append(policy.step_count - 1), set_command(*a))[1]
        for _ in range(steps):
            policy.inference()
        return sets

    def test_script_feeds_policy_in_mujoco(self):
        policy, _, seen = self.make_policy("MujocoController", script="0.3:0.2,0,0; 0.5:-")
        sets = self.run_script(policy, 60)
        self.assertEqual(sets, [0, 5, 10])  # 10 Hz, like ./b8 sim --script
        self.assertGreater(max(c[0] for c in seen[:15]), 0.0)  # ramping toward 0.2
        np.testing.assert_array_equal(seen[-1], [0, 0, 0])  # silent -> timed out -> ramped to zero
        self.assertEqual(policy.commands.status, TIMEOUT)

    def test_script_ignored_on_robot(self):
        """B8_SCRIPT left in the environment must not move the real robot; a provider still works."""
        attached = []
        policy, _, seen = self.make_policy(script="1:0.3,0,0.3", command_provider=attached.append)
        self.assertIsNone(policy.script)
        self.assertEqual(self.run_script(policy, 20), [])
        np.testing.assert_array_equal(np.array(seen), np.zeros((20, 3)))
        attached[0].set(0.2, 0.0, 0.0)
        policy.inference()
        self.assertGreater(seen[-1][0], 0.0)

    def test_script_on_robot_needs_explicit_opt_in(self):
        policy, _, _ = self.make_policy(script="1:0.3,0,0", allow_script_on_robot=True)
        self.assertEqual(self.run_script(policy, 6), [0, 5])

    def test_limits_match_sim_defaults(self):
        """The task and ./b8 sim --script build VelocityCommandInput from the same defaults."""
        policy, _, _ = self.make_policy()
        commands = policy.commands
        self.assertEqual((commands.vx_forward_max, commands.vx_backward_max, commands.vy_max, commands.yaw_rate_max),
                         tuple(DEFAULT_LIMITS[k] for k in ("vx_forward_max", "vx_backward_max", "vy_max",
                                                           "yaw_rate_max")))
        self.assertEqual(commands.timeout_s, DEFAULT_TIMEOUT_S)
        np.testing.assert_array_equal(commands.max_accel,
                                      [DEFAULT_MAX_LIN_ACCEL, DEFAULT_MAX_LIN_ACCEL, DEFAULT_MAX_YAW_ACCEL])

    def test_separate_forward_backward_limits(self):
        attached = []
        policy, _, seen = self.make_policy(command_provider=attached.append, vx_forward_max=0.4,
                                           vx_backward_max=0.1, max_lin_accel=1e6)
        attached[0].set(1.0, 0.0, 0.0)
        policy.inference()
        attached[0].set(-1.0, 0.0, 0.0)
        policy.inference()
        np.testing.assert_allclose(np.array(seen[-2:])[:, 0], [0.4, -0.1], rtol=1e-6)

    def test_walk_forward_baseline_timeline_unchanged(self):
        from k1_policy import walk_forward_command

        cfg = self.get_task("booster8_walk_forward").copy()
        cfg.policy.checkpoint_path = str(CHECKPOINT)
        self.assertIsNone(cfg.vel_command)
        robot = self.BoosterRobot(cfg.robot)
        robot.data.root_quat_w[:] = robot.data.root_quat_w.new_tensor([1, 0, 0, 0])
        controller = type("C", (), {"cfg": cfg, "robot": robot, "stop": lambda self: None})()
        policy = cfg.policy.constructor(cfg.policy, controller)
        seen = []
        step = policy.policy.step
        policy.policy.step = lambda *a: (seen.append(np.array(a[-1])), step(*a))[1]
        policy.reset()
        for _ in range(400):
            policy.inference()
        expected = [walk_forward_command(i * cfg.policy_dt, cfg.policy.speed, cfg.policy.settle_s,
                                         cfg.policy.ramp_s, cfg.policy.walk_s) for i in range(400)]
        np.testing.assert_array_equal(np.array(seen), np.array(expected))


if __name__ == "__main__":
    unittest.main()
