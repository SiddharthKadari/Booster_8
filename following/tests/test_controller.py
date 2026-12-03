"""Controller input, operator console and ControllerBrain: hardware-free."""
import contextlib
import io
import itertools
import os
from pathlib import Path
import sys
import threading
import unittest
from types import MappingProxyType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "following"), str(ROOT / "following/booster8_live_follow"), str(ROOT / "perception"),
                str(ROOT / "deploy/booster8_deploy")]
import controller_demo
import live_follow
from booster8_perception.detector import Detection
from booster8_perception.search import Frame, PersonSearch, State
from controller_input import (BOOSTER_REMOTE, DEFAULT_BINDINGS, PLAYSTATION, PROFILES, REMOTE_REMOVED, RESERVED,
                              RESERVED_COMBOS, STARTUP_BUTTONS, XBOX, Action, Axis, ControllerInput, ControllerState,
                              EdgeDetector, MockController, Position as P, check_bindings, parse_bindings,
                              state_from_raw, state_from_remote)
from follower import Follower
from head_command import DEFAULT_HEAD_LIMITS
from keyboard_controller import KEYS, STICK_KEYS, KeyboardController, split_keys
import operator_console
from operator_console import ControllerBrain, Mode, OperatorConsole, cycle, deadband, visible_ids
from protocol import ASK, REPLY, REQUEST, VX_MAX, YAW_MAX_WALKING, Readings

WIDTH, HEIGHT, FX = 640, 480, 480.
STILL = Readings(0., 0., 0., 0.)


def box(u, track_id, distance_m=2.5, h=200):
    return Detection(0, "person", .9, (u - 40, 240 - h / 2, u + 40, 240 + h / 2), track_id, distance_m)


def state(t, *held, connected=True, **values):
    return ControllerState(t, MappingProxyType({**dict.fromkeys(held, 1.), **{P[k]: v for k, v in values.items()}}),
                           connected)


DEFAULT_BINDINGS_ACTION = {P.BACK: Action.STOP, P.START: Action.MODE}


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class EdgeTest(unittest.TestCase):
    def test_one_action_per_press(self):
        edges = EdgeDetector()
        self.assertEqual(edges.update(state(0)), [])
        self.assertEqual(edges.update(state(1, P.FACE_TOP)), [Action.SELECT])
        self.assertEqual(edges.update(state(2, P.FACE_TOP)), [])
        self.assertEqual(edges.update(state(3)), [])
        self.assertEqual(edges.update(state(4, P.FACE_TOP)), [Action.SELECT])

    def test_analog_trigger_thresholds_with_hysteresis(self):
        edges = EdgeDetector()
        edges.update(state(0))
        presses = [edges.update(state(t, RT=v)) for t, v in enumerate((.3, .55, .65, .5, .45, .7, .35, .6), 1)]
        self.assertEqual(presses, [[], [], [Action.SPEED_UP], [], [], [], [], [Action.SPEED_UP]])
        # LT is the robot's combination modifier: it acts on release, past the same thresholds.
        releases = [edges.update(state(t, LT=v)) for t, v in enumerate((.65, .5, .45, .3, .7, .35), 10)]
        self.assertEqual(releases, [[], [], [], [Action.SPEED_DOWN], [], [Action.SPEED_DOWN]])

    def test_held_when_connecting_is_not_a_press(self):
        edges = EdgeDetector()
        self.assertEqual(edges.update(state(0, P.BACK)), [])
        self.assertEqual(edges.update(state(1, P.BACK)), [])
        edges.update(state(2, connected=False))
        self.assertEqual(edges.update(state(3, P.FACE_TOP)), [])
        self.assertEqual(edges.update(state(4, P.FACE_TOP, P.RB)), [Action.NEXT])

    def test_stop_comes_first(self):
        edges = EdgeDetector()
        edges.update(state(0))
        self.assertEqual(edges.update(state(1, P.FACE_TOP, P.BACK)), [Action.STOP, Action.SELECT])

    def test_reserved_combinations_win_over_single_buttons(self):
        self.assertEqual(set(RESERVED_COMBOS), {(P.LT, P.BACK), (P.LT, P.START)})
        for other in (P.BACK, P.START):
            with self.subTest(other):
                edges = EdgeDetector()
                edges.update(state(0))
                self.assertEqual(edges.update(state(1, P.LT)), [])
                self.assertEqual(edges.update(state(2, P.LT, other)), [Action.COMBO])  # not STOP or MODE
                self.assertEqual(edges.update(state(3, P.LT)), [])
                self.assertEqual(edges.update(state(4)), [])  # LT was spent on the combination: no SPEED_DOWN
                self.assertEqual(edges.update(state(5, other)), [DEFAULT_BINDINGS_ACTION[other]])
                self.assertEqual(edges.update(state(6, other, P.LT)), [Action.COMBO])  # either order
                self.assertEqual(edges.update(state(7)), [])
        edges = EdgeDetector()
        edges.update(state(0))
        self.assertEqual(edges.update(state(1, P.LT, P.BACK)), [Action.COMBO])  # both at once
        self.assertEqual(edges.update(state(2, P.LT, P.BACK, P.RT)), [Action.SPEED_UP])  # RT is not reserved

    def test_bad_thresholds(self):
        for press, release in ((.4, .6), (.5, .5), (1.2, .4), (.6, 0)):
            with self.assertRaises(ValueError):
                EdgeDetector(press=press, release=release)


class BindingTest(unittest.TestCase):
    def test_defaults_fit_every_profile_without_conflicts(self):
        for name, profile in PROFILES.items():
            with self.subTest(name):
                check_bindings(DEFAULT_BINDINGS, profile)
        self.assertEqual({a.name: tuple(p.value for p in ps) for a, ps in DEFAULT_BINDINGS.items()}, {
            "STOP": ("BACK",), "MODE": ("START",), "SELECT": ("FACE_TOP",), "CONFIRM": ("FACE_RIGHT",),
            "CANCEL": ("FACE_LEFT",), "PAUSE": ("FACE_BOTTOM",), "PREV": ("LB",), "NEXT": ("RB",),
            "SPEED_DOWN": ("LT",), "SPEED_UP": ("RT",), "DISTANCE_UP": ("DPAD_UP",),
            "DISTANCE_DOWN": ("DPAD_DOWN",)})
        bound = {p for positions in DEFAULT_BINDINGS.values() for p in positions}
        self.assertFalse(bound & set(RESERVED))
        self.assertNotIn(P.TOUCHPAD, bound)

    def test_conflicts_are_refused(self):
        cases = {
            "STOP=HOME": "pairing",
            "PAUSE=FACE_TOP": "bound to both",
            "STOP=": "must be bound",
            "STOP=TOUCHPAD": "no such input",
            "COMBO=RS": "bad binding",
        }
        for text, message in cases.items():
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                check_bindings(parse_bindings(text), XBOX)
        # A and X are booster_deploy's only before the policy runs, unless the task prepares walking.
        self.assertEqual(set(STARTUP_BUTTONS), {P.FACE_BOTTOM, P.FACE_LEFT})
        with self.assertRaisesRegex(ValueError, "booster_deploy: A .* while the policy runs"):
            check_bindings(DEFAULT_BINDINGS, XBOX, prepare_mode="walking")
        check_bindings(parse_bindings("STOP=TOUCHPAD,BACK"), PLAYSTATION)
        check_bindings(parse_bindings("STOP=HOME"), XBOX, allow={P.HOME})

    def test_parse(self):
        bindings = parse_bindings(" stop = back , rs ; cancel= ")
        self.assertEqual(bindings[Action.STOP], (P.BACK, P.RS))
        self.assertEqual(bindings[Action.CANCEL], ())
        self.assertEqual(bindings[Action.PAUSE], DEFAULT_BINDINGS[Action.PAUSE])
        for bad in ("STOP", "HALT=BACK", "STOP=MINUS"):
            with self.subTest(bad), self.assertRaises(ValueError):
                parse_bindings(bad)


class RawStateTest(unittest.TestCase):
    def test_same_position_on_every_pad(self):
        for profile, name in ((XBOX, "Y"), (PLAYSTATION, "Triangle"), (BOOSTER_REMOTE, "y")):
            self.assertEqual(state_from_raw({name: True}, profile, 0.).values, {P.FACE_TOP: 1.})
        raw = state_from_raw({"L2": .7, "R2": float("nan"), "Cross": 3, "nonsense": 1}, PLAYSTATION, 0.)
        self.assertEqual(raw.values, {P.LT: .7, P.RT: 0., P.FACE_BOTTOM: 1.})

    def test_booster_remote_message(self):
        msg = SimpleNamespace(event=0, a=False, b=False, x=False, y=False, lb=False, rb=True, lt=True, rt=False,
                              ls=False, rs=False, back=False, start=True, hat_u=False, hat_d=True, hat_l=False,
                              hat_r=False, lx=.5, ly=-1., rx=-.25, ry=2.)
        snapshot = state_from_remote(msg, 1.)
        self.assertTrue(snapshot.connected)
        self.assertEqual({p for p, v in snapshot.values.items() if v}, {P.RB, P.LT, P.START, P.DPAD_DOWN})
        # booster_deploy walks forward for negative ly: that is up here.
        self.assertEqual(snapshot.axes, {Axis.LX: .5, Axis.LY: 1., Axis.RX: -.25, Axis.RY: -1.})
        self.assertFalse(state_from_remote(SimpleNamespace(event=REMOTE_REMOVED), 1.).connected)


class InputTest(unittest.TestCase):
    def setUp(self):
        self.t = 0.
        self.input = ControllerInput(clock=lambda: self.t)
        self.pad = MockController(self.input, clock=lambda: self.t)

    def test_presses_between_polls_are_kept_once(self):
        self.assertEqual(self.input.poll(), ([], False))
        self.pad.push()
        self.pad.tap(P.RB)
        self.pad.tap(P.RB)
        self.assertEqual(self.input.poll(), ([Action.NEXT, Action.NEXT], True))
        self.assertEqual(self.input.poll(), ([], True))

    def test_silence_and_disconnect(self):
        self.pad.push()
        self.t = .5
        self.assertTrue(self.input.poll()[1])
        self.t = .51
        self.assertFalse(self.input.poll()[1])
        self.pad.press(P.FACE_RIGHT)  # held when it comes back: not a press
        self.assertEqual(self.input.poll(), ([], True))
        self.pad.disconnect()
        self.assertFalse(self.input.poll()[1])

    def test_sticks_only_while_connected(self):
        self.pad.stick(Axis.LX, .3, Axis.LY, 1.)
        self.assertEqual(self.input.sticks(), {Axis.LX: .3, Axis.LY: 1.})
        self.t = 1.
        self.assertEqual(self.input.sticks(), {})


class KeyboardTest(unittest.TestCase):
    def test_each_key_is_one_press_of_its_position(self):
        t = [0.]
        sink = ControllerInput(clock=lambda: t[0])
        others = []
        keyboard = KeyboardController(sink, clock=lambda: t[0], on_other=others.append)
        keyboard.push()
        keyboard.key("o")
        keyboard.key("o")  # within the hold: still one press
        t[0] = .2
        keyboard.push()
        keyboard.key("o")
        keyboard.key("1")
        self.assertEqual(sink.poll(), ([Action.NEXT, Action.NEXT], True))
        self.assertEqual(others, ["1"])
        self.assertNotIn(P.TOUCHPAD, KEYS.values())
        self.assertFalse(set(KEYS) & set(STICK_KEYS))

    def test_stick_keys_and_arrows(self):
        self.assertEqual(split_keys("w\x1b[Ad\x1b[D"), ["w", "UP", "d", "LEFT"])
        t = [0.]
        sink = ControllerInput(clock=lambda: t[0])
        keyboard = KeyboardController(sink, clock=lambda: t[0])
        keyboard.key("w")
        keyboard.key("LEFT")
        self.assertEqual(sink.sticks(), {Axis.LY: 1., Axis.RX: -1.})
        t[0] = .7
        keyboard.push()
        self.assertEqual(sink.sticks(), {})

    def test_end_of_input_disconnects(self):
        sink = ControllerInput()
        read, write = os.pipe()
        self.addCleanup(os.close, read)
        os.write(write, b"i")
        os.close(write)
        KeyboardController(sink).run(read, threading.Event())
        self.assertFalse(sink.poll()[1])


class CycleTest(unittest.TestCase):
    def test_cycles_through_visible_ids_only(self):
        ids = [2, 5, 9]
        self.assertEqual([cycle(ids, None, 1), cycle(ids, None, -1)], [2, 9])
        self.assertEqual([cycle(ids, 5, 1), cycle(ids, 9, 1), cycle(ids, 2, -1)], [9, 2, 9])
        self.assertEqual([cycle(ids, 6, 1), cycle(ids, 6, -1), cycle(ids, 10, 1), cycle(ids, 1, -1)], [9, 5, 2, 9])
        self.assertIsNone(cycle([], 5, 1))

    def test_visible_ids(self):
        bad = Detection(0, "person", .9, (600, 10, 700, 400), 4)
        frame = Frame(0., [box(300, 8), box(100, 3), box(200, 3), bad, Detection(0, "chair", .9, (1, 1, 9, 9), 6),
                           Detection(0, "person", .9, (1, 1, 9, 9), None)], WIDTH, FX)
        self.assertEqual(visible_ids(frame), [3, 8])
        self.assertEqual(visible_ids(None), [])


class ConsoleTest(unittest.TestCase):
    def setUp(self):
        self.c = OperatorConsole()

    def do(self, *actions, visible=(3, 7)):
        for action in actions:
            self.c.handle(action, list(visible))
        return self.c.mode

    def test_confirm_needs_a_visible_highlighted_person(self):
        self.assertEqual(self.do(Action.CONFIRM, Action.NEXT), Mode.IDLE)
        self.assertEqual(self.do(Action.SELECT, Action.CONFIRM), Mode.SELECTING)
        self.assertEqual(self.do(Action.NEXT, Action.NEXT), Mode.SELECTING)
        self.assertEqual(self.c.highlighted, 7)
        self.assertEqual(self.do(Action.CONFIRM, visible=(3,)), Mode.SELECTING)
        self.assertEqual(self.do(Action.CONFIRM), Mode.FOLLOWING)
        self.assertEqual(self.c.target_id, 7)

    def test_pause_keeps_the_target_and_resumes_only_if_visible(self):
        self.do(Action.SELECT, Action.NEXT, Action.CONFIRM)
        self.assertEqual((self.do(Action.PAUSE), self.c.target_id), (Mode.PAUSED, 3))
        self.assertEqual(self.do(Action.PAUSE), Mode.FOLLOWING)
        self.do(Action.PAUSE)
        self.assertEqual(self.do(Action.PAUSE, visible=(7,)), Mode.SELECTING)
        self.assertEqual((self.c.target_id, self.c.highlighted), (None, 3))

    def test_cancel_forgets(self):
        self.do(Action.SELECT, Action.NEXT, Action.CONFIRM)
        self.assertEqual((self.do(Action.CANCEL), self.c.target_id, self.c.highlighted), (Mode.IDLE, None, None))

    def test_stop_overrides_everything_until_select(self):
        for before, stop in itertools.product(
                ((), (Action.SELECT,), (Action.SELECT, Action.NEXT, Action.CONFIRM), (Action.MODE,)),
                (Action.STOP, Action.COMBO)):
            c = self.c = OperatorConsole()
            self.do(*before, stop)
            self.assertEqual((c.mode, c.target_id), (Mode.STOPPED, None))
            for action in (Action.CONFIRM, Action.PAUSE, Action.MODE, Action.CANCEL, Action.NEXT, Action.STOP,
                           Action.SPEED_UP, Action.DISTANCE_DOWN):
                self.assertEqual(self.do(action), Mode.STOPPED)
            c.disconnected(), c.target_lost(), c.restart(), c.reset()
            self.assertEqual(c.mode, Mode.STOPPED)
            self.assertEqual(self.do(Action.SELECT), Mode.SELECTING)

    def test_back_to_automatic_only_through_a_new_confirmation(self):
        for before in ((Action.SELECT, Action.NEXT, Action.CONFIRM), (Action.SELECT, Action.NEXT, Action.CONFIRM,
                                                                      Action.PAUSE), ()):
            self.c = OperatorConsole()
            self.do(*before)
            self.assertEqual(self.do(Action.MODE), Mode.MANUAL)
            self.assertIsNone(self.c.target_id)
            self.assertEqual(self.do(Action.PAUSE, Action.SELECT, Action.CONFIRM, Action.CANCEL), Mode.MANUAL)
            self.assertEqual((self.do(Action.MODE), self.c.target_id), (Mode.SELECTING, None))
            self.assertEqual(self.c.highlighted, 3 if before else None)
            self.assertEqual(self.do(Action.CONFIRM), Mode.FOLLOWING if before else Mode.SELECTING)

    def test_disconnect_lost_and_restart_never_leave_it_following(self):
        for event, expected in (("disconnected", Mode.PAUSED), ("target_lost", Mode.SELECTING),
                                ("restart", Mode.SELECTING)):
            self.c = OperatorConsole()
            self.do(Action.SELECT, Action.NEXT, Action.CONFIRM)
            getattr(self.c, event)()
            self.assertEqual(self.c.mode, expected, event)
        self.c.mode = Mode.SELECTING
        self.c.disconnected()
        self.assertEqual(self.c.mode, Mode.SELECTING)

    def test_speed_limit(self):
        self.assertEqual(self.c.speed_limit, .10)
        speeds = []
        for action in [Action.SPEED_UP] * 6 + [Action.SPEED_DOWN] * 10:
            self.do(action)
            speeds.append(self.c.speed_limit)
        self.assertEqual(speeds, [.12, .14, .16, .18, .2, .2, .18, .16, .14, .12, .1, .08, .06, .04, .02, .02])
        self.assertEqual(VX_MAX, .2)
        with self.assertRaises(ValueError):
            OperatorConsole(speed_max=.3)

    def test_following_distance(self):
        self.c = OperatorConsole(goal_m=1.5)
        goals = []
        for action in [Action.DISTANCE_UP] * 16 + [Action.DISTANCE_DOWN] * 25:
            self.do(action)
            goals.append(self.c.goal_m)
        self.assertEqual((goals[0], goals[14], goals[15], goals[16], goals[-1]), (1.6, 3., 3., 2.9, 1.))
        for bad in (.5, 3.5):
            with self.assertRaises(ValueError):
                OperatorConsole(goal_m=bad)


class SelectTest(unittest.TestCase):
    def test_select_tracks_the_id_at_once_and_coasts_when_it_is_missing(self):
        search = PersonSearch()
        search.select(7)
        kw = dict(head_yaw=0., head_pitch=0., body_yaw=0.)
        out = search.step(0., frame=Frame(0., [box(320, 7)], WIDTH, FX), joint_time=0., body_time=0., **kw)
        self.assertEqual((out.state, out.target_id, out.yaw_rate), (State.TRACK, 7, 0.))
        out = search.step(.1, frame=Frame(.1, [box(320, 8)], WIDTH, FX), joint_time=.1, body_time=.1, **kw)
        self.assertEqual(out.state, State.COAST)


class BrainTest(unittest.TestCase):
    """ControllerBrain with the real PersonSearch and Follower, fed polls directly."""

    def setUp(self):
        self.t = 100.
        self.input = ControllerInput(clock=lambda: self.t)
        self.pad = MockController(self.input, clock=lambda: self.t)
        self.brain = ControllerBrain(Follower(goal_m=1.5), FX, clock=lambda: self.t, controller=self.input)
        self.people = [box(320, 7), box(500, 8)]
        self.session = b"session1"

    def answer(self, *taps, dt=.1):
        self.t += dt
        self.pad.push()  # the pad reports often
        for position in taps:
            self.pad.tap(position)
        packet = REQUEST.pack(ASK, bytes(16), self.session, *STILL)
        reply, self.decision = quiet(self.brain.answer, packet, self.t, lambda: (self.people, WIDTH, HEIGHT))
        quiet(self.brain.report, self.decision)
        return REPLY.unpack(reply)[2:4]  # vx, yaw

    def follow_7(self):
        self.answer()  # the policy's first poll
        self.answer(P.FACE_TOP)
        self.answer(P.RB)
        self.assertEqual(self.brain.console.highlighted, 7)
        self.assertEqual(self.answer(), (0., 0.))
        return self.answer(P.FACE_RIGHT)

    def test_stands_until_a_person_is_confirmed_then_follows_at_the_speed_limit(self):
        self.assertEqual([self.answer() for _ in range(20)], [(0., 0.)] * 20)  # nobody is followed by default
        vx, yaw = self.follow_7()
        self.assertEqual((self.brain.console.mode, vx, yaw), (Mode.FOLLOWING, .10, 0.))
        self.assertEqual(self.answer(P.RT, P.RT), (.14, 0.))
        self.assertEqual(self.answer(P.LT), (.12, 0.))  # LT acts on release, which tap() includes
        self.people = [box(320, 7, distance_m=1.6)]
        self.assertAlmostEqual(self.answer()[0], 0.)  # the follower's own law still applies below the limit
        self.assertAlmostEqual(self.answer(P.DPAD_DOWN, P.DPAD_DOWN)[0], .10)  # 1.3 m: 0.3 m too far
        self.answer(*[P.DPAD_DOWN] * 5)
        self.assertEqual((self.brain.console.goal_m, self.brain.follower.goal_m), (1., 1.))
        self.assertAlmostEqual(self.answer()[0], .12)  # 0.6 m too far now: the speed limit

    def test_presses_before_the_policy_runs_belong_to_booster_deploy(self):
        self.pad.push()
        for position in (P.FACE_LEFT, P.FACE_BOTTOM, P.FACE_TOP, P.RB, P.FACE_RIGHT):  # X, A, then more
            self.pad.tap(position)
        self.assertEqual(self.answer(), (0., 0.))
        self.assertEqual(self.brain.console.mode, Mode.IDLE)
        self.pad.tap(P.BACK)  # a stop is never dropped
        self.session = b"session2"
        self.answer()
        self.assertEqual(self.brain.console.mode, Mode.STOPPED)

    def test_losing_the_target_stops_and_never_switches_or_resumes(self):
        self.follow_7()
        self.people = [box(320, 8)]
        self.assertEqual(self.answer(), (0., 0.))  # missing: no motion at once
        for _ in range(6):
            self.answer()
        self.assertEqual(self.brain.console.mode, Mode.SELECTING)
        self.people = [box(320, 7), box(320, 8)]
        self.assertEqual([self.answer() for _ in range(20)], [(0., 0.)] * 20)
        self.assertEqual(self.answer(P.FACE_RIGHT)[0], .10)  # confirming again is the way back

    def test_software_stop_overrides_and_latches(self):
        self.follow_7()
        self.assertEqual(self.answer(P.BACK), (0., 0.))
        for position in (P.FACE_RIGHT, P.FACE_BOTTOM, P.START, P.RB, P.FACE_RIGHT):
            self.assertEqual(self.answer(position), (0., 0.))
        self.assertEqual(self.brain.console.mode, Mode.STOPPED)
        self.assertEqual(self.answer(P.FACE_TOP), (0., 0.))  # rearmed into selecting, still standing
        self.assertEqual(self.brain.console.mode, Mode.SELECTING)
        self.answer(P.RB)
        self.assertEqual(self.answer(P.FACE_RIGHT)[0], .10)

    def test_robot_combination_latches_the_stop(self):
        self.follow_7()
        self.pad.press(P.LT)
        self.pad.press(P.START)  # LT + plus: the robot stands; MODE is not toggled
        self.assertEqual(self.answer(), (0., 0.))
        self.assertEqual(self.brain.console.mode, Mode.STOPPED)

    def test_pause_cancel_and_manual_stand_still(self):
        for position, mode in ((P.FACE_BOTTOM, Mode.PAUSED), (P.FACE_LEFT, Mode.IDLE), (P.START, Mode.MANUAL)):
            with self.subTest(mode):
                self.setUp()
                self.follow_7()
                self.assertEqual(self.answer(position), (0., 0.))
                self.assertEqual([self.answer() for _ in range(5)], [(0., 0.)] * 5)
                self.assertEqual(self.brain.console.mode, mode)

    def test_disconnected_pad_pauses_until_resumed(self):
        self.follow_7()
        self.t += .6  # silent for longer than the timeout
        packet = REQUEST.pack(ASK, bytes(16), self.session, *STILL)
        reply, _ = quiet(self.brain.answer, packet, self.t, lambda: (self.people, WIDTH, HEIGHT))
        self.assertEqual(REPLY.unpack(reply)[2:4], (0., 0.))
        self.assertEqual(self.brain.console.mode, Mode.PAUSED)
        self.assertEqual([self.answer() for _ in range(5)], [(0., 0.)] * 5)  # back, but still paused
        self.assertEqual(self.answer(P.FACE_BOTTOM)[0], .10)

    def test_manual_sticks_drive_only_in_manual(self):
        self.answer()
        self.pad.stick(Axis.LX, 1., Axis.LY, 1.)
        self.pad.stick(Axis.RX, -1., Axis.RY, 1.)
        self.assertEqual(self.answer(), (0., 0.))  # idle: the sticks do nothing
        self.answer(P.START)
        reply = self.reply()
        self.assertEqual(reply[:2], (.10, -YAW_MAX_WALKING))  # forward at the speed limit, turning right
        self.assertEqual(reply[2:], (.8, -.2))  # head left and up, to the limits
        self.pad.stick(Axis.LX, .1, Axis.LY, -1.)
        self.pad.stick(Axis.RX, 0., Axis.RY, -1.)
        self.assertEqual(self.reply(), (0., 0., 0., .5))  # back and in the deadband: standing; head down
        self.pad.stick(Axis.LX, 0., Axis.LY, 1.)
        self.answer(P.RT)
        self.assertAlmostEqual(self.reply()[0], .12)
        self.assertEqual(self.reply(readings=Readings(0., 0., 0., .6)), (0., 0., 0., 0.))  # stale readings
        self.t += .6  # pad silent: disconnected
        self.assertEqual(self.reply(push=False), (0., 0., 0., 0.))
        self.answer(P.START)  # back to automatic: selecting, standing, sticks ignored
        self.assertEqual((self.brain.console.mode, self.answer()), (Mode.SELECTING, (0., 0.)))
        self.answer(P.BACK, P.START)
        self.assertEqual(self.answer(), (0., 0.))  # stopped: MODE cannot reach manual
        self.assertEqual(self.brain.console.mode, Mode.STOPPED)

    def reply(self, readings=STILL, push=True):
        self.t += .1
        if push:
            self.pad.push()
        packet = REQUEST.pack(ASK, bytes(16), self.session, *readings)
        reply, self.decision = quiet(self.brain.answer, packet, self.t, lambda: (self.people, WIDTH, HEIGHT))
        return tuple(round(v, 6) for v in REPLY.unpack(reply)[2:])

    def test_head_limits_match_the_policy_side(self):
        self.assertEqual((operator_console.HEAD_YAW_MAX, operator_console.HEAD_PITCH_MIN,
                          operator_console.HEAD_PITCH_MAX), (DEFAULT_HEAD_LIMITS["yaw_max"],
                                                              DEFAULT_HEAD_LIMITS["pitch_min"],
                                                              DEFAULT_HEAD_LIMITS["pitch_max"]))
        self.assertEqual([deadband(v) for v in (.1, -.15, 1., -1., 2., float("nan"))], [0., 0., 1., -1., 1., 0.])

    def test_policy_restart_asks_for_a_new_confirmation(self):
        self.follow_7()
        self.session = b"session2"
        self.assertEqual(self.answer(), (0., 0.))
        self.assertEqual((self.brain.console.mode, self.brain.console.highlighted), (Mode.SELECTING, 7))

    def test_camera_failure_cannot_confirm_or_move(self):
        self.answer()
        self.answer(P.FACE_TOP)
        self.answer(P.RB)
        packet = REQUEST.pack(ASK, bytes(16), self.session, *STILL)

        def broken():
            raise OSError("no picture")
        self.t += .1
        self.pad.tap(P.FACE_RIGHT)
        with contextlib.redirect_stderr(io.StringIO()):
            reply, _ = quiet(self.brain.answer, packet, self.t, broken)
        self.assertEqual(REPLY.unpack(reply)[2:4], (0., 0.))
        self.assertEqual(self.brain.console.mode, Mode.SELECTING)


class EntryPointTest(unittest.TestCase):
    def test_live_follow_refuses_conflicting_bindings_before_loading_anything(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            live_follow.main(["--goal-m", "1.5", "--fx", "400", "--controller", "keyboard",
                              "--bindings", "STOP=HOME"])
        self.assertIn("pairing", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            live_follow.main(["--goal-m", "0.5", "--fx", "400", "--controller", "keyboard"])
        self.assertIn("1.0 .. 3.0", err.getvalue())

    def test_demo_follows_only_after_confirmation(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            brain = controller_demo.main(["--script", "1:i; .3:o; .3:l", "--tail", "1.5"])
        self.assertEqual((brain.console.mode, brain.console.target_id), (Mode.FOLLOWING, 3))
        text = out.getvalue()
        self.assertLess(text.index("Following ID 3"), text.index("policy: active"))


if __name__ == "__main__":
    unittest.main()
