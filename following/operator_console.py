"""Operator console of the live follower: who to follow, when, how fast and how far, from a game controller.

OperatorConsole is the plain state machine. ControllerBrain is the live Brain with it
in front. The body moves only in Following, after the operator has confirmed a
visible person, and only after that person's track ID, or in Manual, from the
sticks. Losing the person, a policy restart, a disconnected controller, cancel,
pause and the software stop all stand the body still, and none of them is undone
without the operator. See CONTROLLER.md.
"""
import math
import time
from enum import Enum

from controller_input import DEFAULT_STICKS, Action, ControllerInput
from live_follow import Brain, PersonSearch, State
from follower import Decision
from protocol import VX_MAX, YAW_MAX_WALKING, parse_poll, reply_to

# head_command.DEFAULT_HEAD_LIMITS, which the policy side checks replies against (rad; pitch positive down).
HEAD_YAW_MAX, HEAD_PITCH_MIN, HEAD_PITCH_MAX = 0.8, -0.2, 0.5
STICK_DEADBAND = 0.15


class Mode(Enum):
    IDLE = "idle"  # no target, standing
    SELECTING = "selecting"  # choosing a person, standing
    FOLLOWING = "following"  # moves after the confirmed person
    PAUSED = "paused"  # target kept, standing
    MANUAL = "manual"  # sticks drive the body and the head
    STOPPED = "stopped"  # software safety stop, latched until SELECT


def cycle(ids, current, step):
    """The visible ID after (step +1) or before (-1) current, wrapping; continues from current's place if it left."""
    if not ids:
        return None
    if current in ids:
        return ids[(ids.index(current) + step) % len(ids)]
    if current is None:
        return ids[0] if step > 0 else ids[-1]
    if step > 0:
        return next((i for i in ids if i > current), ids[0])
    return next((i for i in reversed(ids) if i < current), ids[-1])


def visible_ids(frame):
    """Sorted track IDs of the people with a usable box in this search Frame ([] without one)."""
    if frame is None:
        return []
    ids = set()
    for d in frame.detections:
        x1, y1, x2, y2 = d.xyxy
        if (d.class_name == "person" and d.track_id is not None and all(map(math.isfinite, d.xyxy))
                and 0 <= x1 < x2 <= frame.width and y1 < y2):
            ids.add(d.track_id)
    return sorted(ids)


def deadband(value, width=STICK_DEADBAND):
    value = value if math.isfinite(value) else 0.0
    return 0.0 if abs(value) <= width else math.copysign(min(1.0, (abs(value) - width) / (1 - width)), value)


class OperatorConsole:
    def __init__(self, speed=0.10, speed_step=0.02, speed_min=0.02, speed_max=VX_MAX,
                 goal_m=1.5, goal_step=0.1, goal_min=1.0, goal_max=3.0):
        if not (0 < speed_min <= speed <= speed_max <= VX_MAX and speed_step > 0):
            raise ValueError(f"need 0 < speed_min <= speed <= speed_max <= {VX_MAX} and speed_step > 0")
        if not (0 < goal_min <= goal_m <= goal_max and goal_step > 0):
            raise ValueError(f"following distance {goal_m} m must be within [{goal_min}, {goal_max}] m")
        self.speed_limit, self.speed_step, self.speed_min, self.speed_max = speed, speed_step, speed_min, speed_max
        self.goal_m, self.goal_step, self.goal_min, self.goal_max = goal_m, goal_step, goal_min, goal_max
        self.mode = Mode.IDLE
        self.target_id = None  # the confirmed person, kept while paused
        self.highlighted = None  # the person SELECTING would confirm
        self.messages = []

    def say(self, text):
        self.messages.append(text)

    def take_messages(self):
        messages, self.messages = self.messages, []
        return messages

    @staticmethod
    def _adjust(value, change, low, high):
        return round(min(max(value + change, low), high), 6)

    def handle(self, action, visible):
        """One operator action; visible: the IDs of visible_ids() in the newest frame."""
        if action in (Action.STOP, Action.COMBO):
            self.mode, self.target_id, self.highlighted = Mode.STOPPED, None, None
            cause = "The robot's own button combination" if action is Action.COMBO else "SOFTWARE STOP"
            self.say(f"{cause}: standing still. Press SELECT to rearm.")
        elif action in (Action.SPEED_UP, Action.SPEED_DOWN):
            step = self.speed_step if action is Action.SPEED_UP else -self.speed_step
            self.speed_limit = self._adjust(self.speed_limit, step, self.speed_min, self.speed_max)
            self.say(f"Speed limit {self.speed_limit:.2f} m/s")
        elif action in (Action.DISTANCE_UP, Action.DISTANCE_DOWN):
            step = self.goal_step if action is Action.DISTANCE_UP else -self.goal_step
            self.goal_m = self._adjust(self.goal_m, step, self.goal_min, self.goal_max)
            self.say(f"Following distance {self.goal_m:.1f} m")
        elif self.mode is Mode.STOPPED:
            if action is Action.SELECT:
                self.mode = Mode.SELECTING
                self.say("Rearmed. Choose a person with PREV/NEXT, then CONFIRM.")
            else:
                self.say("Stopped: press SELECT to rearm.")
        elif action is Action.MODE:
            if self.mode is Mode.MANUAL:
                self._select(self.highlighted, "Automatic: confirm a person to follow (PREV/NEXT, CONFIRM).")
            else:
                previous = self.target_id if self.target_id is not None else self.highlighted
                self.mode, self.target_id, self.highlighted = Mode.MANUAL, None, previous
                self.say("Manual: left stick walks forward and turns, right stick turns the head. "
                         "MODE returns to automatic.")
        elif self.mode is Mode.MANUAL:
            self.say("Manual: press MODE for automatic first.")
        elif action is Action.SELECT:
            self._select(self.target_id if self.target_id is not None else self.highlighted)
        elif action is Action.CANCEL:
            self.mode, self.target_id, self.highlighted = Mode.IDLE, None, None
            self.say("Cancelled: no target, standing.")
        elif action in (Action.PREV, Action.NEXT):
            if self.mode is Mode.SELECTING:
                self.highlighted = cycle(visible, self.highlighted, 1 if action is Action.NEXT else -1)
        elif action is Action.CONFIRM:
            if self.mode is not Mode.SELECTING:
                self.say("CONFIRM works while selecting: press SELECT.")
            elif self.highlighted in visible:
                self.mode, self.target_id = Mode.FOLLOWING, self.highlighted
                self.say(f"Following ID {self.target_id}.")
            else:
                self.say("Nothing to confirm: highlight a visible person with PREV/NEXT.")
        elif action is Action.PAUSE:
            if self.mode is Mode.FOLLOWING:
                self.mode = Mode.PAUSED
                self.say(f"Paused, keeping ID {self.target_id}.")
            elif self.mode is Mode.PAUSED:
                if self.target_id in visible:
                    self.mode = Mode.FOLLOWING
                    self.say(f"Resumed following ID {self.target_id}.")
                else:
                    self._select(self.target_id, f"ID {self.target_id} is not in view: choose again.")

    def _select(self, highlighted, text="Choose a person with PREV/NEXT, then CONFIRM."):
        self.mode, self.target_id, self.highlighted = Mode.SELECTING, None, highlighted
        self.say(text)

    def disconnected(self):
        if self.mode is Mode.FOLLOWING:
            self.mode = Mode.PAUSED
            self.say(f"Controller disconnected: paused, keeping ID {self.target_id}.")

    def target_lost(self):
        if self.mode is Mode.FOLLOWING:
            self._select(self.target_id, f"Lost ID {self.target_id}: standing. Confirm it or another person.")

    def restart(self):
        """The policy (re)started."""
        if self.mode in (Mode.FOLLOWING, Mode.PAUSED):
            self._select(self.target_id, "Policy (re)started: confirm the person again.")

    def reset(self):
        """Terminal reset: forget the target. A software stop stays latched, manual stays manual."""
        if self.mode not in (Mode.STOPPED, Mode.MANUAL):
            self.mode, self.target_id, self.highlighted = Mode.IDLE, None, None


class ControllerBrain(Brain):
    """Brain whose following is started, stopped and limited by the operator console."""

    def __init__(self, follower, fx, cx=None, clock=time.monotonic, controller=None, console=None,
                 sticks=DEFAULT_STICKS):
        super().__init__(follower, fx, cx, clock)
        self.controller = controller if controller is not None else ControllerInput()
        self.console = console if console is not None else OperatorConsole(goal_m=follower.goal_m)
        self.sticks = sticks
        self.engaged = None  # the target the search was last pointed at
        self.visible = []
        self.shown = None

    def reset(self):
        super().reset()
        self.console.reset()
        self.engaged = None

    def answer_frame(self, packet, received, frame, follow):
        poll = parse_poll(packet)
        actions, connected = self.controller.poll(self.clock())
        if poll.session != self.session:  # here, so that Brain does not replace the search set up below
            if self.session is not None:
                self.console.restart()
            self.session = poll.session
            self.search = PersonSearch(self.search.settings)
            self.engaged = None
            # Presses from before the policy ran belong to booster_deploy (A starts it, X the prepare pose).
            actions = [a for a in actions if a in (Action.STOP, Action.COMBO)]
            print("Policy (re)started.", flush=True)
        self.visible = visible_ids(frame)
        for action in actions:
            self.console.handle(action, self.visible)
        if not connected:
            self.console.disconnected()

        console = self.console
        if console.mode is Mode.FOLLOWING:
            if self.engaged != console.target_id:
                self.search.select(console.target_id)
                self.engaged = console.target_id
            self.follower.max_vx, self.follower.goal_m = console.speed_limit, console.goal_m
            reply, decision = super().answer_frame(packet, received, frame, follow)
            if self.out.state is State.TRACK:
                return reply, decision
            if self.out.state is not State.COAST:  # missing longer than the search's coast_s
                console.target_lost()
                self.engaged = None
            decision = Decision("target_missing", self.out.target_id)
            self.sent_yaw = 0.0
            return reply_to(packet, decision, self.out.head_yaw, self.out.head_pitch), decision

        self.engaged = None
        self.sent_yaw = 0.0
        if console.mode is Mode.MANUAL:
            return self.manual(packet, poll.readings.age)
        shown = console.target_id if console.target_id is not None else console.highlighted
        decision = Decision(console.mode.value, shown)
        return reply_to(packet, decision), decision

    def manual(self, packet, age):
        """Sticks -> forward speed up to the speed limit, turn rate and head angles. Stale readings: still."""
        if not age <= self.search.settings.stale_s:
            decision = Decision("manual_stale")
            return reply_to(packet, decision), decision
        sticks = self.controller.sticks(self.clock())
        (bx, by), (hx, hy) = ([deadband(sticks.get(axis, 0.0)) for axis in self.sticks[part]]
                              for part in ("body", "head"))
        # The link takes only forward vx (0 .. VX_MAX) and no sideways speed: pulling back stands.
        decision = Decision("manual", vx=self.console.speed_limit * max(0.0, by), yaw=-YAW_MAX_WALKING * bx + 0.0)  # + 0.0: no -0.0
        head_pitch = HEAD_PITCH_MIN * hy if hy > 0 else -HEAD_PITCH_MAX * hy  # up looks up; pitch is positive down
        return reply_to(packet, decision, -HEAD_YAW_MAX * hx, head_pitch), decision

    def report(self, decision):
        for text in self.console.take_messages():
            print(f"[operator] {text}", flush=True)
        c = self.console
        if c.mode is Mode.FOLLOWING:
            super().report(decision)
            self.shown = None
            return
        moving = (round(decision.vx, 2), round(decision.yaw, 2)) if c.mode is Mode.MANUAL else None
        shown = (c.mode, c.target_id, c.highlighted, tuple(self.visible), c.speed_limit, c.goal_m, moving)
        if shown != self.shown:
            self.shown = shown
            ids = ", ".join(f"[{i}]" if i == c.highlighted else str(i) for i in self.visible) or "none"
            target = "" if c.target_id is None else f" target {c.target_id}"
            motion = f"vx={decision.vx:+.2f}, yaw={decision.yaw:+.2f}" if moving else "standing"
            print(f"{c.mode.value}{target}: visible {ids}, speed limit {c.speed_limit:.2f} m/s, "
                  f"distance {c.goal_m:.1f} m, {motion}", flush=True)
