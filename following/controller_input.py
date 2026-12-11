"""Hardware-independent game controller input for the live follower's operator console.

Buttons and sticks are named by where they are on the pad (Position, Axis), never by
their printed label, so one set of bindings works for the Booster remote,
Xbox-layout pads (GameSir in Xbox mode) and PlayStation pads. A Profile names each
position's input on one kind of pad. A provider turns what a device reports into
ControllerState snapshots and pushes them into a ControllerInput, which turns
button presses into operator Actions and keeps the newest stick positions for the
brain to poll.

The robot's own button combinations (RESERVED_COMBOS) go before ours: while their
modifier is held, their other button does nothing here, and a modifier bound to an
action acts when it is released, unless it was part of a combination.

No device is read here. The keyboard (keyboard_controller.py) and MockController
are the providers so far; the robot's remote still needs one (CONTROLLER.md).
"""
import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Mapping


class Position(Enum):
    FACE_TOP = "FACE_TOP"
    FACE_RIGHT = "FACE_RIGHT"
    FACE_BOTTOM = "FACE_BOTTOM"
    FACE_LEFT = "FACE_LEFT"
    LB = "LB"  # left shoulder button
    RB = "RB"
    LT = "LT"  # left trigger: analog on most pads, a button on the Booster remote
    RT = "RT"
    BACK = "BACK"  # left small button: minus, select, view, share/create
    START = "START"  # right small button: plus, start, menu, options
    HOME = "HOME"
    LS = "LS"  # stick clicks
    RS = "RS"
    DPAD_UP = "DPAD_UP"
    DPAD_DOWN = "DPAD_DOWN"
    DPAD_LEFT = "DPAD_LEFT"
    DPAD_RIGHT = "DPAD_RIGHT"
    TOUCHPAD = "TOUCHPAD"  # PlayStation only


class Axis(Enum):
    LX = "LX"  # -1 .. 1, positive right
    LY = "LY"  # positive up (pushed away from the operator)
    RX = "RX"
    RY = "RY"


class Action(Enum):
    STOP = "stop"  # software safety stop, latched until rearmed with SELECT
    MODE = "mode"  # manual/automatic switch
    SELECT = "select"  # start tracking: choose a person (also rearms after STOP)
    CONFIRM = "confirm"  # follow the chosen person
    CANCEL = "cancel"  # forget the target and stand
    PAUSE = "pause"  # pause/resume following, keeping the target
    PREV = "prev"  # previous visible person ID
    NEXT = "next"  # next visible person ID
    SPEED_DOWN = "speed_down"
    SPEED_UP = "speed_up"
    DISTANCE_UP = "distance_up"  # following distance
    DISTANCE_DOWN = "distance_down"
    COMBO = "combo"  # a reserved combination was pressed (not bindable): the robot changes mode


P = Position
DEFAULT_BINDINGS = MappingProxyType({
    Action.STOP: (P.BACK,),
    Action.MODE: (P.START,),
    Action.SELECT: (P.FACE_TOP,),
    Action.CONFIRM: (P.FACE_RIGHT,),
    Action.CANCEL: (P.FACE_LEFT,),
    Action.PAUSE: (P.FACE_BOTTOM,),
    Action.PREV: (P.LB,),
    Action.NEXT: (P.RB,),
    Action.SPEED_DOWN: (P.LT,),
    Action.SPEED_UP: (P.RT,),
    Action.DISTANCE_UP: (P.DPAD_UP,),
    Action.DISTANCE_DOWN: (P.DPAD_DOWN,),
})
# Manual mode: (x, y) axes of the stick for body movement and for the head.
DEFAULT_STICKS = MappingProxyType({"body": (Axis.LX, Axis.LY), "head": (Axis.RX, Axis.RY)})

# The robot's remote acts on these (deploy/README.md). They win over this console's single-button actions.
RESERVED_COMBOS = MappingProxyType({
    (P.LT, P.BACK): "robot remote: LT + minus switches to damping",
    (P.LT, P.START): "robot remote: LT + plus switches to standing",
})
# booster_deploy reads these only until the policy runs (prepare_mode "standing", which every Booster_8 task
# uses), and the brain drops presses from before the policy's first poll. In prepare_mode "walking" it reads A
# while the policy runs, so binding A is then refused.
STARTUP_BUTTONS = MappingProxyType({
    P.FACE_BOTTOM: "booster_deploy: A (evdev BTN_A, remote field a) starts the policy",
    P.FACE_LEFT: "booster_deploy: X (evdev BTN_X, remote field x) enters custom mode and the prepare pose",
})
RESERVED = MappingProxyType({P.HOME: "controller power and pairing"})


@dataclass(frozen=True)
class Profile:
    """The input names of one kind of pad, by position; axes: (name, sign that makes it right/up positive)."""
    name: str
    inputs: Mapping[Position, str]
    axes: Mapping[Axis, tuple] = field(default_factory=lambda: MappingProxyType({a: (a.value, 1) for a in Axis}))
    note: str = ""

    def label(self, position):
        return self.inputs.get(position, f"<no {position.value}>")


_DPAD = {P.DPAD_UP: "Up", P.DPAD_DOWN: "Down", P.DPAD_LEFT: "Left", P.DPAD_RIGHT: "Right"}
XBOX = Profile("xbox", MappingProxyType({
    P.FACE_TOP: "Y", P.FACE_RIGHT: "B", P.FACE_BOTTOM: "A", P.FACE_LEFT: "X", P.LB: "LB", P.RB: "RB",
    P.LT: "LT", P.RT: "RT", P.BACK: "View", P.START: "Menu", P.HOME: "Xbox", P.LS: "LS", P.RS: "RS", **_DPAD}),
    note="Xbox layout; also GameSir and other pads in Xbox (X-input) mode. Nintendo layouts swap A/B and X/Y.")
PLAYSTATION = Profile("playstation", MappingProxyType({
    P.FACE_TOP: "Triangle", P.FACE_RIGHT: "Circle", P.FACE_BOTTOM: "Cross", P.FACE_LEFT: "Square",
    P.LB: "L1", P.RB: "R1", P.LT: "L2", P.RT: "R2", P.BACK: "Create", P.START: "Options", P.HOME: "PS",
    P.LS: "L3", P.RS: "R3", P.TOUCHPAD: "Touchpad", **_DPAD}))
# Field names of RemoteControllerState (booster_robotics_sdk idl/b1/RemoteControllerState.h, as read by
# booster_deploy's /remote_controller_state fallback). booster_deploy drives vx = -ly, vy = -lx, yaw = -rx.
BOOSTER_REMOTE = Profile("booster_remote", MappingProxyType({
    P.FACE_TOP: "y", P.FACE_RIGHT: "b", P.FACE_BOTTOM: "a", P.FACE_LEFT: "x", P.LB: "lb", P.RB: "rb",
    P.LT: "lt", P.RT: "rt", P.BACK: "back", P.START: "start", P.LS: "ls", P.RS: "rs",
    P.DPAD_UP: "hat_u", P.DPAD_DOWN: "hat_d", P.DPAD_LEFT: "hat_l", P.DPAD_RIGHT: "hat_r"}),
    MappingProxyType({Axis.LX: ("lx", 1), Axis.LY: ("ly", -1), Axis.RX: ("rx", 1), Axis.RY: ("ry", -1)}),
    "Triggers are buttons. Label positions, back/start being minus/plus, and the sign of ry are unverified.")
PROFILES = MappingProxyType({p.name: p for p in (XBOX, PLAYSTATION, BOOSTER_REMOTE)} | {"gamesir": XBOX})


def parse_bindings(text, base=DEFAULT_BINDINGS):
    """"STOP=BACK; PAUSE=FACE_BOTTOM,RS" -> base with those actions rebound ("CANCEL=" unbinds)."""
    bindings = dict(base)
    for part in filter(None, (p.strip() for p in text.split(";"))):
        try:
            name, positions = part.split("=")
            action = Action[name.strip().upper()]
            if action is Action.COMBO:
                raise KeyError
            bindings[action] = tuple(Position[p.strip().upper()] for p in positions.split(",") if p.strip())
        except (ValueError, KeyError):
            raise ValueError(f"bad binding {part!r}; expected ACTION=POSITION[,POSITION], e.g. STOP=BACK") from None
    return MappingProxyType(bindings)


def check_bindings(bindings, profile, prepare_mode="standing", allow=()):
    """Raise ValueError unless every binding can be pressed on this pad without a conflict.

    prepare_mode: the booster_deploy task's (Booster_8 tasks: "standing").
    allow: reserved positions the team has decided to share anyway.
    """
    errors = []
    if not bindings.get(Action.STOP):
        errors.append("the software stop (STOP) must be bound")
    owner = {}
    for action, positions in bindings.items():
        for position in positions:
            if position in owner and owner[position] is not action:
                errors.append(f"{position.value} is bound to both {owner[position].name} and {action.name}")
            owner[position] = action
            if position in allow:
                pass
            elif position in RESERVED:
                errors.append(f"{action.name} on {position.value}: reserved, {RESERVED[position]}")
            elif position in STARTUP_BUTTONS and prepare_mode != "standing":
                errors.append(f"{action.name} on {position.value}: in prepare_mode {prepare_mode!r}, "
                              f"{STARTUP_BUTTONS[position]} while the policy runs")
            if position not in profile.inputs:
                errors.append(f"{action.name} on {position.value}: the {profile.name} pad has no such input")
    if errors:
        raise ValueError("; ".join(errors))


@dataclass(frozen=True)
class ControllerState:
    """One snapshot of a pad.

    values: buttons and triggers, 0 released .. 1 fully pressed (buttons are 0 or 1); absent is 0.
    axes: sticks, -1 .. 1, positive right and up; absent is 0.
    """
    stamp: float
    values: Mapping[Position, float]
    connected: bool = True
    axes: Mapping[Axis, float] = MappingProxyType({})


def _number(value, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(max(value, low), high) if math.isfinite(value) else 0.0


def state_from_raw(raw, profile, stamp, connected=True):
    """{input name on this pad: bool, 0..1 or a stick's -1..1} -> ControllerState. Other names are ignored."""
    position = {name: p for p, name in profile.inputs.items()}
    values = {position[name]: _number(value, 0., 1.) for name, value in raw.items() if name in position}
    axes = {axis: sign * _number(raw[name], -1., 1.) for axis, (name, sign) in profile.axes.items() if name in raw}
    return ControllerState(stamp, MappingProxyType(values), connected, MappingProxyType(axes))


REMOTE_REMOVED = 0x606  # booster_robotics_sdk RemoteControllerEvent::REMOVE


def state_from_remote(msg, stamp, profile=BOOSTER_REMOTE):
    """A RemoteControllerState message (anything with its fields) -> ControllerState."""
    if getattr(msg, "event", 0) == REMOTE_REMOVED:
        return ControllerState(stamp, MappingProxyType({}), connected=False)
    names = [*profile.inputs.values(), *(name for name, _ in profile.axes.values())]
    return state_from_raw({name: getattr(msg, name) for name in names if hasattr(msg, name)}, profile, stamp)


class EdgeDetector:
    """Button presses -> actions, with press/release thresholds for analog triggers.

    A button acts when pressed, except a combination's modifier, which acts when
    released if no combination was pressed during that hold. A reserved combination
    gives Action.COMBO instead of its buttons' actions. The first snapshot after a
    (re)connect only records what is held: a button already down is not a press.
    """

    def __init__(self, bindings=DEFAULT_BINDINGS, press=0.6, release=0.4, combos=RESERVED_COMBOS):
        if not 0 < release < press <= 1:
            raise ValueError("thresholds must satisfy 0 < release < press <= 1")
        self.press, self.release, self.combos = press, release, combos
        self.modifiers = {modifier for modifier, _ in combos}
        self.action = {p: a for a, positions in bindings.items() for p in positions}
        self.reset()

    def reset(self):
        self.down = None  # positions held in the last snapshot; None until primed
        self.spent = set()  # modifiers held through a combination

    def update(self, state):
        if not state.connected:
            self.reset()
            return []
        before = self.down
        self.down = frozenset(p for p, v in state.values.items()
                              if v >= self.press or (before is not None and p in before and v > self.release))
        if before is None:
            return []
        pressed, released = self.down - before, before - self.down
        actions, suppressed = [], set()
        for modifier, other in self.combos:
            if {modifier, other} <= self.down and {modifier, other} & pressed:
                suppressed |= {modifier, other}
                self.spent.add(modifier)
                actions.append(Action.COMBO)
        for position in pressed - suppressed - self.modifiers:
            actions.append(self.action.get(position))
        for position in released & self.modifiers:
            if position not in self.spent:
                actions.append(self.action.get(position))
            self.spent.discard(position)
        unique = list(dict.fromkeys(a for a in actions if a is not None))
        return sorted(unique, key=lambda a: a not in (Action.STOP, Action.COMBO))  # stopping first


class ControllerInput:
    """Where providers push snapshots, from any thread, and the brain polls once per cycle.

    Disconnected: the last snapshot says so, or is older than timeout_s.
    """

    def __init__(self, bindings=DEFAULT_BINDINGS, timeout_s=0.5, clock=time.monotonic, **thresholds):
        self.bindings = bindings
        self.timeout_s = timeout_s
        self.clock = clock
        self.edges = EdgeDetector(bindings, **thresholds)
        self._lock = threading.Lock()
        self._queue = []
        self._last = None

    def push(self, state):
        with self._lock:
            self._queue += self.edges.update(state)
            self._last = state

    def _connected(self, now):
        last = self._last
        return last is not None and last.connected and 0 <= now - last.stamp <= self.timeout_s

    def poll(self, now=None):
        """(actions since the last poll, connected now)."""
        now = self.clock() if now is None else now
        with self._lock:
            actions, self._queue = self._queue, []
            connected = self._connected(now)
            if not connected:
                self.edges.reset()  # a button held when it comes back is not a press
        return actions, connected

    def sticks(self, now=None):
        """{Axis: -1..1} of the newest snapshot; all zero while disconnected."""
        now = self.clock() if now is None else now
        with self._lock:
            return dict(self._last.axes) if self._connected(now) else {}


class MockController:
    """Test and demo provider: holds positions and sticks and pushes each change into a ControllerInput."""

    def __init__(self, sink, clock=time.monotonic):
        self.sink, self.clock = sink, clock
        self.values, self.axes = {}, {}
        self.connected = True

    def push(self):
        self.sink.push(ControllerState(self.clock(), MappingProxyType(dict(self.values)), self.connected,
                                       MappingProxyType(dict(self.axes))))

    def press(self, position, value=1.0):
        self.values[position] = value
        self.push()

    def release(self, position):
        self.values.pop(position, None)
        self.push()

    def tap(self, position):
        self.press(position)
        self.release(position)

    def stick(self, x_axis, x, y_axis, y):
        self.axes.update({x_axis: x, y_axis: y})
        self.push()

    def disconnect(self):
        self.connected = False
        self.push()

    def connect(self):
        self.connected = True
        self.push()
