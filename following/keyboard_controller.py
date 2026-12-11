"""A pad emulated from key presses in a terminal, for trying the operator console without one.

Each button key holds its pad position down for hold_s, so every key press is one
button press. Stick keys push their stick fully for stick_s, which a held key's
auto-repeat keeps up. Keys are by position, like the bindings. booster_deploy reads
its own keys (x, r, w/a/s/d/q/e, space) in the policy's terminal, not this one.
End of input counts as a disconnected controller.
"""
import os
import select
import sys
import threading
import time
from types import MappingProxyType

from controller_input import Axis, ControllerState, Position as P

KEYS = MappingProxyType({
    "i": P.FACE_TOP, "l": P.FACE_RIGHT, "k": P.FACE_BOTTOM, "j": P.FACE_LEFT,
    "u": P.LB, "o": P.RB, "[": P.LT, "]": P.RT,
    "t": P.DPAD_UP, "g": P.DPAD_DOWN, "f": P.DPAD_LEFT, "h": P.DPAD_RIGHT,
    "-": P.BACK, "=": P.START, "+": P.START,
})
STICK_KEYS = MappingProxyType({  # key: (axis, value)
    "w": (Axis.LY, 1.), "s": (Axis.LY, -1.), "a": (Axis.LX, -1.), "d": (Axis.LX, 1.),
    "UP": (Axis.RY, 1.), "DOWN": (Axis.RY, -1.), "LEFT": (Axis.RX, -1.), "RIGHT": (Axis.RX, 1.),
})
ARROWS = {"\x1b[A": "UP", "\x1b[B": "DOWN", "\x1b[C": "RIGHT", "\x1b[D": "LEFT"}


def key_for(position, keys=KEYS):
    return next((k for k, p in keys.items() if p is position), None)


def help_text(bindings, keys=KEYS):
    lines = []
    for action, positions in bindings.items():
        where = ", ".join(f"{p.value} (key {key_for(p, keys) or 'none'})" for p in positions) or "unbound"
        lines.append(f"  {action.name:<13} {where}")
    lines.append("  manual body   left stick (keys w/s forward, a/d turn)")
    lines.append("  manual head   right stick (arrow keys)")
    return "\n".join(lines)


def split_keys(text):
    """Terminal input -> keys, with arrow escape sequences as UP, DOWN, LEFT, RIGHT."""
    keys, i = [], 0
    while i < len(text):
        arrow = next((name for seq, name in ARROWS.items() if text.startswith(seq, i)), None)
        keys.append(arrow or text[i])
        i += 3 if arrow else 1
    return keys


class KeyboardController:
    def __init__(self, sink, keys=KEYS, stick_keys=STICK_KEYS, hold_s=0.15, stick_s=0.6, clock=time.monotonic,
                 on_other=None):
        self.sink, self.keys, self.stick_keys, self.clock = sink, keys, stick_keys, clock
        self.hold_s, self.stick_s = hold_s, stick_s
        self.on_other = on_other  # called with any key that is not on the pad
        self.held = {}  # position -> release time
        self.deflected = {}  # axis -> (value, release time)
        self.connected = True

    def push(self):
        now = self.clock()
        self.held = {p: t for p, t in self.held.items() if t > now}
        self.deflected = {a: (v, t) for a, (v, t) in self.deflected.items() if t > now}
        self.sink.push(ControllerState(now, MappingProxyType(dict.fromkeys(self.held, 1.0)), self.connected,
                                       MappingProxyType({a: v for a, (v, _) in self.deflected.items()})))

    def key(self, key):
        if key in self.keys:
            self.held[self.keys[key]] = self.clock() + self.hold_s
        elif key in self.stick_keys:
            axis, value = self.stick_keys[key]
            self.deflected[axis] = value, self.clock() + self.stick_s
        elif self.on_other is not None:
            self.on_other(key)
        self.push()

    def run(self, fd, stop):
        """Read keys from fd until stop is set or the input ends; push a snapshot at least every 50 ms."""
        while not stop.is_set():
            if select.select([fd], [], [], 0.05)[0]:
                data = os.read(fd, 64)
                if not data:
                    break
                for key in split_keys(data.decode(errors="replace")):
                    self.key(key)
            else:
                self.push()
        self.connected = False
        self.push()

    def start(self, stop):
        """Read this terminal in cbreak mode in a thread (Ctrl-C still interrupts). Returns the thread."""
        fd = sys.stdin.fileno()
        if sys.stdin.isatty():
            import atexit
            import termios
            import tty

            saved = termios.tcgetattr(fd)
            atexit.register(termios.tcsetattr, fd, termios.TCSADRAIN, saved)
            tty.setcbreak(fd)
        thread = threading.Thread(target=self.run, args=(fd, stop), daemon=True)
        thread.start()
        return thread
