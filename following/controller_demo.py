"""Keyboard demo of the operator console: the live brain and policy link with a made-up scene, no robot.

Everything between the keys and the velocity command is the real code: the keys
emulate a pad (keyboard_controller.py), ControllerBrain answers the polls of a
PolicyLink over UDP on 127.0.0.1, and the policy side runs the actual
VelocityCommandInput and HeadCommandInput. Instead of a camera and YOLO, three
people stand in front of a robot that walks and turns exactly as commanded.

    python following/controller_demo.py                       # interactive, keys below
    python following/controller_demo.py --script "1:i; .5:o; .5:l; 4:h; 1:-"

Besides the pad keys: 1, 2, 3 hide or show a person; 0 disconnects or reconnects
the pad; Ctrl-C ends. --script takes "<seconds to wait>:<key>" steps (UP, DOWN, LEFT
and RIGHT for the arrow keys), then runs --tail s.
"""
import argparse
import math
import socket
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "booster8_live_follow"), str(HERE.parent / "perception"),
                str(HERE.parent / "deploy/booster8_deploy")]
from booster8_perception.detector import Detection
from controller_input import DEFAULT_BINDINGS, ControllerInput
from follower import Follower
from head_command import HeadCommandInput
from keyboard_controller import KeyboardController, help_text
from live_follow import next_poll
from operator_console import ControllerBrain
from protocol import PolicyLink, Readings
from velocity_command import DEFAULT_LIMITS, VelocityCommandInput

WIDTH, HEIGHT, FX = 640, 480, 480.0
DT = 0.02  # policy step
INFERENCE_S = 0.03  # made-up detection time per poll
PEOPLE = {3: (2.2, 0.3), 7: (2.6, -0.9), 12: (3.0, 1.0)}  # track ID: start (x forward, y left), m


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class World:
    """The robot's pose, integrated from the command, and people who sway slowly; ID 3 walks off and back."""

    def __init__(self, clock=time.monotonic):
        self.lock = threading.Lock()
        self.clock, self.start = clock, clock()
        self.x = self.y = self.yaw = 0.0
        self.hidden = set()

    def move(self, vx, yaw_rate, dt):
        with self.lock:
            self.x += vx * math.cos(self.yaw) * dt
            self.y += vx * math.sin(self.yaw) * dt
            self.yaw = wrap(self.yaw + yaw_rate * dt)

    def people(self):
        t = self.clock() - self.start
        for i, (track_id, (x, y)) in enumerate(PEOPLE.items()):
            if track_id not in self.hidden:
                yield track_id, (x + (1.0 - math.cos(0.15 * t) if track_id == 3 else 0.0),
                                 y + 0.2 * math.sin(0.3 * t + i))

    def detections(self, head_yaw):
        with self.lock:
            rx, ry, ryaw = self.x, self.y, self.yaw
        found = []
        for track_id, (x, y) in self.people():
            distance = math.hypot(x - rx, y - ry)
            bearing = wrap(math.atan2(y - ry, x - rx) - ryaw - head_yaw)
            if distance < 0.3 or abs(bearing) > math.atan(WIDTH / 2 / FX):
                continue
            u, h = WIDTH / 2 - FX * math.tan(bearing), min(HEIGHT - 2, FX * 1.7 / distance)
            x1, x2 = max(0.0, u - 0.18 * h), min(float(WIDTH), u + 0.18 * h)
            if x2 - x1 > 4:
                found.append(Detection(0, "person", 0.9, (x1, (HEIGHT - h) / 2, x2, (HEIGHT + h) / 2), track_id,
                                       distance))
        return found


def run_policy(link, commands, head, world, stop):
    previous = None
    while not stop.is_set():
        tick = time.monotonic()
        head_yaw, head_pitch = (float(a) for a in head.angles)
        link.update(commands, head, Readings(head_yaw, head_pitch, world.yaw, 0.0))
        out = commands.step(DT)
        head.step(DT)
        world.move(float(out[0]), float(out[2]), DT)
        sample = (commands.status, round(float(out[0]) * 20) / 20, round(float(out[2]) * 20) / 20)
        if sample != previous:
            print("  policy: %s vx=%+.2f yaw=%+.2f" % sample, flush=True)
            previous = sample
        time.sleep(max(0.0, DT - (time.monotonic() - tick)))


def run_brain(sock, brain, world, head, stop):
    def observe():
        time.sleep(INFERENCE_S)
        return world.detections(float(head.angles[0])), WIDTH, HEIGHT

    while not stop.is_set():
        sock.settimeout(0.2)  # next_poll leaves the socket blocking
        try:
            poll = next_poll(sock, "127.0.0.1")
        except TimeoutError:
            continue
        if poll is None:
            continue
        received = time.monotonic()
        packet, addr = poll
        reply, decision = brain.answer(packet, received, observe)
        sock.sendto(reply, addr)
        brain.report(decision)


def parse_script(text):
    steps = []
    for part in filter(None, (p.strip() for p in text.split(";"))):
        seconds, key = part.split(":", 1)
        if len(key) != 1 and key.strip() not in ("UP", "DOWN", "LEFT", "RIGHT"):
            raise ValueError(f"bad script step {part!r}: one key, or UP, DOWN, LEFT, RIGHT, after the colon")
        steps.append((float(seconds), key.strip() if len(key.strip()) > 1 else key))
    return steps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--script", help='"<seconds>:<key>; ..." instead of the keyboard, e.g. "1:i; .5:o; .5:l"')
    parser.add_argument("--tail", type=float, default=2.0, help="seconds to run after the script (default 2)")
    parser.add_argument("--goal-m", type=float, default=1.5)
    args = parser.parse_args(argv)

    world, stop = World(), threading.Event()
    controller = ControllerInput(DEFAULT_BINDINGS)
    keyboard = None

    def other_key(ch):
        if ch in "123":
            track_id = list(PEOPLE)[int(ch) - 1]
            world.hidden ^= {track_id}
            print(f"[scene] ID {track_id} {'hidden' if track_id in world.hidden else 'back'}", flush=True)
        elif ch == "0":
            keyboard.connected = not keyboard.connected
            print(f"[scene] pad {'connected' if keyboard.connected else 'DISCONNECTED'}", flush=True)

    keyboard = KeyboardController(controller, on_other=other_key)
    brain = ControllerBrain(Follower(goal_m=args.goal_m), FX, controller=controller)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        link = PolicyLink("127.0.0.1", sock.getsockname()[1])
        commands, head = VelocityCommandInput(**DEFAULT_LIMITS), HeadCommandInput()
        threads = [threading.Thread(target=run_policy, args=(link, commands, head, world, stop), daemon=True),
                   threading.Thread(target=run_brain, args=(sock, brain, world, head, stop), daemon=True)]
        for thread in threads:
            thread.start()
        print("Pad keys:\n" + help_text(DEFAULT_BINDINGS) + "\nScene: 1/2/3 hide/show IDs "
              + ", ".join(map(str, PEOPLE)) + "; 0 disconnect/reconnect the pad; Ctrl-C ends.", flush=True)
        try:
            if args.script is None:
                keyboard.start(stop).join()
            else:
                for seconds, key in parse_script(args.script) + [(args.tail, None)]:
                    end = time.monotonic() + seconds
                    while time.monotonic() < end:
                        keyboard.push()
                        time.sleep(0.05)
                    if key is not None:
                        print(f"[key] {key!r}", flush=True)
                        keyboard.key(key)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            for thread in threads:
                thread.join(1)
            link.close()
    print(f"Robot moved {math.hypot(world.x, world.y):.2f} m, turned {math.degrees(world.yaw):+.0f} deg; "
          f"mode {brain.console.mode.value}, target {brain.console.target_id}, "
          f"speed limit {brain.console.speed_limit:.2f} m/s", flush=True)
    return brain


if __name__ == "__main__":
    main()
