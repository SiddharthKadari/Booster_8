"""Preview received commands through the actual velocity and head inputs, without loading a policy.

The readings it polls with are made up: the head is where the head input puts it
and the body has turned by exactly the commanded yaw.
"""
import argparse
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "booster8_live_follow"), str(HERE.parent / "deploy/booster8_deploy")]
from head_command import HeadCommandInput
from protocol import PORT, PolicyLink, Readings
from velocity_command import DEFAULT_LIMITS, VelocityCommandInput


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laptop", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    link = PolicyLink(args.laptop, args.port)
    commands = VelocityCommandInput(**DEFAULT_LIMITS)
    head = HeadCommandInput()
    body_yaw = 0.
    print("Polling", link.peer, flush=True)
    previous = None
    try:
        while True:
            measured_head_yaw, measured_head_pitch = (float(a) for a in head.angles)
            link.update(commands, head, Readings(measured_head_yaw, measured_head_pitch,
                                                 math.atan2(math.sin(body_yaw), math.cos(body_yaw)), 0.))
            out = commands.step(.02)
            head.step(.02)
            body_yaw += float(out[2]) * .02
            sample = (commands.status, round(float(out[0]), 2), round(float(out[2]), 2),
                      head.status, *(round(a, 2) for a in link.target_head))
            if sample != previous:
                print("status=%s vx=%+.2f yaw=%+.2f head=%s target_head_yaw=%+.2f target_head_pitch=%+.2f" % sample,
                      flush=True)
                previous = sample
            time.sleep(.02)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()


if __name__ == "__main__":
    main()
