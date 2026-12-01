"""Preview received commands through the actual velocity input, without loading a policy."""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "booster8_live_follow"), str(HERE.parent / "deploy/booster8_deploy")]
from protocol import PORT, PolicyLink
from velocity_command import DEFAULT_LIMITS, VelocityCommandInput


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laptop", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    link = PolicyLink(args.laptop, args.port)
    commands = VelocityCommandInput(**DEFAULT_LIMITS)
    print("Polling", link.peer, flush=True)
    previous = None
    try:
        while True:
            link.update(commands)
            out = commands.step(.02)
            sample = (commands.status, round(float(out[0]), 2), round(float(out[2]), 2))
            if sample != previous:
                print("status=%s vx=%+.2f yaw=%+.2f" % sample, flush=True)
                previous = sample
            time.sleep(.02)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()


if __name__ == "__main__":
    main()
