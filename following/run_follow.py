"""Preview K1 person-follow requests. All subcommands write only to stdout."""
import argparse
import csv
import json
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace

from follower import Follower


def demo_frames():
    # All boxes fit inside a 640 x 480 frame. Each pose lasts 2 s in the gait replay.
    def person(cx, h, distance_m, track_id=7):
        return SimpleNamespace(class_name="person", track_id=track_id, distance_m=distance_m,
                               xyxy=(cx - 30, 240 - h / 2, cx + 30, 240 + h / 2))

    for name, tracks in [
        ("first_sighting", [person(320, 300, 1.0)]), ("stationary", [person(320, 300, 1.0)]),
        ("moving_away", [person(320, 200, 1.5)]), ("right", [person(500, 200, 1.5)]),
        ("left", [person(140, 200, 1.5)]), ("moving_closer", [person(320, 375, 0.8)]),
        ("disappeared", []), ("other_person", [person(320, 200, 1.5, 12)]),
        ("reappeared", [person(320, 240, 1.25)]), ("at_goal", [person(320, 300, 1.0)]),
    ]:
        yield name, tracks, 640, 480


def replay_frames(path, width, height):
    with open(path, encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                tracks = []
                for det in row["detections"]:
                    track_id = det.get("track_id")
                    if track_id is None and det["class_name"] == "person":
                        raise ValueError("person missing track_id; record with b8-detect --track")
                    box = tuple(float(v) for v in det["xyxy"])
                    if len(box) != 4:
                        raise ValueError("expected four xyxy coordinates")
                    tracks.append(SimpleNamespace(class_name=det["class_name"], track_id=track_id, xyxy=box,
                                                  distance_m=det.get("distance_m")))
                yield row["frame"], tracks, width, height
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}, line {line_no}: {exc}") from exc


def camera_frames(source, model, device):
    from booster8_perception import TRACK_CONF, Detector, Tracker
    from booster8_perception.cli import iter_frames

    detector = Detector(model, conf=TRACK_CONF, device=device, classes=["person"])
    tracker = Tracker()
    for name, frame, _, _ in iter_frames(source):
        tracks = tracker.update(detector.detect(frame), frame)
        height, width = frame.shape[:2]
        yield name, tracks, width, height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    demo = modes.add_parser("demo", help="synthetic tracks, no dependencies")
    demo.add_argument("--sim-script", action="store_true", help="print a timeline for b8 sim --script")
    replay = modes.add_parser("replay", help="reuse JSONL from b8-detect --track")
    replay.add_argument("path")
    replay.add_argument("--width", type=int, required=True)
    replay.add_argument("--height", type=int, required=True)
    camera = modes.add_parser("camera", help="use the team's detector and tracker")
    camera.add_argument("source", help="video path, webcam index, or relay URL")
    camera.add_argument("--model", default="yolo11n.pt")
    camera.add_argument("--device", default=None)
    for mode in (demo, replay, camera):
        mode.add_argument("--calibration-m", type=float, default=None,
                          help="use legacy RGB box-height ranging at this known starting distance")
        mode.add_argument("--goal-m", type=float, default=1.0, help="desired following distance")
        mode.add_argument("--target-id", type=int)
        mode.add_argument("--allow-reverse", action="store_true", help="preview backward corrections when too close")
    args = parser.parse_args()
    follower = Follower(args.calibration_m, args.goal_m, args.target_id, args.allow_reverse)
    if args.mode == "demo":
        frames = demo_frames()
    elif args.mode == "replay":
        if min(args.width, args.height) <= 0:
            parser.error("width and height must be positive")
        frames = replay_frames(args.path, args.width, args.height)
    else:
        frames = camera_frames(args.source, args.model, args.device)

    timeline = []
    sim = getattr(args, "sim_script", False)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if not sim:
        writer.writerow(["frame", "target_id", "state", "x_offset", "range_est_m", "vx_m_s", "vy_m_s", "yaw_rad_s"])
    try:
        with redirect_stdout(sys.stderr):  # isolate YOLO startup output from CSV
            for name, tracks, width, height in frames:
                d = follower.update(tracks, width, height)
                if sim:
                    timeline.append(f"2:{d.vx:.4f},0,{d.yaw:.4f}")
                else:
                    values = (d.offset, d.range_est_m, d.vx, 0.0, d.yaw)
                    writer.writerow([name, d.target_id, d.state,
                                     *["" if v is None else f"{v:.3f}" for v in values]])
    except KeyboardInterrupt:
        return
    if sim:
        print("; ".join(timeline))


if __name__ == "__main__":
    main()
