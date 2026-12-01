# Booster_8 person follower

Unzip the folder `following/` next to `perception/`, `deploy/`, and `b8` in your Booster_8 checkout. Commands below start in that repo root. Python 3.10+ is required. This add-on was built against the Nov 30 upload, commit `d49a091`.

## Start on a laptop

1. **Exercise the decisions.** Run `python following/run_follow.py demo`. This only needs Python. Each row is a scenario with the locked target ID, normalized horizontal offset, estimated range, and requested forward, lateral and yaw velocities. At 1.50 m centered, expect +0.200 m/s. At 1.50 m far right, expect zero forward speed and −0.300 rad/s. By default a close person gets zero forward speed. Add `--allow-reverse` to preview backing up (maximum 0.10 m/s).
2. **Exercise feedback and the deployment input.** From an environment with NumPy, run `python following/bench_follow.py` and `python -m unittest discover -s following/tests -v`. With uv and no existing NumPy install, prefix those commands with `uv run --no-project --with numpy`. The bench integrates the actual smoothed forward command at 50 Hz, updates an idealized box at 10 Hz, and moves the person away by 0.60 m over four seconds. The final distance and minimum separation after the person stops come from the simulated positions. The 0.10 m deadband is intentional. A proportional correction approaches its boundary gradually.
3. **Try the legacy RGB-only preview.** Mark a measured distance where an upright person's head and feet fit in the picture. Fix the camera pointing forward. Start a clip with only your intended target standing on the mark. Then have them step away, move to either side, walk closer, and leave the frame briefly. For calibration at 2 m and a 1.5 m goal, run the commands below. Change both distances for your setup.

```bash
uv sync --project perception --locked
uv run --project perception python following/run_follow.py camera walk.mp4 --device cpu --calibration-m 2 --goal-m 1.5 > follow.csv
```

The default `yolo11n.pt` may download on first use. Provide `--model /path/to/yolo11n.pt` for local weights. A webcam index such as `0` and the team's MJPEG URL also work in place of the video path. The camera mode only logs. Use unmirrored frames and check that a person on the robot's right produces negative yaw. Keep the head fixed for the calibration and the run. At a goal distance that crops the head or feet, the range estimate is unusable.

## Tune a clip without rerunning YOLO

Use your team's CLI once to save a labeled video and tracked boxes. Then replay the boxes with different goals or target IDs. Use the decoded input video's actual pixel dimensions for width and height. The example assumes 1280 × 720. The label on the annotated clip gives the track ID for this particular recording. With multiple people, specify `--target-id` if you know the intended track. Otherwise the follower waits for exactly one confirmed person.

```bash
uv run --project perception b8-detect walk.mp4 --classes person --track --save out --json out/tracks.jsonl
python following/run_follow.py replay out/tracks.jsonl --width 1280 --height 720 --calibration-m 2 --goal-m 1.5 > follow.csv
```

The team's JSONL doesn't contain dimensions or capture timestamps. Use one fixed-resolution clip per run. A track ID is local to that tracker run. In `run_follow.py`, reappearance under the original ID resumes following and a new ID requires a new selection. Legacy RGB runs also need a new calibration. The live follower takes the search target’s current perception distance. ByteTrack can also switch identities across occlusion, so compare IDs with the annotated video.

## Read the control law

* `camera_frames()` in `run_follow.py` uses the team's `iter_frames`, `Detector`, tracking confidence and `Tracker.update` once per frame, including frames with no detections.
* By default, live, camera preview and replay read `distance_m` from the selected person on each frame. Missing or invalid range gives zero body commands. Perception owns the calibration. For replay of calibrated JSONL, omit `--calibration-m` in the example above.
* The explicit offline `--calibration-m` mode stores their box height divided by image height at a known calibration distance. Its starting point is the prior `follow_dry_run.py`, which used a reference height ratio. Here the ratio is converted to an estimated optical-axis distance: **range estimate = measured calibration distance × reference height fraction / current height fraction**. Posture, camera pitch, occlusion, and zoom affect this estimate. The upload's RGB relay has no synchronized depth image.
* The normalized horizontal offset is zero at the middle, positive to the right. Commanded positive robot yaw is left. Outside an 0.08 center deadband, yaw is −0.60 × offset, capped at ±0.30 rad/s. At offsets of 0.45 or more in magnitude, the robot is asked to turn in place. Otherwise forward speed is 0.5 × the excess range error beyond 0.10 m, capped at 0.20 m/s. Sideways speed is always zero. With reverse disabled, moving inside the desired distance can leave a persistent error until the person steps away.
* A missing target, a vertically clipped box in RGB box-height mode, or invalid coordinates request zero. `Decision.apply(commands)` calls the team's `set(vx, 0, yaw_rate)` or `stop()`. A zero request starts a ramp toward zero. If frames cease entirely, the existing 0.5 s command timeout starts a ramp when the independently ticking policy notices it. Publishing an old decision repeatedly defeats that timeout.
* For a check against physical distance, record tape marks at 2.0, 2.5 and 1.5 m (or marks that fit your field of view). Compare the median `range_est_m` for each stationary hold with its mark. A stationary-camera clip measures the estimate and commands. Only a moving robot or a feedback simulation measures distance-holding performance.

## Run the walking-policy checks

Fast route for a laptop with the team's training/sim environment: this sends the demo's actual command decisions through the existing MuJoCo runner. Bash syntax:

```bash
script=$(python following/run_follow.py demo --sim-script)
bash b8 sim checkpoints/hw3_ckpt2_tall.onnx --script "$script"
```

Each demo pose lasts two simulated seconds. The team's scorer skips the first second of each segment and compares commanded and achieved body velocities. Inspect its segment table and PASS/FAIL.

To feed **your own recorded clip** into the official booster_deploy MuJoCo environment, use the additional task. The CSV is read at the original constant video frame rate in simulated time. It must have one row per video frame. A live stream can skip frames and has no capture timestamps, so its CSV is unsuitable for timing validation.

From the booster_deploy root on Linux, with its usual environment and simulation assets installed (replace paths and FPS):

```bash
# Skip the first symlink if the team's original task is already installed.
ln -s /absolute/path/to/Booster_8/deploy/booster8_deploy tasks/booster8_deploy
ln -s /absolute/path/to/Booster_8/following/booster8_follow_replay tasks/booster8_follow_replay
python scripts/deploy.py --list
B8_FOLLOW_CSV=/absolute/path/to/follow.csv B8_FOLLOW_FPS=30 \
  python scripts/deploy.py --task booster8_follow_replay --mujoco
```

Use booster_deploy's usual prepare/start controls. Inspect the command transitions, turn direction, fall behavior, and stop at end of file. The replay provider selects the latest row due, updates the team's velocity input once per row, and requests a controlled stop at EOF. Recorded pixels are independent of the simulated robot's movement. The 1-D bench above is the closed-loop test.

## Connection to live deployment

The walking policy already owns the joint commands and the `VelocityCommandInput` instance. When integrating fresh observations in that same process, call `follower.update(tracks, width, height).apply(commands)` per new frame. The policy calls `commands.step(policy_dt)` on its own clock. When perception runs in a different process, as on the robot, [LIVE.md](LIVE.md) describes the link: `live_follow.py` combines this follower with the lost-person search and head control, and `booster8_live_follow` is the policy side. Freshness is checked at the receiver because the current MJPEG feed supplies no capture timestamps. CSV replay is registered only for MuJoCo.

## Reference implementation

In nebius_k1, robot_client.py streams RGB/depth and executes commands. The actual follow loop in server.py uses horizontal error and target range, falls back to box width if depth is absent, and defines additional depth-based obstacle behaviors. Its CLI defaults to a 1 m goal. This project reuses the shared center/range feedback idea with the team's existing tracker and custom ONNX walking policy. The follower itself computes body velocities and has no head steering or obstacle sensing. Live, the head is turned by the search.

[Reference client](https://github.com/arminforoughi/nebius_k1/blob/main/robot_client.py) · [Reference follow loop](https://github.com/arminforoughi/nebius_k1/blob/main/server.py#L981)
