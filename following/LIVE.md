# Live K1 follower

Three programs run **on the robot** and talk over 127.0.0.1. A laptop only copies files and opens SSH terminals.

```text
camera relay  (perception/robot/head_cam_relay.py)
    | HTTP 127.0.0.1:8080, MJPEG
brain         (following/live_follow.py): YOLO + ByteTrack, PersonSearch (who to follow, looking around), Follower (how to walk)
    | UDP 127.0.0.1:8765    poll: measured head yaw, head pitch, body yaw, their age, session id
    |                       reply: vx, yaw, target head yaw, target head pitch
policy        (booster_deploy task booster8_live_follow): walking policy with velocity and head inputs
```

* **The robot follows anyone it detects.** It cannot tell people apart, so after losing someone it may follow a different person.
* When it has not seen the person for 10 s it looks around, turns its body and looks again, for at most 90 s. Then it gives up and stands until the operator types `r` and Enter in the brain's terminal. States and timing: [perception/README.md](../perception/README.md#looking-for-a-lost-person).
* The head moves only while the body stands, with one exception: it recenters while the body turns toward a person it has found.
* A gradual stop is not an emergency stop. Nothing here avoids obstacles. Keep the area around the robot clear, also behind it and to its sides: it turns.

## 1. Exercise the whole connection on one laptop

No robot needed. Use three PowerShell terminals in the Booster_8 root. Install the team's environment once with `uv sync --project perception`. Each line below is a separate command.

**Terminal A** starts the camera relay with webcam 0. For an offline test you can replace 0 with a raw video file, such as walk.mp4. The relay loops video files. The stock webcam relay supplies RGB only. To exercise following, use perception with a calibrated distance for each track.

```powershell
uv run --project perception python perception/robot/head_cam_relay.py --source 0 --host 127.0.0.1
```

**Terminal B** starts the brain. Put one person in view. When perception reports a valid distance, the brain prints the ID and meters. Press Enter once to enable replies. Initial model loading may take time. 500 is only a guess for a 640-pixel-wide webcam picture. See [Focal length](#focal-length---fx).

```powershell
uv run --project perception python following/live_follow.py --goal-m 1.5 --fx 500 --device cpu
```

**Terminal C** runs the policy's receiving code and the velocity and head inputs in a monitor, with no actuators attached. It reports made-up readings: the head is where the head input puts it, and the body has turned by exactly the commanded yaw.

```powershell
uv run --project perception python following/monitor_live.py
```

Stand still until B shows you are being followed. Move away while centered, then to the camera's right. Expect positive vx for the first case and negative yaw for the second. Walk out of frame: B prints `coast`, `wait`, and after 10 s `head_search` and `body_search`, while C shows the head angles and the turns. The fixed webcam does not move with the pretend head and body, so where the search believes you are when you come back is made up. Interrupt B: C should reach zero velocity and `head=timeout`.

If B prints decisions but C never shows active, check inference latency. Each poll must finish within 450 ms, including capture, and faster for a full look around (see **Cycle time** in [section 3](#3-run-on-the-robot)). Use a CUDA-enabled perception environment and `--device cuda:0` if the CPU misses the deadline. Use `uv run --project perception python -m unittest discover -s following/tests -v` for deterministic checks.

## 2. Copy the files to the robot

The perception weights are not in the repo. Download them once on a laptop with internet, from the Booster_8 root (leaves `yolo11n.pt` there):

```bash
uv run --project perception python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

Then copy what the three programs need, with their paths, from the Booster_8 root:

```bash
rsync -av --relative --exclude __pycache__ \
  following perception/booster8_perception perception/robot \
  deploy/booster8_deploy checkpoints/hw3_ckpt2_tall.onnx yolo11n.pt \
  USER@ROBOT_IP:Booster_8/
```

The packages of this repo need no installation: `live_follow.py` finds them in the copied folder. What they depend on (Ultralytics with PyTorch, `lap`, OpenCV and NumPy for the brain) has to be there. How to install those depends on the K1 model and its computer, and is not settled.

On the robot, register the tasks once in its booster_deploy folder. Skip any symlink already there.

```bash
cd <path/to/booster_deploy>
ln -s ~/Booster_8/deploy/booster8_deploy tasks/booster8_deploy
ln -s ~/Booster_8/following/booster8_live_follow tasks/booster8_live_follow
source .venv/bin/activate
python scripts/deploy.py --list | grep booster8
```

## Focal length (`--fx`)

The search turns a person's place in the picture into an angle, so it needs the focal length `fx` **in pixels at the width of the relayed picture**. It is required, and there is no default, because the robot's camera has not been measured yet. With the camera running on the robot:

```bash
ros2 topic list | grep -i camera_info
ros2 topic echo --once <camera info topic>          # width: W,  k: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
curl -s http://127.0.0.1:8080/snapshot.jpg -o /tmp/relay.jpg && file /tmp/relay.jpg   # relayed width w
```

Use `--fx = k[0] * w / W`, and optionally `--cx = k[2] * w / W` (default: the middle of the picture). For example, `fx` 640 at 1280 pixels is 320 when relayed at 640. Take the CameraInfo of the same image topic that the relay shows. If there is none, put a mark straight ahead at distance Z and a second one X to its side: `fx` is their distance in relayed pixels times Z / X.

A wrong value scales every angle away from the picture's center. A value that is too small makes people seem further to the side, and one that is too large makes them seem nearer the middle. Turns toward a found person then stop short or go too far until the next picture corrects them, the side last seen stays right, and with several people the search can pick the wrong one or lose a person while its head moves. Steering while following does not use `fx`. It cannot break the rules for motion: head only while the body stands, and the speed limits.

## 3. Run on the robot

**First on the gantry**, hand on Ctrl-C, with [deploy/README.md](../deploy/README.md#run-on-the-robot) read and head commands tried alone. Do a whole round there before the floor: follow, walk out of view, head search, body turn, found, give up, `r`.

Open an SSH connection and `tmux new -s follow`, so that a lost connection does not end the programs (`tmux attach -t follow` brings them back). Use three windows (Ctrl-b c opens one, Ctrl-b n switches).

**Window 1: camera relay**, with the source that works on your robot. The ROS 2 alternative is `--source ros2 --topic YOUR_VERIFIED_RGB_TOPIC`.

```bash
cd ~/Booster_8
python3 perception/robot/head_cam_relay.py --source boosteros --host 127.0.0.1
```

**Window 2: policy.** Press **X** for the default pose, and **not A yet**.

```bash
cd <path/to/booster_deploy>
source .venv/bin/activate
python scripts/deploy.py --task booster8_live_follow
```

**Window 3: brain.** Its Python needs the packages named above.

```bash
cd ~/Booster_8
python3 following/live_follow.py --model yolo11n.pt --goal-m 1.5 --fx YOUR_FX
```

With the robot in its default pose, put one person in view. Check the reported distance, then press Enter to start answering. Then press **A** in the usual way to start the policy (or `r` in the policy's window, which is something else than `r` in the brain's). The robot stands at first. Once it has seen a person in 5 pictures in a row, it turns toward them and follows. **With nobody confirmed for 10 s, it looks around and then turns its body**, up to three times 90 degrees at 0.6 rad/s. Stay clear of it.

* **Brain terminal:** prints every decision while following, and otherwise every change of state. `r` and Enter forgets everyone and starts the search over from standing still, in any state. It is the only way on after `The search gave up`, apart from restarting the policy.
* **Policy restart:** the search starts over by itself. Nothing turns before it has decided so again, and the head command starts from where the head is measured then.
* **Cycle time:** the link tolerates replies up to 450 ms after the poll, but a full look at all five angles needs a poll cycle under about 0.25 s. Slower cycles skip angles on the far side (the side looked at second), because the head target moves at most 0.08 rad per cycle and an angle not reached in 4 s is passed over. To see the cycle time, count the decisions while the robot is following, one line per cycle: start the brain with `| tee /tmp/brain.log` at the end, and run this in another window. 10 s divided by the number it prints is the cycle time, so it should print more than 40.

  ```bash
  timeout --foreground 10 tail -n 0 -f /tmp/brain.log | grep -c vx=
  ```
* **Range input.** Perception must set `distance_m` on each tracked person for the current frame. Use meters and return `None` when a reading is unavailable. In the December 1 RGB snapshot, detections have no measured range until the perception patch supplies it. The runner waits at startup for its first valid reading. In TRACK, missing or invalid range requests zero forward and turning velocity for that observation. The search still chooses the target and handles target loss.
* **Stopping:** Ctrl-C in the policy's window ends the run. Ctrl-C in the brain's window, or a crash of it, stops the robot and centers the head within about a second.

To check the tasks without motors, `python scripts/deploy.py --task booster8_live_follow --mujoco` runs the same policy in booster_deploy's simulation. A fixed camera does not move with the simulated robot, so this tests command delivery and gait response only. Stop any monitor or other policy poller before starting a new one.

The programs can also run on different machines on a trusted network: `--bind` and `--policy-ip` on the brain, `B8_FOLLOW_LAPTOP` (the brain's address, 127.0.0.1 if unset) and `B8_FOLLOW_PORT` for the policy. The two ends must be the same version: the message format changed, and old and new ends ignore each other.

## What happens in the code

**Poll.** The walking policy asks for a new observation up to 10 times per second while running. Each UDP poll carries a random single-use token, a session id that is renewed every time the policy (re)starts, the measured head yaw and pitch and body yaw, and the age of those readings. `measured_*` always means the poll and `target_*` the reply.

**Brain.** It opens the relay's MJPEG endpoint after the poll, skips its cached first JPEG, then processes the next publication with Detector and Tracker. `PersonSearch.step()` runs on every poll. In `TRACK` the search says who (`follower.target_id`) and `Follower.update()` says how to walk. In every other state vx is 0 and yaw is the search's turn rate. The head angles always come from the search. Without a picture it still steps: following stops at once, a search turn goes on until the newest picture is 0.5 s old, and a short outage is over when the next picture arrives. The time of a picture is the time the poll was received, which is never later than the picture.

**Reply.** The policy takes one matching response before its 450 ms deadline and calls `head.set()` and `commands.set(vx, 0, yaw)` or `commands.stop()`. It accepts vx from 0 to 0.20 m/s, yaw up to 0.30 rad/s while walking and 0.60 at vx 0 (search turns), head yaw up to 0.8 rad and pitch within the head input's limits. Anything else stops the body and centers the head. After a missed deadline only the body is stopped, so that one slow picture does not interrupt a look. The head centers by itself after 0.5 s without a new target. UDP reads are nonblocking on the policy tick. A policy reset discards any outstanding request.

**Frozen readings.** If `/low_state` stops, booster_deploy keeps the last values without a timestamp. The age in the poll therefore counts from the last policy tick on which any raw reading (joint positions and velocities, orientation, angular velocity) changed. Until one has changed after a (re)start it is infinite. The search treats readings older than 0.5 s as stale: zero velocity, head held (centered if none have been fresh since the (re)start), all timers paused. **This does not protect the walking policy**, which keeps balancing on the same frozen readings. It only keeps the robot from being told to walk or turn on them.

The age excludes the time a poll waits in the brain's socket, which is at most the 450 ms deadline for a reply that is still accepted. Because the age, not a time, is sent, the two ends need no common clock. The relay's next publication is newer than its cached frame. There is no sensor capture timestamp in the team's MJPEG format, so an upstream camera driver that repeats an old image is still a limitation.

Main files: live_follow.py (brain), booster8_live_follow/protocol.py for transport, and booster8_live_follow/\_\_init\_\_.py for the registered policy. monitor_live.py exercises the same receiver outside of booster_deploy.

## Not verified on hardware

None of this has run on the robot.

* **Body turns.** The default policy (`hw3_ckpt2_tall.onnx`) does not complete one in booster_deploy's MuJoCo, and turning toward a found person uses the same rate. It keeps turning in the training simulator, so how the robot behaves has to be seen on the gantry and then on the floor. All measured turning in place at a commanded yaw of 0.6 rad/s and vx 0 (booster_deploy `7bb1462`, `K1_22dof.xml`):

  | Simulator and code | Checkpoint | Left | Right |
  |---|---|---|---|
  | booster_deploy MuJoCo, plain `booster8_dynamic_velocity` task without this code, command held 20 s | `hw3_ckpt2_tall` | stops after 21 degrees | stops after 12 degrees |
  | | `hw3_ckpt1` | keeps turning, about 32 degrees/s | stops after 19 degrees |
  | booster_deploy MuJoCo, everything here (`booster8_live_follow`, `PersonSearch`, scripted person), one search turn | `hw3_ckpt2_tall` | stalls after 16 degrees | stalls after 13 to 16 degrees (runs with fx 432 and 320) |
  | | `hw3_ckpt1` | three turns of 92 to 97 degrees, full search 44.8 s | stalls after 20 degrees |
  | Training simulator (`./b8 sim`), command held 20 s | `hw3_ckpt2_tall` | keeps turning, mean 0.27 rad/s | keeps turning, mean 0.24 rad/s |

  With everything here, `hw3_ckpt2_tall` gives up in the first turn when the 90 s are over. The trunk tilted at most 7.2 degrees with it and 11.4 with `hw3_ckpt1` turning left. No run fell.
* **IMU yaw:** drift and noise of the orientation that ends the turns.
* **Camera:** topic, intrinsics, delay, and whether a person's head and feet fit in the picture at the goal distance.
* **Speed on the robot's computer:** each poll must be answered within 450 ms, and within about 0.25 s for a full look around, with the relay and the 50 Hz policy running next to it.
* **The lab's own fork of booster_deploy.** This was written against upstream commit `7bb1462`.
* Head commands and the mapping of head directions (see [deploy/README.md](../deploy/README.md#head-commands)).
