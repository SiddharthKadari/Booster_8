# Live K1 follower

Unzip this add-on into the root of the Booster_8 checkout **after** installing the earlier follower. Both hosts need the files relevant to their role. The laptop needs the existing perception environment and following/follower.py. The policy host needs the team's existing deploy task, ONNX checkpoint, and following/booster8_live_follow. The monitor uses Python 3.10+ and NumPy.

## 1. Exercise the whole connection on one laptop

Use three PowerShell terminals in the Booster_8 root. Install the team's environment once with `uv sync --project perception`. Each line below is a separate command.

**Terminal A** starts your existing camera relay with webcam 0. For an offline test you can replace 0 with a raw video file, such as walk.mp4. The relay loops video files. Use a properly framed calibration clip or the webcam.

```powershell
uv run --project perception python perception/robot/head_cam_relay.py --source 0 --host 127.0.0.1
```

**Terminal B** starts the laptop follower. Stand fully in view on the mark before the first Enter. Stay on the mark until the target is locked. The second Enter enables replies. Initial model loading may take time.

```powershell
uv run --project perception python following/live_follow.py http://127.0.0.1:8080/stream.mjpg --policy-ip 127.0.0.1 --calibration-m 2 --goal-m 1.5 --device cpu
```

**Terminal C** runs the policy's receiving code and velocity input in a monitor. Observe the requested and smoothed behavior with no actuators attached.

```powershell
uv run --project perception python following/monitor_live.py
```

Move away while centered, then to the camera's right. Expect positive vx for the first case and negative yaw for the second. Walk out of frame, then interrupt Terminal B. Terminal C should reach zero. If B prints decisions but C never shows active, check inference latency. Each poll must finish within 450 ms, including capture and network. Use a CUDA-enabled perception environment and `--device cuda:0` if the CPU misses the deadline. Use `uv run --project perception python -m unittest discover -s following/tests -v` for deterministic checks.

## 2. Run the actual lab layout

* **ROBOT_IP** serves the head camera on TCP 8080.
* **LAPTOP_IP** is the reachable IPv4 address of the machine running YOLO and the follower.
* **POLICY_IP** is the address the machine running booster_deploy uses to reach the laptop. If booster_deploy runs on the robot, POLICY_IP is ROBOT_IP.

On the K1, in the team's checkout, run the existing image relay with the camera backend installed on your robot. The ROS 2 alternative is `--source ros2 --topic YOUR_VERIFIED_RGB_TOPIC`.

```bash
python3 perception/robot/head_cam_relay.py --source boosteros
```

On the laptop, substitute all three addresses in this PowerShell command. The laptop listens on UDP port 8765. On the lab LAN allow inbound UDP 8765 from the policy host if the Windows firewall prompts. These packets use peer filtering and single-use request tokens. Use this on the trusted lab network.

```powershell
uv run --project perception python following/live_follow.py http://ROBOT_IP:8080/stream.mjpg --bind LAPTOP_IP --policy-ip POLICY_IP --calibration-m 2 --goal-m 1.5
```

On the Linux policy host, start in its booster_deploy folder. Set the actual path, then register the tasks once. Skip any symlink already installed. The task folder must be deployed on the machine that actually runs the inference process.

```bash
B8_ROOT=/absolute/path/to/Booster_8
ln -s "$B8_ROOT/deploy/booster8_deploy" tasks/booster8_deploy
ln -s "$B8_ROOT/following/booster8_live_follow" tasks/booster8_live_follow
source .venv/bin/activate
python scripts/deploy.py --list
export B8_FOLLOW_LAPTOP=LAPTOP_IP
python scripts/deploy.py --task booster8_live_follow --mujoco
```

First start the simulated policy with the lab's prepare/start controls. Observe the receiver transition to active, turn direction, target loss and sender interruption. A fixed physical camera does not move with the simulated robot, so this tests live command delivery and gait response. The team's checkpoint has struggled with turns in place. Once the sim and gantry setup are checked, end simulation and start the same task for the physical robot using the same shell. Follow the lab's gantry procedure and operator controls. Stop any monitor or other policy poller before starting a new one.

```bash
python scripts/deploy.py --task booster8_live_follow
```

## What changes in the code

The walking policy asks for a new observation up to 10 times per second while running. Each UDP poll includes a random single-use token. The laptop opens the existing MJPEG endpoint after the poll, skips its cached first JPEG, then processes the next relay publication with the team's Detector, Tracker and Follower. It echoes the token with vx and yaw. The receiver takes one matching response before its 450 ms deadline, validates the follower's speed limits and calls commands.set(vx, 0, yaw) or commands.stop(). UDP reads are nonblocking on the policy tick. Timeouts and zero decisions request a gradual stop. A policy reset discards any outstanding request. The existing 0.5 s velocity watchdog, smoothing and gait policy still apply.

The relay's next publication is newer than its cached frame. There is no sensor capture timestamp in the team's MJPEG format, so an upstream camera driver that repeats an old image is still a limitation. An occluded person or partial body can also invalidate box-height ranging. The policy host uses its own monotonic deadline so the LAN command check doesn't need synchronized clocks.

Main files: live_follow.py on the laptop, booster8_live_follow/protocol.py for transport, and booster8_live_follow/__init__.py for the registered policy. monitor_live.py exercises the same receiver outside of booster_deploy. Stop the laptop sender if recalibration or a new ID is needed, and calibrate again. A gradual stop is not a hardware emergency stop.
