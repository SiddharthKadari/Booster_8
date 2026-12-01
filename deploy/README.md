# Deploying on the K1: walk-forward example

The lab's robot setup runs [booster_deploy](https://github.com/BoosterRobotics/booster_deploy):
`python scripts/deploy.py --task <task>` loads a registered task and runs it on the
robot (or, with `--mujoco`, in booster_deploy's own MuJoCo sim). This folder
adds two tasks:

- **`booster8_walk_forward`**: run a Booster_8 ONNX policy and walk straight
  forward at **0.3 m/s** for 5 s, with no joystick input (the baseline).
- **`booster8_dynamic_velocity`**: the same policy, but its velocity command
  changes at run time from Python (the follow controller's input). See
  [Dynamic velocity commands](#dynamic-velocity-commands-booster8_dynamic_velocity).

| File | What it is |
|---|---|
| `booster8_deploy/k1_policy.py` | Policy core: builds the 75-dim mjlab observation, runs the ONNX, returns joint targets. numpy + onnxruntime only. |
| `booster8_deploy/__init__.py` | The booster_deploy tasks: training PD gains, default pose, command source (fixed profile or dynamic), fall stop. |
| `booster8_deploy/velocity_command.py` | `VelocityCommandInput`: limits, timeout, stop and smoothing for dynamic commands; scripted test provider. numpy only. |
| `booster8_deploy/head_command.py` | `HeadCommandInput` (limits, rate, timeout, stop for head angles) and `HeadControl`, which applies them around `K1Policy.step()`. numpy only. |
| `sim_walk_forward.py` | Plain-MuJoCo check that runs `k1_policy.py` exactly as the robot does (`./b8 sim`, `--script` for dynamic commands, `--head-script` for head commands). |
| `tests/test_velocity_command.py` | Unit tests for the command input and its path into `K1Policy.step()`. |
| `tests/test_head_command.py` | Unit tests for the head command input, `HeadControl` and their path through the task. |

The robot-side code reads joint names, default pose, action scale and PD gains
from the ONNX metadata, so any policy exported by this repo works without code
changes, as long as `./b8 check` passes (see "Deployment contract" in
[docs/training.md](../docs/training.md)).

## Before the lab: sim check (laptop)

```bash
./b8 sim checkpoints/hw3_ckpt2_tall.onnx --walk-s 5 --seconds 10 --video videos/walk.mp4
```

It must print `PASS` (no fall, mean forward speed within 0.1 m/s of 0.3). Watch
the video. If it falls or walks badly in sim, it doesn't go on the robot.
Results for the policies in `checkpoints/` are in
[checkpoints/README.md](../checkpoints/README.md).

## Install the task on the lab machine (once per machine)

On whichever machine runs the lab's `scripts/deploy.py` (the robot or the lab
PC; the course deployment guide says booster_deploy is already set up there):

```bash
git clone git@github.com:SiddharthKadari/Booster_8.git ~/Booster_8   # or https + token; or scp the repo
cd <path/to/booster_deploy>                                          # the folder with scripts/deploy.py
ln -s ~/Booster_8/deploy/booster8_deploy tasks/booster8_deploy
source .venv/bin/activate
python scripts/deploy.py --list | grep booster8                      # -> booster8_walk_forward
```

With the symlink, a `git pull` in `~/Booster_8` updates the task and checkpoints.
If you can't clone there, copy the `booster8_deploy/` folder into `tasks/`
and the `.onnx` next to it, then pass `B8_CHECKPOINT=<path>` (below). The task
needs only what booster_deploy already requires (torch, numpy, onnxruntime).

Optional sim2sim inside booster_deploy (needs [booster_assets](https://github.com/BoosterRobotics/booster_assets)
installed there): `python scripts/deploy.py --task booster8_walk_forward --mujoco`.

## Run on the robot

Start on the **gantry**. Clear at least 2.5 m in front of the robot: it walks
about 1.5 m, and expect some heading drift.

1. Turn the robot on. Connect the controller: hold the home button 1–2 s until
   the three white bars (between right stick and D-pad) are filled.
   Robot modes from the controller: **LT + minus** = damp, **LT + plus** = stand.
2. In booster_deploy, with its environment active (on the robot, also
   `source /opt/booster/BoosterRos2Interface/install/setup.bash` if the lab setup requires it):
   ```bash
   python scripts/deploy.py --task booster8_walk_forward
   ```
   Check it prints `Using checkpoint .../hw3_ckpt2_tall.onnx`.
3. **X**: the robot moves to the policy's default pose (knees bent, arms down) and holds it stiffly.
4. **A**: the policy starts. Timeline: stand 1 s → ramp to 0.3 m/s over 1 s →
   walk 5 s → balance at zero command. The terminal prints each change.
   Sticks do nothing in this task.
5. **Ctrl-C** ends the run. The robot switches back to Booster's walking mode
   (add `--exit-mode damping` to go limp instead). If the trunk tilts past ~60°,
   the task stops by itself.

Without a controller, the keyboard in the same terminal does the same: `x`, then `r` to start.

Overrides (no code edits):

```bash
B8_CHECKPOINT=checkpoints/<name>.onnx B8_SPEED=0.2 B8_WALK_S=3 \
  python scripts/deploy.py --task booster8_walk_forward
```

A relative `B8_CHECKPOINT` is looked up from the current folder first, then from
the Booster_8 repo root.

**Fallback.** The course's own task also runs our ONNX files, steered with the
sticks: `python scripts/deploy.py --task k1_mjlab_velocity_flat --checkpoint <file.onnx>`
(course [deployment guide](https://github.com/parasollab/cs498-booster-track/blob/main/course/docs/05_deployment.md)).

## What was verified, and what wasn't

- `k1_policy.py`'s observation matches mjlab's actor observation term by term
  (max difference 6e-8 over 100 steps), so the policy sees on the robot what it saw in training.
- `./b8 sim` (training robot model) and booster_deploy's own MuJoCo controller
  (Booster's `K1_22dof.xml`, its Python PD loop at 500 Hz with booster_deploy's effort limits)
  both walk the included policies at about 0.3 m/s without falling.
- The task was written against upstream booster_deploy (commit `7bb1462`). The
  lab's copy is a course fork we haven't seen. The task uses only `Policy`,
  `PolicyCfg`, `ControllerCfg`, `PrepareStateCfg`, `K1_CFG`, `configclass` and
  `register_task`. If `--list` fails to import it, compare those against the fork.
- **Not yet run on hardware.** The mjlab joint order and signs are assumed to
  match the robot SDK's (`K1_CFG.joint_names`): the names map one-to-one, and the
  arm/leg signs of booster's own K1 poses agree. First run: gantry, hand on Ctrl-C.

## Dynamic velocity commands (`booster8_dynamic_velocity`)

This task allows the existing K1 ONNX walking policy to receive velocity commands at runtime instead of following a fixed walking sequence. It uses the same robot configuration, observation structure, and PD gains as `booster8_walk_forward`.

### How it works

```text
Follow Controller
    ↓ set(vx, vy, yaw_rate)
VelocityCommandInput
    ↓ limits, smoothing, timeout
DynamicVelocityPolicy
    ↓ command
K1Policy.step()
    ↓
Joint targets
```

`VelocityCommandInput` manages velocity commands, while `DynamicVelocityPolicy` connects them to the existing ONNX policy.

- `set(vx, vy, yaw_rate)`: Updates the target velocity.
- `step(dt)`: Returns the processed command for the policy.
- `stop()`: Gradually reduces the command to zero.
- `reset()`: Clears previous commands and state.

Default limits are `vx ∈ [-0.2, 0.5] m/s`, `vy ∈ [-0.2, 0.2] m/s`, and `yaw_rate ∈ [-0.6, 0.6] rad/s`. Commands are smoothed using acceleration limits. If no new command arrives within 0.5 seconds, the velocity command ramps toward zero. This is not a hardware emergency stop.

### Connecting the follow controller

A follow controller running in the policy process can update the velocity through:

```python
commands.set(vx, vy, yaw_rate)
```

`DynamicVelocityPolicyCfg.command_provider` can attach a controller when the policy starts. For controllers running in another process or machine, an additional communication layer (such as ROS 2 or UDP) is required. The `booster8_live_follow` task ([following/LIVE.md](../following/LIVE.md)) is one: it feeds both the velocity and the head input from the person follower over UDP.

### Head commands

The same task can turn the head (to look around) while the policy stands or walks. A
controller in the policy process sends angles in rad relative to the default pose, yaw
positive to the left and pitch positive down, through `policy.head`, or attaches once with
`DynamicVelocityPolicyCfg.head_provider` (called with the `HeadCommandInput`):

```python
head.set(head_yaw, head_pitch)   # repeat faster than every 0.5 s, e.g. at 10 Hz
head.stop()                      # center the head
```

- Limits: yaw ±0.8 rad, pitch [-0.2, 0.5] rad, 1.0 rad/s (fixed in `head_command.py`). Non-finite
  input is rejected and centers the head.
- After 0.5 s without a command, or after `stop()`, the head ramps back to the default pose.
- The two head joint targets replace the policy's. Meanwhile, and until the measured head is
  back at center, the policy is fed the default head position and zero head velocity.
- Take-over starts from the policy's last head target and hand-back fades to it, so the
  target never jumps. Without any head command, nothing changes.
- Head control does not check whether the robot is moving. Turning the head only while standing
  is up to the controller that sends the commands.

```bash
./b8 sim checkpoints/hw3_ckpt2_tall.onnx --head-script "3:0,0; 4:0.8,0; 4:-0.8,0; 3:-"   # standing
./b8 sim checkpoints/hw3_ckpt2_tall.onnx --script "2:0,0,0; 4:0.3,0,0; 19:0,0,0" \
  --head-script "7.5:0,0; 4:0.8,0; 4:-0.8,0; 4:0.8,0; 4:-"                                # walk, stop, sweep
```

Each commanded segment must be longer than its ramp at 1.0 rad/s plus 1 s, or the script is
rejected. A commanded segment fails unless the command is held throughout and the head reaches it.

In simulation neither falls: maximum trunk tilt is 1.8° standing (1.9° without head motion)
and 6.9° for walk-stop-sweep (6.7° without head motion; the maximum is during the walk).

**Head commands have not been run on hardware.** First try them alone on the gantry: zero
velocity command, small angles, hand on Ctrl-C. Check that the directions and limits match.

### Testing

```bash
# Original walking baseline
./b8 sim checkpoints/hw3_ckpt2_tall.onnx --walk-s 5 --seconds 10

# Dynamic velocity commands
./b8 sim checkpoints/hw3_ckpt2_tall.onnx --script "2:0,0,0; 5:0.3,0,0; 5:0.3,0,0.3; 3:-"

# Unit tests (with booster_deploy available on PYTHONPATH)
B8_REQUIRE_ALL_TESTS=1 PYTHONPATH=<path/to/booster_deploy> ./b8 python -m unittest discover -s deploy/tests -v
```

`B8_SCRIPT` is supported in the official `booster_deploy` MuJoCo simulation, but is ignored on real hardware by default.

### Results and limitations

Simulation tests passed for forward walking, forward turning, velocity limits, and command timeout. The velocity command tests passed **25/25** against `booster_deploy` commit `7bb1462`.

The current default checkpoint performs poorly on in-place turning and small sideways or backward commands. Forward walking combined with turning works better.

The follower's search for a lost person relies on turning in place at 0.6 rad/s. In booster_deploy's MuJoCo, with the plain `booster8_dynamic_velocity` task and that command held for 20 s (vx 0), the default checkpoint `hw3_ckpt2_tall` turns 21 degrees left or 12 right and then stops turning. `hw3_ckpt1` keeps turning left (about 32 degrees/s) and stops after 19 degrees right. The figures with the whole follower and in the training simulator are in [following/LIVE.md](../following/LIVE.md#not-verified-on-hardware).

**Not yet completed:** real K1 hardware testing. The lab's `booster_deploy` version must also be confirmed before deployment.
