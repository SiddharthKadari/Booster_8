# Deploying on the K1: walk-forward example

The lab's robot setup runs [booster_deploy](https://github.com/BoosterRobotics/booster_deploy):
`python scripts/deploy.py --task <task>` loads a registered task and runs it on the
robot (or, with `--mujoco`, in booster_deploy's own MuJoCo sim). This folder
adds one task, **`booster8_walk_forward`**: run a Booster_8 ONNX policy and walk
straight forward at **0.3 m/s** for 5 s, with no joystick input.

| File | What it is |
|---|---|
| `booster8_deploy/k1_policy.py` | Policy core: builds the 75-dim mjlab observation, runs the ONNX, returns joint targets. numpy + onnxruntime only. |
| `booster8_deploy/__init__.py` | The booster_deploy task: training PD gains, default pose, fixed command profile, fall stop. |
| `sim_walk_forward.py` | Plain-MuJoCo check that runs `k1_policy.py` exactly as the robot does (`./b8 sim`). |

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
