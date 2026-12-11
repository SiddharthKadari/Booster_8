# Booster_8

CS 498 RTU final project, team 8: Booster K1 humanoid. This repo holds the
whole pipeline: train in simulation on NCSA Delta/DeltaAI, check in MuJoCo,
and deploy on the real K1 in the lab. It replaces the course repo
(cs498-booster-track) for all remaining work.

## Quickstart

```bash
git clone git@github.com:SiddharthKadari/Booster_8.git && cd Booster_8
curl -LsSf https://astral.sh/uv/install.sh | sh                # once per machine, then restart the shell
uv sync --project vendor/booster_mjlab --locked --no-dev       # once per machine (several minutes)

./b8 check                                                     # tasks register, deploy contract holds
./b8 sim checkpoints/hw3_ckpt2_tall.onnx --video videos/walk.mp4   # walk forward at 0.3 m/s in MuJoCo -> PASS
```

Then, depending on what you're doing:

| Goal | Read |
|---|---|
| Set up the cluster or your laptop | [docs/setup.md](docs/setup.md) |
| Train, resume, play back, promote a policy | [docs/training.md](docs/training.md) |
| Run the walk-forward example on the robot | [deploy/README.md](deploy/README.md) |
| Send velocity commands to the policy at run time (follow controller input) | [deploy/README.md#dynamic-velocity-commands-booster8_dynamic_velocity](deploy/README.md#dynamic-velocity-commands-booster8_dynamic_velocity) |
| What the policy observes, rewards, randomization | [docs/MDP.md](docs/MDP.md) |
| Turn the head while the policy runs (look around) | [deploy/README.md#head-commands](deploy/README.md#head-commands) |
| Detect and track people/objects in camera frames (YOLO + ByteTrack, off-board) | [perception/README.md](perception/README.md) |
| Look around for a lost person (search logic) | [perception/README.md#looking-for-a-lost-person](perception/README.md#looking-for-a-lost-person) |
| Follow a person and look around for a lost one, all on the robot | [following/LIVE.md](following/LIVE.md) |
| Choose whom to follow, pause, stop, drive by hand from a game controller | [following/CONTROLLER.md](following/CONTROLLER.md) |

## The walk-forward example

`booster8_walk_forward` is a [booster_deploy](https://github.com/BoosterRobotics/booster_deploy)
task that runs a trained ONNX policy on the K1 with a fixed command: stand 1 s,
ramp to 0.3 m/s, walk 5 s, stop. It's the smallest end-to-end deployment:
the same policy code (`deploy/booster8_deploy/k1_policy.py`) runs in `./b8 sim`
and on the robot. Lab steps are in [deploy/README.md](deploy/README.md).
`booster8_dynamic_velocity` runs the same policy with a command that a
follow controller sets at run time (limits, timeout, stop); try it with
`./b8 sim <onnx> --script "2:0,0,0; 5:0.3,0,0.3; 3:-"`.

## Controller integration

With `--controller`, the live follower follows only the person the operator picks
on a game controller, and the robot stands until that person is confirmed.
Buttons are bound by position, so the same bindings work on the Booster remote,
Xbox/GameSir and PlayStation pads. Every binding can be changed with `--bindings`.

| Position | Action | Position | Action |
|---|---|---|---|
| FACE_TOP | start tracking (select; rearms after a stop) | LB / RB | previous / next visible person ID |
| FACE_RIGHT | confirm the person and follow | LT / RT | speed limit -/+ 0.02 m/s (LT acts on release) |
| FACE_LEFT | cancel the target | DPAD_UP / DOWN | following distance +/- 0.1 m |
| FACE_BOTTOM | pause / resume | BACK (minus) | **software safety stop** (latched) |
| START (plus) | manual / automatic | left / right stick | manual: walk and turn / head |

What it does:
- Selection cycles through the visible person IDs only.
- It never switches to another person by itself.
- Losing the target, cancel, pause, a disconnected pad and a policy restart all stand the robot still. None of them resumes motion without the operator.
- The speed limit starts at 0.10 m/s. The existing 0.20 m/s cap and every policy-side check are unchanged.
- The robot's LT + minus/plus combinations and booster_deploy's startup buttons go first.
- The UDP protocol is unchanged.

Try it without a robot (keyboard as the pad, made-up people, the real link):

```bash
python3 following/controller_demo.py
```

**Pending:** physical controller integration (no pad is read yet; the keyboard
stands in) and all testing on the real robot. Mapping, conflicts, safety behavior
and the hardware checks still to do: [following/CONTROLLER.md](following/CONTROLLER.md).

## Layout

```
b8                        wrapper: runs everything in the pinned env (./b8 list|check|train|play|export|sim|python ...)
run.py                    train / play / list / check launcher
booster8/                 OUR training tasks; edit env_cfg.py (rewards, commands, ...)
  __init__.py               registers Booster8-K1-Walk
  env_cfg.py                starts from the upstream Flat K1 config
  check.py                  ./b8 check: registry + deployment contract
deploy/
  booster8_deploy/          booster_deploy tasks (symlink into booster_deploy/tasks/ on the lab machine)
    k1_policy.py              ONNX policy core shared by sim and robot (numpy + onnxruntime)
    velocity_command.py       dynamic command input: limits, timeout, stop, smoothing (numpy)
    head_command.py           head command input and its path into the head joint targets (numpy)
  sim_walk_forward.py       ./b8 sim: MuJoCo check of a policy at a fixed forward speed, or --script / --head-script commands
  tests/                    unit tests: ./b8 python -m unittest discover -s deploy/tests
checkpoints/              deployable .onnx policies (+ README with what each one is)
perception/               YOLO detection + ByteTrack + lost-person search, own uv env (not ./b8): Python API + b8-detect CLI
following/                person follower, its live link to the policy (brain + booster8_live_follow task), operator controller, tests
scripts/                  sbatch templates (DeltaAI/Delta), job/usage helpers, export_onnx.py
docs/                     setup, training, MDP reference
vendor/booster_mjlab/     pinned K1 simulator + PPO (from the course repo; do not edit; see PROVENANCE.md)
logs/                     training output (git-ignored)
```

## Team workflow

- `main` holds working, documented code. **Don't commit directly to `main`.**
- Work on your own branch: `git switch -c <name>/<topic>` (e.g. `sid/kick-task`),
  push it, and open a PR into `main`. Pull `main` often.
- Before a PR: `./b8 check` passes; any new policy in `checkpoints/` passes
  `./b8 sim` and has a row in `checkpoints/README.md`.
- Never commit `logs/`, `.pt` files or W&B folders (they're ignored). Promote
  policies as `.onnx` into `checkpoints/`.
- Keep the repo **private**: `vendor/booster_mjlab` has no upstream license (see
  its PROVENANCE.md), and course rules forbid public solutions. The MIT
  `LICENSE` covers the team's own code only.

## Where things came from

From [parasollab/cs498-booster-track](https://github.com/parasollab/cs498-booster-track)
(`course/`): `vendor/booster_mjlab` (unchanged), the cluster scripts, the
launcher (`hw3/run.py`), the MDP inventory (`hw3/MDP.md`) and parts of the docs.
HW0/HW2 cartpole code and the HW3 reward stubs were left behind: the project
trains on the fully implemented upstream baseline instead.
