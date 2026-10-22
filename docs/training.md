# Training, playback and promoting a policy

Loop: **edit config → CPU smoke test → sanity job → real job → play back →
export/promote → sim check → lab** ([deploy/README.md](../deploy/README.md)).

## Tasks

| Task | What it is | Experiment folder |
|---|---|---|
| `Booster8-K1-Walk` | **Ours.** Starts identical to the baseline; edit `booster8/env_cfg.py` | `booster8_k1_walk` |
| `Mjlab-Velocity-Flat-Booster-K1` | Upstream 15-reward baseline, for comparison | `k1_velocity` |

To add a task (a new skill, a variant), add an env-config function to
`booster8/env_cfg.py`, register it in `booster8/__init__.py` with its own
`experiment_name`, and add its ID to `TASK_IDS`. [MDP.md](MDP.md) documents every
observation, reward, event, termination and curriculum of the baseline.

**Deployment contract.** The robot-side code builds the 75-dim actor observation
and applies the 22 joint-position actions by hand. Changing actor observation terms,
the action term, its scale, or the 50 Hz policy rate breaks deployment until
`deploy/booster8_deploy/k1_policy.py` is updated to match. `./b8 check` fails if
they drift. Rewards, commands, events, terminations and curricula are free to change.

## 1. CPU smoke test (laptop or login node, ~2 min)

```bash
./b8 check
WANDB_MODE=offline OMP_NUM_THREADS=1 ./b8 train Booster8-K1-Walk \
  --gpu-ids None --env.scene.num-envs 2 --agent.max-iterations 1 \
  --agent.save-interval 1 --agent.logger tensorboard --agent.run-name cpu_smoke
```

One PPO iteration on two envs, then a checkpoint and an ONNX export. It catches
config errors before you wait in the GPU queue. It says nothing about policy
quality. Delete `logs/rsl_rl/booster8_k1_walk/*cpu_smoke` afterwards.

## 2. Train on the cluster

Queue times on Delta/DeltaAI can be a day or more. Submit early. Log in to W&B
on the login node first, and **do not** carry `WANDB_MODE=offline` into sbatch:

```bash
./b8 wandb login                  # once per login session; key from https://wandb.ai/authorize
unset WANDB_MODE

# Sanity job: catches path/login problems. Its log prints "Iteration time:".
sbatch scripts/train_deltaai.sbatch Booster8-K1-Walk \
  --env.scene.num-envs 4096 --agent.max-iterations 3 --agent.run-name sanity

# Real job (4 h wall time). max-iterations ≈ 3.5 h / iteration time.
sbatch scripts/train_deltaai.sbatch Booster8-K1-Walk \
  --env.scene.num-envs 4096 --agent.max-iterations <N> --agent.run-name <you>_<what>
```

On Delta use `scripts/train_delta.sbatch` (same arguments). Arguments after the
task ID go straight to the trainer; see all of them with
`./b8 train Booster8-K1-Walk --help`. Default PPO runs 30,000 iterations and will
not finish in 4 h. Checkpoints and ONNX are saved every 50 iterations, so a
time-limited job keeps its last save. Budget at least two 4-hour jobs for a
walking policy.

Monitoring (the allocation is shared with the whole class):

```bash
./scripts/my_jobs.sh          # queued / running / failed (with log paths)
./scripts/my_usage.sh         # your and the class's GPU-hours
./scripts/kill_my_jobs.sh     # cancel your jobs (asks first; checkpoints are kept)
tail -f logs/slurm-<jobid>.out
```

## 3. Outputs

```text
logs/slurm-<jobid>.out
logs/rsl_rl/booster8_k1_walk/<timestamp>_<run-name>/
  model_<iteration>.pt          checkpoints, every 50 iterations
  <timestamp>_<run-name>.onnx   deployable policy (+ metadata), rewritten at every save
  params/env.yaml, agent.yaml   the exact config that ran
  events.out.tfevents.*         every logged scalar
```

`logs/` is git-ignored. Watch `Train/mean_reward`, the per-term episode
rewards and `Policy/mean_std` in W&B.

## 4. Resume

```bash
sbatch scripts/train_deltaai.sbatch Booster8-K1-Walk \
  --env.scene.num-envs 4096 --agent.resume True \
  --agent.load-run '<timestamp>_<run-name>' --agent.load-checkpoint 'model_<iteration>.pt' \
  --agent.max-iterations <N> --agent.run-name <run-name>_r2
```

Resuming creates a new run folder, restores policy, optimizer and curriculum
stage, and trains for N **additional** iterations (numbering restarts at 0).

## 5. Play back (viser in your browser)

On the login node (connected with `ssh deltaai`, which forwards 8080), or on your laptop:

```bash
./b8 play Booster8-K1-Walk \
  --checkpoint-file 'logs/rsl_rl/booster8_k1_walk/<run>/model_<iteration>.pt' \
  --num-envs 4 --device cpu --viewer viser
```

Open http://localhost:8080. The viewer has a record button (mp4s go to
`logs/videos/viser`, or `--record-dir`). Playback disables observation noise and
the illegal-contact termination and widens command ranges, so it looks more
forgiving than training.

## 6. Promote a policy for deployment

Copy the run's ONNX into `checkpoints/` under a descriptive name, sim-check it,
and commit it on your branch:

```bash
cp logs/rsl_rl/booster8_k1_walk/<run>/<run>.onnx checkpoints/<you>_<what>.onnx
./b8 sim checkpoints/<you>_<what>.onnx --video videos/<you>_<what>.mp4    # must print PASS
```

If you only have a `.pt` (an older run, a W&B download), export it:
`./b8 export <model.pt> checkpoints/<name>.onnx`. Add a line to
[checkpoints/README.md](../checkpoints/README.md) saying what it is.
