#!/usr/bin/env bash
# Training job template for Delta (A100, x86_64). DeltaAI: train_deltaai.sbatch.
#
#   sbatch scripts/train_delta.sbatch <Task-Id> [extra args passed to `run.py train`]
#   e.g. sbatch scripts/train_delta.sbatch Booster8-K1-Walk --env.scene.num-envs 4096 --agent.run-name baseline
#
# Submit from the REPO ROOT. Everything this job produces stays inside the
# repo, under logs/:
#   logs/slurm-<jobid>.out                          this job's stdout/stderr
#   logs/rsl_rl/<experiment>/<run>/model_<n>.pt     checkpoints, every 50 iterations
#   logs/rsl_rl/<experiment>/<run>/<run>.onnx       deployable export, rewritten at every save
#   logs/rsl_rl/<experiment>/<run>/params/          resolved env + agent cfg
# <experiment> comes from the task's runner cfg ("booster8_k1_walk" for Booster8-K1-Walk).
#
# The --output path below is relative to the directory you submit from and
# Slurm will NOT create it, which is why logs/ is committed to the repo.
#
# Resource limits match the course allocation rules. Do not add #SBATCH lines.
#
#SBATCH --job-name=booster8-train
#SBATCH --nodes=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --account=bign-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --output=logs/slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

TASK_ID="${1:?Usage: sbatch scripts/train_delta.sbatch <Task-Id> [train args...]}"
shift

if [[ ! -f run.py || ! -d booster8 || ! -f vendor/booster_mjlab/uv.lock ]]; then
  echo "ERROR: submit from the repo root (expected run.py, booster8/, vendor/booster_mjlab/ in ${SLURM_SUBMIT_DIR})" >&2
  exit 1
fi

LOG_DIR="${SLURM_SUBMIT_DIR}/logs"
LOG_ROOT="${LOG_DIR}/rsl_rl"
mkdir -p "${LOG_ROOT}"

# Keep W&B's scratch files next to the run instead of in $HOME.
export WANDB_DIR="${LOG_DIR}"

# Inject the log root unless the caller passed their own --log-root
# (tyro errors out on a duplicate flag).
LOG_ROOT_ARGS=(--log-root "${LOG_ROOT}")
for arg in "$@"; do
  if [[ "${arg}" == "--log-root" || "${arg}" == --log-root=* ]]; then
    LOG_ROOT_ARGS=()
    break
  fi
done

echo "== $(date) job ${SLURM_JOB_ID} on $(hostname) =="
echo "== task: ${TASK_ID}  extra args: $*"
echo "== log root: ${LOG_ROOT_ARGS[*]:-(caller-supplied)}"
nvidia-smi || true

# Empty-array expansion below also works with Bash 3.2 and set -u.
uv run --project vendor/booster_mjlab --locked --no-dev \
  python run.py train "${TASK_ID}" ${LOG_ROOT_ARGS[@]+"${LOG_ROOT_ARGS[@]}"} "$@"

echo "== $(date) done =="
