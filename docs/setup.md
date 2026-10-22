# Setup

You need the environment in two places: **the cluster** (training) and **your
laptop** (sim checks, exporting, playback without a tunnel). Both use the same
pinned environment, `vendor/booster_mjlab/.venv`, built by uv from
`vendor/booster_mjlab/uv.lock`. That lock was verified on DeltaAI by course
staff. Never edit it or `pip install` into it.

## 1. Cluster access (once)

Use the course guide for NCSA accounts, Duo and the first SSH login:
[cs498-booster-track `course/docs/00_deltaai_setup.md`, Part A](https://github.com/parasollab/cs498-booster-track/blob/main/course/docs/00_deltaai_setup.md)
(Delta: `03_delta_setup.md`). Then add this to `~/.ssh/config` **on your laptop**
so `ssh deltaai` / `ssh delta` also forwards the viewer port:

```
Host deltaai
    HostName dtai-login.delta.ncsa.illinois.edu
    User <ncsa_username>
    LocalForward 8080 localhost:8080

Host delta
    HostName login.delta.ncsa.illinois.edu
    User <ncsa_username>
    LocalForward 8080 localhost:8080
```

`$HOME` is **not** shared between Delta and DeltaAI (the `/work/...` folders are).
Clone and sync once on each cluster you use.

## 2. Clone and install (cluster login node, and your laptop)

Booster_8 is private, so the clone needs GitHub credentials. On the cluster,
either add an SSH key to your GitHub account (`ssh-keygen -t ed25519`, then
paste `~/.ssh/id_ed25519.pub` into GitHub → Settings → SSH keys) and clone via
SSH, or clone via HTTPS with a personal access token as the password.

```bash
git clone git@github.com:SiddharthKadari/Booster_8.git ~/Booster_8
cd ~/Booster_8
curl -LsSf https://astral.sh/uv/install.sh | sh     # then restart your shell; check `uv --version`
uv sync --project vendor/booster_mjlab --locked --no-dev
```

The first sync downloads PyTorch and MuJoCo (a few GB on the cluster, less on a
Mac) and takes several minutes. On the cluster, sync on the **login node**,
never on a GPU node: the `.venv` lives in the repo on `$HOME`, so login and compute
nodes share it.

## 3. Verify

```bash
./b8 check        # tasks register, deployment contract intact, K1 model loads (CPU, seconds)
./b8 list         # Mjlab-Velocity-Flat-Booster-K1, Booster8-K1-Walk
./b8 sim checkpoints/hw3_ckpt2_tall.onnx      # laptop: plain-MuJoCo walk at 0.3 m/s, should print PASS
```

On the cluster, check the GPU stack once inside an interactive allocation:

```bash
./scripts/gpu_interactive.sh                  # 1 GPU, 1 h; prints the tunnel command
./b8 python scripts/check_gpu_env.py          # inside that session
```

## The `./b8` wrapper

Every command runs from the repo root through `./b8`, which is
`uv run --project vendor/booster_mjlab --locked --no-dev` plus a dispatch:

| Command | Runs |
|---|---|
| `./b8 list`, `check`, `train <Task> ...`, `play <Task> ...` | `run.py` |
| `./b8 export <model.pt> <out.onnx>` | `scripts/export_onnx.py` |
| `./b8 sim <policy.onnx> ...` | `deploy/sim_walk_forward.py` |
| `./b8 python <script> ...`, `./b8 wandb login`, ... | anything else, inside the env |

The sim, export and generic commands add `onnxruntime` as a temporary uv
overlay (`--with onnxruntime`), so the verified lock stays untouched. Training
does not need it, and `sbatch` calls `uv` directly.

## Troubleshooting

- **`Permission denied` running `./b8` or `scripts/*.sh`**: `chmod +x b8 scripts/*.sh scripts/*.sbatch`.
- **`uv: command not found`**: restart your shell after installing uv, or add `~/.local/bin` to `PATH`.
- **`uv sync` wants to change `uv.lock`**: something edited `vendor/booster_mjlab/pyproject.toml`. Revert it.
- **macOS live viewer fails** (`launch_passive requires mjpython`): use
  `./b8 mjpython deploy/sim_walk_forward.py <policy.onnx> --viewer`, or use `--video`.
- **First run of anything is slow**: Warp compiles kernels on first use (a minute or two). Later runs are fast.
