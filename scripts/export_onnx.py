"""Export a training checkpoint (model_<n>.pt) to a deployable ONNX with metadata.

Training already writes <run>/<run>.onnx at every save; use this when you only
have a .pt (an older run, a teammate's checkpoint, a W&B download).

  ./b8 export logs/rsl_rl/booster8_k1_walk/<run>/model_<n>.pt checkpoints/<name>.onnx
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for booster8

import booster8  # noqa: E402,F401  Registers project tasks.
from booster_mjlab.rl.exporter_utils import attach_base_metadata, attach_exclusion_metadata  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="model_<n>.pt from a training run")
    parser.add_argument("out", type=Path, help="output .onnx path")
    parser.add_argument("--task", default=booster8.WALK_TASK,
        help="task the checkpoint was trained on (any task with the same observations/actions works)")
    args = parser.parse_args()

    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.scene.num_envs = 1
    agent_cfg = load_rl_cfg(args.task)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"), clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(args.task)(env, asdict(agent_cfg), device="cpu")
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cpu")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    runner.export_policy_to_onnx(str(args.out.parent), args.out.name)
    attach_base_metadata(env.unwrapped, str(args.out))
    attach_exclusion_metadata(env.unwrapped, args.out)
    env.close()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
