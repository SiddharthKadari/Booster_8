"""Booster_8 project tasks. Imported by run.py inside the pinned booster_mjlab env."""
import mjlab.tasks  # noqa: F401  Populate upstream task registrations first.
from mjlab.tasks.registry import register_mjlab_task
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import booster_k1_ppo_runner_cfg
from booster_mjlab.rl.runner import BoosterOnPolicyRunner
from .env_cfg import walk_env_cfg

WALK_TASK = "Booster8-K1-Walk"
TASK_IDS = (WALK_TASK,)

agent = booster_k1_ppo_runner_cfg()
agent.experiment_name = "booster8_k1_walk"
register_mjlab_task(
    task_id=WALK_TASK,
    env_cfg=walk_env_cfg(),
    play_env_cfg=walk_env_cfg(play=True),
    rl_cfg=agent,
    runner_cls=BoosterOnPolicyRunner,
)
