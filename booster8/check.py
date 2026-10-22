"""CPU checks, no simulation: tasks register and the deployment contract still holds."""
from mjlab.entity import Entity
from mjlab.tasks.registry import list_tasks, load_env_cfg
from booster_mjlab.robots.booster_k1.k1_constants import K1_JOINT_ORDER, get_k1_robot_cfg
from . import TASK_IDS

BASELINE = "Mjlab-Velocity-Flat-Booster-K1"
# deploy/booster8_deploy/k1_policy.py builds exactly this observation, in this order.
ACTOR_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command")


def main():
    for name in (BASELINE, *TASK_IDS):
        assert name in list_tasks(), f"{name} is not registered"
    baseline = load_env_cfg(BASELINE)
    for name in TASK_IDS:
        for play in (False, True):
            cfg = load_env_cfg(name, play=play)
            terms = tuple(cfg.observations["actor"].terms)
            assert terms == ACTOR_TERMS, f"{name}: actor terms {terms} != deploy contract {ACTOR_TERMS}"
            assert set(cfg.actions) == {"joint_pos"}, f"{name}: actions changed: {set(cfg.actions)}"
            assert cfg.actions["joint_pos"].scale == baseline.actions["joint_pos"].scale, (
                f"{name}: action scale changed")
            assert cfg.decimation == baseline.decimation and cfg.sim.mujoco.timestep == baseline.sim.mujoco.timestep, (
                f"{name}: policy rate changed (deploy runs at 50 Hz)")
    model = Entity(get_k1_robot_cfg()).spec.compile()
    assert model.nu == 22 and model.nq == 29 and model.nv == 28
    assert tuple(model.joint(i).name for i in range(1, model.njnt)) == K1_JOINT_ORDER
    print("PASS: " + ", ".join((BASELINE, *TASK_IDS)) + " registered; deploy contract intact; K1 assets load")
