"""booster_deploy task: walk straight forward at a fixed speed with a Booster_8 policy.

Link this folder into booster_deploy's tasks/ (see deploy/README.md), then from
the booster_deploy folder:

    python scripts/deploy.py --task booster8_walk_forward            # real robot
    python scripts/deploy.py --task booster8_walk_forward --mujoco   # booster_deploy sim2sim

X: stiff stand in the policy's default pose. A: the policy starts; it stands for
1 s, ramps to 0.3 m/s over 1 s, walks for 5 s, then balances at zero command
until Ctrl-C. Joystick sticks are ignored. Overrides, no code edits:

    B8_CHECKPOINT=<file.onnx> B8_SPEED=0.2 B8_WALK_S=3 python scripts/deploy.py --task booster8_walk_forward

A relative B8_CHECKPOINT is looked up from the current folder, then from the
Booster_8 repo root (default: checkpoints/hw3_ckpt2_tall.onnx in Booster_8).
"""
import os

import numpy as np
import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import ControllerCfg, PolicyCfg, PrepareStateCfg
from booster_deploy.robots.k1 import K1_CFG
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

from .k1_policy import K1Policy, mjlab_to_booster_joint_name, projected_gravity, walk_forward_command

# realpath: this folder is usually symlinked into booster_deploy/tasks/.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

# mjlab HOME_KEYFRAME (booster_mjlab k1_constants.py) in K1_CFG.joint_names order:
# head, left arm, right arm, left leg, right leg. Every Booster_8 policy uses it.
DEFAULT_POSE = [
    0.0, 0.0,
    0.0, -1.4, 0.0, -0.4,
    0.0, 1.4, 0.0, 0.4,
    -0.4, 0.0, 0.0, 0.8, -0.4, 0.0,
    -0.4, 0.0, 0.0, 0.8, -0.4, 0.0,
]


class WalkForwardPolicy(Policy):
    def __init__(self, cfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        path = self._resolve(cfg.checkpoint_path)
        print(f"Using checkpoint {path}")
        self.policy = K1Policy(path)
        robot = controller.robot
        self.index = torch.tensor([robot.cfg.joint_names.index(mjlab_to_booster_joint_name(name))
                                   for name in self.policy.joint_names])
        if not np.allclose(robot.default_joint_pos[self.index].numpy(), self.policy.default_joint_pos, atol=1e-3):
            raise ValueError(f"{path} was trained with a different default pose; update DEFAULT_POSE")
        # Track with the PD gains the policy was trained with, not booster_deploy's.
        robot.joint_stiffness[self.index] = torch.from_numpy(self.policy.stiffness)
        robot.joint_damping[self.index] = torch.from_numpy(self.policy.damping)
        self.targets = robot.default_joint_pos.clone()
        self.step_count = 0
        self.last_vx = None

    @staticmethod
    def _resolve(path):
        if os.path.isabs(path) or os.path.exists(path):
            return os.path.abspath(path)
        return os.path.join(REPO_ROOT, path)

    def reset(self):
        self.policy.reset()
        self.step_count = 0
        self.last_vx = None

    def inference(self):
        data = self.controller.robot.data
        quat = data.root_quat_w.cpu().numpy()
        if self.cfg.enable_safety_fallback and projected_gravity(quat)[2] > -0.5:
            print("\nFalling detected, stopping policy.")
            self.controller.stop()

        t = self.step_count * self.controller.cfg.policy_dt
        self.step_count += 1
        command = walk_forward_command(t, self.cfg.speed, self.cfg.settle_s, self.cfg.ramp_s, self.cfg.walk_s)
        vx = round(float(command[0]), 2)
        if vx in (0.0, self.cfg.speed) and vx != self.last_vx:
            print(f"\n[{t:5.2f} s] command vx = {vx:.2f} m/s")
        self.last_vx = vx

        targets = self.policy.step(
            data.root_ang_vel_b.cpu().numpy(),
            quat,
            data.joint_pos[self.index].cpu().numpy(),
            data.joint_vel[self.index].cpu().numpy(),
            command,
        )
        self.targets[self.index] = torch.from_numpy(targets)
        return self.targets.clone()


@configclass
class WalkForwardPolicyCfg(PolicyCfg):
    constructor = WalkForwardPolicy
    checkpoint_path: str = os.environ.get("B8_CHECKPOINT", "checkpoints/hw3_ckpt2_tall.onnx")
    speed: float = float(os.environ.get("B8_SPEED", "0.3"))
    settle_s: float = 1.0
    ramp_s: float = 1.0
    walk_s: float = float(os.environ.get("B8_WALK_S", "5.0"))


@configclass
class WalkForwardTaskCfg(ControllerCfg):
    robot = K1_CFG.replace(  # type: ignore
        # X interpolates to prepare_state.joint_pos; make that the policy's default pose
        # so A starts the policy from exactly the pose it expects.
        prepare_mode="standing",
        default_joint_pos=DEFAULT_POSE,
        prepare_state=PrepareStateCfg(
            stiffness=K1_CFG.prepare_state.stiffness,
            damping=K1_CFG.prepare_state.damping,
            joint_pos=DEFAULT_POSE,
        ),
    )
    vel_command = None  # no joystick velocity input
    policy: WalkForwardPolicyCfg = WalkForwardPolicyCfg()


register_task("booster8_walk_forward", WalkForwardTaskCfg())
