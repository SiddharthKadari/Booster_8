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

booster8_dynamic_velocity runs the same policy with a command set at run time
through a VelocityCommandInput (cfg.command_provider, or B8_SCRIPT="2:0,0,0; 5:0.3,0,0.3; 3:-"
for a simulated provider, honored only with --mujoco), and the head can be turned
through a HeadCommandInput (cfg.head_provider); see "Dynamic velocity commands"
in deploy/README.md.
"""
import os
from typing import Callable

import numpy as np
import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import ControllerCfg, PolicyCfg, PrepareStateCfg
from booster_deploy.robots.k1 import K1_CFG
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

from .head_command import DEFAULT_HEAD_LIMITS, DEFAULT_HEAD_RATE, DEFAULT_HEAD_TIMEOUT_S, HeadCommandInput, HeadControl
from .k1_policy import K1Policy, mjlab_to_booster_joint_name, projected_gravity, walk_forward_command
from .velocity_command import (DEFAULT_LIMITS, DEFAULT_MAX_LIN_ACCEL, DEFAULT_MAX_YAW_ACCEL, DEFAULT_TIMEOUT_S,
                               ScriptedProvider, VelocityCommandInput, WAITING, parse_script)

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
        command = self.command(t)

        targets = self.step_policy(
            data.root_ang_vel_b.cpu().numpy(),
            quat,
            data.joint_pos[self.index].cpu().numpy(),
            data.joint_vel[self.index].cpu().numpy(),
            command,
        )
        self.targets[self.index] = torch.from_numpy(targets)
        return self.targets.clone()

    def step_policy(self, *observation):
        return self.policy.step(*observation)

    def command(self, t):
        """(vx, vy, yaw rate) for the policy at t seconds
        after start: the fixed walk-forward timeline."""
        command = walk_forward_command(t, self.cfg.speed, self.cfg.settle_s, self.cfg.ramp_s, self.cfg.walk_s)
        vx = round(float(command[0]), 2)
        if vx in (0.0, self.cfg.speed) and vx != self.last_vx:
            print(f"\n[{t:5.2f} s] command vx = {vx:.2f} m/s")
        self.last_vx = vx
        return command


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


class DynamicVelocityPolicy(WalkForwardPolicy):
    """Same policy plumbing as WalkForwardPolicy; the command comes from a VelocityCommandInput.

    A follow controller in this process writes to `policy.commands.set(vx, vy, yaw_rate)`.
    cfg.command_provider(commands) is called once at construction (inside booster_deploy's
    inference process on the robot) to attach one; cfg.script feeds a simulated provider
    instead, in booster_deploy's MuJoCo only unless cfg.allow_script_on_robot.

    Head commands work the same way: `policy.head.set(head_yaw, head_pitch)`, attached with
    cfg.head_provider(head). Until the first one, the head belongs to the walking policy.
    """

    def __init__(self, cfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.commands = VelocityCommandInput(
            vx_forward_max=cfg.vx_forward_max, vx_backward_max=cfg.vx_backward_max,
            vy_max=cfg.vy_max, yaw_rate_max=cfg.yaw_rate_max, timeout_s=cfg.command_timeout_s,
            max_lin_accel=cfg.max_lin_accel, max_yaw_accel=cfg.max_yaw_accel)
        self.script = None
        if cfg.script and not (in_simulation(controller) or cfg.allow_script_on_robot):
            # Ignore rather than raise: the robot then balances at zero command, and a
            # command_provider still works.
            print(f"\n*** B8_SCRIPT='{cfg.script}' IGNORED: scripted motion runs only in booster_deploy's "
                  f"MuJoCo (--mujoco), not under {type(controller).__name__}. Unset B8_SCRIPT. ***\n")
        elif cfg.script:
            self.script = ScriptedProvider(parse_script(cfg.script), controller.cfg.policy_dt)
        if cfg.command_provider is not None:
            cfg.command_provider(self.commands)
        self.head = HeadCommandInput(yaw_max=cfg.head_yaw_max, pitch_min=cfg.head_pitch_min,
                                     pitch_max=cfg.head_pitch_max, timeout_s=cfg.head_timeout_s,
                                     max_rate=cfg.head_max_rate)
        self.head_control = HeadControl(self.policy, self.head)
        if cfg.head_provider is not None:
            cfg.head_provider(self.head)
        source = f"simulated script '{cfg.script}'" if self.script else (
            "command_provider" if cfg.command_provider is not None else "none (stands still)")
        print(f"Dynamic velocity commands: source {source}, timeout {cfg.command_timeout_s} s, "
              f"limits vx [-{self.commands.vx_backward_max}, {self.commands.vx_forward_max}] m/s, "
              f"vy ±{self.commands.vy_max} m/s, yaw ±{self.commands.yaw_rate_max} rad/s")
        print(f"Head commands: source {'none' if cfg.head_provider is None else 'head_provider'}, timeout "
              f"{self.head.timeout_s} s, limits yaw ±{self.head.yaw_max} rad, "
              f"pitch [{self.head.pitch_min}, {self.head.pitch_max}] rad, {self.head.max_rate} rad/s")
        self.last_report = None
        self.last_head_status = WAITING

    def reset(self):
        super().reset()
        self.commands.reset()
        self.head_control.reset()
        self.last_report = None
        self.last_head_status = WAITING

    def step_policy(self, *observation):
        targets = self.head_control.step(self.controller.cfg.policy_dt, *observation)
        if self.head.status != self.last_head_status:
            print(f"\nhead input {self.head.status}")
            self.last_head_status = self.head.status
        return targets

    def command(self, t):
        if self.script is not None:
            self.script.update(t, self.commands)
        command = self.commands.step(self.controller.cfg.policy_dt)
        status, target = self.commands.status, self.commands.target
        # Print status changes and target changes > 0.05, not every 50 Hz step.
        last = self.last_report
        if last is None or status != last[0] or np.abs(target - last[1]).max() > 0.05:
            print(f"\n[{t:5.2f} s] command input {status}, "
                  f"target (vx, vy, yaw) = ({target[0]:+.2f}, {target[1]:+.2f}, {target[2]:+.2f})")
            self.last_report = (status, target)
        return command


def in_simulation(controller):
    """True under booster_deploy's MuJoCo controller (scripts/deploy.py --mujoco).

    Matched by class name so the robot never has to import mujoco_controller; anything
    unrecognized (the real robot, a future controller) counts as hardware.
    """
    return any(cls.__name__ == "MujocoController" for cls in type(controller).__mro__)


@configclass
class DynamicVelocityPolicyCfg(PolicyCfg):
    constructor = DynamicVelocityPolicy
    checkpoint_path: str = os.environ.get("B8_CHECKPOINT", "checkpoints/hw3_ckpt2_tall.onnx")
    # Command limits (m/s, rad/s), defaults shared with `./b8 sim --script`. Plain floats instead of
    # booster_deploy's VelocityCommandCfg: its vx_forward_max/vx_backward_max only exist in newer releases.
    vx_forward_max: float = DEFAULT_LIMITS["vx_forward_max"]
    vx_backward_max: float = DEFAULT_LIMITS["vx_backward_max"]
    vy_max: float = DEFAULT_LIMITS["vy_max"]
    yaw_rate_max: float = DEFAULT_LIMITS["yaw_rate_max"]
    command_timeout_s: float = DEFAULT_TIMEOUT_S
    max_lin_accel: float = DEFAULT_MAX_LIN_ACCEL
    max_yaw_accel: float = DEFAULT_MAX_YAW_ACCEL
    # Called once as command_provider(VelocityCommandInput) when the policy is built.
    command_provider: Callable | None = None
    # Head command limits (rad from the default pose, rad/s), defaults shared with `./b8 sim --head-script`.
    head_yaw_max: float = DEFAULT_HEAD_LIMITS["yaw_max"]
    head_pitch_min: float = DEFAULT_HEAD_LIMITS["pitch_min"]
    head_pitch_max: float = DEFAULT_HEAD_LIMITS["pitch_max"]
    head_timeout_s: float = DEFAULT_HEAD_TIMEOUT_S
    head_max_rate: float = DEFAULT_HEAD_RATE
    # Called once as head_provider(HeadCommandInput) when the policy is built.
    head_provider: Callable | None = None
    # Simulated provider for testing, e.g. "2:0,0,0; 5:0.3,0,0; 5:0,0,0.5; 3:-" (see velocity_command.parse_script).
    script: str = os.environ.get("B8_SCRIPT", "")
    # The script moves the robot open-loop, so it is ignored outside booster_deploy's MuJoCo. Only a
    # deliberate code change (never an environment variable) can enable it on hardware.
    allow_script_on_robot: bool = False


@configclass
class DynamicVelocityTaskCfg(WalkForwardTaskCfg):
    policy: DynamicVelocityPolicyCfg = DynamicVelocityPolicyCfg()


register_task("booster8_dynamic_velocity", DynamicVelocityTaskCfg())
