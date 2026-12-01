"""Register the team's ONNX dynamic velocity task with live follower and head input."""
import os

from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task
from tasks.booster8_deploy import DynamicVelocityPolicy, DynamicVelocityPolicyCfg, DynamicVelocityTaskCfg
from .protocol import PORT, PolicyLink, ReadingAge, Readings, yaw_from_quat


class LivePolicy(DynamicVelocityPolicy):
    def __init__(self, cfg, controller):
        laptop = os.environ.get("B8_FOLLOW_LAPTOP") or "127.0.0.1"  # the follower runs on the robot too
        super().__init__(cfg, controller)
        self.link = PolicyLink(laptop, int(os.environ.get("B8_FOLLOW_PORT", PORT)))
        self.reading_age = ReadingAge()
        self.head_index = self.index[self.head_control.index]  # the head joints in robot.data order
        print(f"Live following: polling {self.link.peer} when the policy runs.", flush=True)

    def reset(self):
        super().reset()
        if hasattr(self, "link"):
            self.link.reset()
            self.reading_age.reset()

    def readings(self):
        data = self.controller.robot.data
        joint_pos, quat = data.joint_pos.cpu().numpy(), data.root_quat_w.cpu().numpy()
        age = self.reading_age.update(joint_pos, data.joint_vel.cpu().numpy(), quat,
                                      data.root_ang_vel_b.cpu().numpy())
        head_yaw, head_pitch = joint_pos[self.head_index] - self.head_control.default
        return Readings(float(head_yaw), float(head_pitch), yaw_from_quat(quat), age)

    def command(self, t):
        self.link.update(self.commands, self.head, self.readings())
        return super().command(t)


@configclass
class LivePolicyCfg(DynamicVelocityPolicyCfg):
    constructor = LivePolicy
    script: str = ""


@configclass
class LiveTaskCfg(DynamicVelocityTaskCfg):
    policy: LivePolicyCfg = LivePolicyCfg()


register_task("booster8_live_follow", LiveTaskCfg())
