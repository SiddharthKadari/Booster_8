"""Optional booster_deploy task to replay follower CSV in its MuJoCo controller."""
import os

from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task
from tasks.booster8_deploy import (
    DynamicVelocityPolicy, DynamicVelocityPolicyCfg, DynamicVelocityTaskCfg, in_simulation,
)

from .recording import Recording


class FollowReplayPolicy(DynamicVelocityPolicy):
    def __init__(self, cfg, controller):
        if not in_simulation(controller):
            raise ValueError("booster8_follow_replay requires --mujoco")
        self.recording = Recording(os.environ["B8_FOLLOW_CSV"], float(os.environ["B8_FOLLOW_FPS"]))
        super().__init__(cfg, controller)

    def reset(self):
        super().reset()
        self.recording.reset()

    def command(self, t):
        self.recording.update(t, self.commands)
        return super().command(t)


@configclass
class FollowReplayPolicyCfg(DynamicVelocityPolicyCfg):
    constructor = FollowReplayPolicy
    script: str = ""


@configclass
class FollowReplayTaskCfg(DynamicVelocityTaskCfg):
    policy: FollowReplayPolicyCfg = FollowReplayPolicyCfg()


register_task("booster8_follow_replay", FollowReplayTaskCfg())
