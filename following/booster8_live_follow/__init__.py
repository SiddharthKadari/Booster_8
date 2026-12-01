"""Register the team's ONNX dynamic velocity task with live follower input."""
import os

from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task
from tasks.booster8_deploy import DynamicVelocityPolicy, DynamicVelocityPolicyCfg, DynamicVelocityTaskCfg
from .protocol import PORT, PolicyLink


class LivePolicy(DynamicVelocityPolicy):
    def __init__(self, cfg, controller):
        laptop = os.environ.get("B8_FOLLOW_LAPTOP")
        if not laptop:
            raise ValueError("Set B8_FOLLOW_LAPTOP to the laptop's LAN address (127.0.0.1 for local use).")
        super().__init__(cfg, controller)
        self.link = PolicyLink(laptop, int(os.environ.get("B8_FOLLOW_PORT", PORT)))
        print(f"Live following: polling {self.link.peer} when the policy runs.", flush=True)

    def reset(self):
        super().reset()
        if hasattr(self, "link"):
            self.link.reset()

    def command(self, t):
        self.link.update(self.commands)
        return super().command(t)


@configclass
class LivePolicyCfg(DynamicVelocityPolicyCfg):
    constructor = LivePolicy
    script: str = ""


@configclass
class LiveTaskCfg(DynamicVelocityTaskCfg):
    policy: LivePolicyCfg = LivePolicyCfg()


register_task("booster8_live_follow", LiveTaskCfg())
