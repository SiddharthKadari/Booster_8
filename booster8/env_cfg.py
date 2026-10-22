"""Booster_8 environment configs, built on the upstream Flat K1 factory.

Edit rewards, commands, events and curricula here. The actor observations and
the joint-position action are the deployment contract (see deploy/README.md):
if you change them, update deploy/booster8_deploy/k1_policy.py to match, and
`./b8 check` will remind you.
"""
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg


def walk_env_cfg(play=False):
    cfg = booster_k1_flat_env_cfg(play=play)
    # Project changes go below. Examples:
    #   cfg.rewards["air_time"].weight = 0.2
    #   cfg.commands["twist"].ranges.lin_vel_x = (-0.5, 1.0)
    return cfg
