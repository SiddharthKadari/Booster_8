"""Run a Booster_8 K1 velocity policy (mjlab ONNX export) outside mjlab.

numpy + onnxruntime only, so the exact same code runs in the MuJoCo sim check
(deploy/sim_walk_forward.py) and on the robot (the booster_deploy task in this
folder).

Observation, 75 values, in this order (= the actor group in booster8/env_cfg.py,
enforced by `./b8 check`):
    IMU angular velocity, body frame       3
    projected gravity, body frame          3
    joint position - default position     22
    joint velocity                        22
    previous raw action                   22
    command (vx, vy, yaw rate)             3
Action: joint target = default position + action_scale * action, sent to a PD
controller with the training gains. All per-joint arrays use the ONNX
metadata's joint order (mjlab names, e.g. "Left_Hip_Pitch").
"""
import numpy as np
import onnxruntime as ort

OBSERVATION_NAMES = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command"]


def _floats(csv):
    return np.array([float(v) for v in csv.split(",")], dtype=np.float32)


def mjlab_to_booster_joint_name(name):
    """mjlab "Left_Hip_Pitch" -> booster SDK "left_hip_pitch_joint" (head and shoulder pitch get "aa")."""
    name = name.lower()
    if name.startswith("head_") or name.endswith("_shoulder_pitch"):
        name = "aa" + name
    return name + "_joint"


def projected_gravity(quat_wxyz):
    """World gravity direction (0, 0, -1) expressed in the body frame."""
    w, x, y, z = quat_wxyz
    # Third row of the body-to-world rotation matrix, negated.
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dtype=np.float32)


def walk_forward_command(t, speed=0.3, settle_s=1.0, ramp_s=1.0, walk_s=None):
    """Stand for settle_s, ramp linearly to speed over ramp_s, walk for walk_s, then stand."""
    t = t - settle_s
    if t < 0 or (walk_s is not None and t > ramp_s + walk_s):
        return np.zeros(3, dtype=np.float32)
    return np.array([speed * min(t / ramp_s, 1.0), 0.0, 0.0], dtype=np.float32)


class K1Policy:
    def __init__(self, onnx_path):
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        observation_names = meta["observation_names"].split(",")
        if observation_names != OBSERVATION_NAMES:
            raise ValueError(f"{onnx_path}: observations {observation_names} != {OBSERVATION_NAMES}")
        self.joint_names = meta["joint_names"].split(",")
        self.default_joint_pos = _floats(meta["default_joint_pos"])
        self.action_scale = _floats(meta["action_scale"])
        self.stiffness = _floats(meta["joint_stiffness"])
        self.damping = _floats(meta["joint_damping"])
        self.input_name = self.session.get_inputs()[0].name
        n = len(self.joint_names)
        if self.session.get_inputs()[0].shape[-1] != 9 + 3 * n:
            raise ValueError(f"{onnx_path}: expected {9 + 3 * n} observations")
        self.last_action = np.zeros(n, dtype=np.float32)

    def reset(self):
        self.last_action[:] = 0.0

    def step(self, ang_vel_b, quat_wxyz, joint_pos, joint_vel, command):
        """One 50 Hz policy step. Returns joint position targets (metadata joint order)."""
        obs = np.concatenate([
            ang_vel_b,
            projected_gravity(quat_wxyz),
            joint_pos - self.default_joint_pos,
            joint_vel,
            self.last_action,
            command,
        ]).astype(np.float32)[None]
        action = self.session.run(None, {self.input_name: obs})[0].reshape(-1)
        self.last_action = action
        return self.default_joint_pos + self.action_scale * action
