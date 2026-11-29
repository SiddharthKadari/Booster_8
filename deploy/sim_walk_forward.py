"""Sim check for the walk-forward example, using the same policy code as the robot.

Plain MuJoCo (no mjlab env, no noise, no randomization) with the training
robot model, PD gains, timestep and 50 Hz policy rate. The policy is fed by
deploy/booster8_deploy/k1_policy.py exactly as on the K1, so if this walks,
the observation/action plumbing is right.

  ./b8 sim checkpoints/<name>.onnx                      # headless; prints tracking, exits 1 on failure
  ./b8 sim checkpoints/<name>.onnx --video walk.mp4     # also save a tracking-camera video
  ./b8 mjpython deploy/sim_walk_forward.py checkpoints/<name>.onnx --viewer   # live viewer (macOS needs mjpython)

Dynamic commands: --script replaces the fixed timeline with a simulated
provider that calls VelocityCommandInput.set() at 10 Hz (sim time), exactly the
path a follow controller uses in the booster8_dynamic_velocity task. "-" means
the provider goes silent, so the command must time out to zero:

  ./b8 sim checkpoints/<name>.onnx --script "2:0,0,0; 5:0.3,0,0; 5:0,0,0.5; 5:0.3,0,0.3; 3:-"

Head commands: --head-script "<seconds>:<yaw>,<pitch>; ..." (rad) feeds a HeadCommandInput the
same way, alongside --script; without --script the robot stands:

  ./b8 sim checkpoints/<name>.onnx --head-script "3:0,0; 4:0.8,0; 4:-0.8,0; 3:-"
"""
import argparse
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEAD_TOL = 0.1  # rad: pass if the measured head is within this of the command at the segment's end
SETTLE_S = 1.0  # the first second of each segment not scored (head segments: after the ramp)
sys.path.insert(0, str(ROOT))  # booster8
sys.path.insert(0, str(ROOT / "deploy" / "booster8_deploy"))  # k1_policy, without booster_deploy

import booster8  # noqa: E402
from booster_mjlab.robots.booster_k1.k1_constants import HOME_KEYFRAME, get_k1_robot_cfg  # noqa: E402
from head_command import ACTIVE, HeadCommandInput, HeadControl  # noqa: E402
from k1_policy import K1Policy, walk_forward_command  # noqa: E402
from velocity_command import (  # noqa: E402
    DEFAULT_LIMITS, DEFAULT_TIMEOUT_S, SCRIPT_RATE_HZ, ScriptedProvider, VelocityCommandInput, parse_script)
from mjlab.entity import Entity  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402


def build_model():
    spec = Entity(get_k1_robot_cfg()).spec
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.25, 0.3, 0.35], rgb2=[0.15, 0.2, 0.25], width=512, height=512)
    grid = spec.add_material(name="grid", texrepeat=[2, 2], texuniform=True)
    grid.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid")
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    model = spec.compile()
    env_cfg = load_env_cfg(booster8.WALK_TASK, play=True)
    env_cfg.sim.mujoco.apply(model)  # training timestep, integrator, solver settings
    return model, env_cfg.decimation


def parse_head_script(text):
    return parse_script(text, names=("yaw", "pitch"))


def head_segments(script, head):
    """(seconds, sent, expected target, settle) per head-script segment.

    settle: seconds into the segment by which the rate limit lets the head reach the target, plus SETTLE_S.
    """
    segments, origins = [], [np.zeros(2)]
    for seconds, sent in script:
        expected = np.zeros(2) if sent is None else head.clamp(*sent)
        ramp = max(np.abs(expected - origin).max() for origin in origins) / head.max_rate
        segments.append((seconds, sent, expected, ramp + SETTLE_S))
        # During a silent segment the head is anywhere between the last command and center.
        origins = [*origins, expected] if sent is None else [expected]
    return segments


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--speed", type=float, default=0.3, help="forward command, m/s")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--walk-s", type=float, default=None, help="stop walking after this long (default: never)")
    parser.add_argument("--tol", type=float, default=0.1, help="pass if mean forward speed is within this of --speed")
    parser.add_argument("--video", type=Path, help="write an mp4 here")
    parser.add_argument("--viewer", action="store_true", help="live MuJoCo viewer, real time")
    parser.add_argument("--script", type=parse_script, help="dynamic command script (overrides --speed/--walk-s/--seconds)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="--script, --head-script: command timeout, s")
    parser.add_argument("--yaw-tol", type=float, default=0.15, help="--script: pass if mean yaw rate is within this, rad/s")
    parser.add_argument("--head-script", type=parse_head_script,
                        help="head command script, rad; with --script, or alone for a standing robot")
    args = parser.parse_args()
    head = HeadCommandInput(timeout_s=args.timeout, clock=lambda: t)
    if args.head_script:
        short = [f"{seconds:g} s (needs more than {settle:g} s)"
                 for seconds, sent, _, settle in head_segments(args.head_script, head)
                 if sent is not None and seconds <= settle]
        if short:
            parser.error(f"--head-script segments must be longer than the ramp to their target at {head.max_rate:g} "
                         f"rad/s plus {SETTLE_S:g} s; got {', '.join(short)}")
    if args.head_script and not args.script:
        args.script = [(max(sum(s for s, _ in args.head_script), 2 * SETTLE_S), (0.0, 0.0, 0.0))]
    if args.script:
        short = [seconds for seconds, _ in args.script if seconds <= SETTLE_S]
        if short:
            parser.error(f"--script segments must be longer than {SETTLE_S:g} s (the first {SETTLE_S:g} s of "
                         f"each is not scored); got {', '.join(f'{s:g} s' for s in short)}")
        # After the shorter script ends, its provider is silent.
        args.seconds = max(sum(s for s, _ in script) for script in (args.script, args.head_script or []))

    model, decimation = build_model()
    data = mujoco.MjData(model)
    policy = K1Policy(args.checkpoint)
    policy_dt = model.opt.timestep * decimation

    joints = [model.joint(name) for name in policy.joint_names]
    qadr = np.array([j.qposadr[0] for j in joints])
    dadr = np.array([j.dofadr[0] for j in joints])
    actuator_of_joint = {model.actuator_trnid[i, 0]: i for i in range(model.nu)}
    ctrl = np.array([actuator_of_joint[j.id] for j in joints])
    gyro = model.sensor("imu_ang_vel")
    gyro_adr = gyro.adr[0]
    trunk = model.body(model.jnt_bodyid[model.joint("floating_base_joint").id])

    data.qpos[:3] = HOME_KEYFRAME.pos
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qpos[qadr] = policy.default_joint_pos
    data.ctrl[ctrl] = policy.default_joint_pos
    mujoco.mj_forward(model, data)

    renderer = frames = viewer = None
    if args.video:
        renderer = mujoco.Renderer(model, 480, 640)
        camera = mujoco.MjvCamera()
        camera.type, camera.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, trunk.id
        camera.distance, camera.azimuth, camera.elevation = 2.0, 135.0, -15.0
        frames = []
    if args.viewer:
        from mujoco import viewer as mujoco_viewer
        viewer = mujoco_viewer.launch_passive(model, data)

    commands = None
    if args.script:
        # Same limits, accelerations and 10 Hz provider as the booster8_dynamic_velocity task.
        sim_time = [0.0]
        commands = VelocityCommandInput(**DEFAULT_LIMITS, timeout_s=args.timeout, clock=lambda: sim_time[0])
        provider = ScriptedProvider(args.script, policy_dt)

    head_provider = ScriptedProvider(args.head_script, policy_dt) if args.head_script else None
    control = HeadControl(policy, head)  # without a head command, exactly policy.step()
    head_log = []

    log, fell = [], False
    for step in range(int(args.seconds / policy_dt)):
        t = step * policy_dt
        if commands is None:
            command = walk_forward_command(t, args.speed, walk_s=args.walk_s)
        else:
            sim_time[0] = t
            provider.update(t, commands)
            command = commands.step(policy_dt)
        if head_provider is not None:
            head_provider.update(t, head)
        quat = data.qpos[3:7].copy()
        data.ctrl[ctrl] = control.step(policy_dt, data.sensordata[gyro_adr:gyro_adr + 3], quat,
            data.qpos[qadr], data.qvel[dadr], command)
        for _ in range(decimation):
            mujoco.mj_step(model, data)

        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, data.qpos[3:7])
        rot = rot.reshape(3, 3)
        lin_vel_b = rot.T @ data.qvel[:3]  # free-joint linear velocity is in the world frame
        yaw = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
        # Free-joint angular velocity is in the body frame: qvel[5] is the yaw rate.
        log.append((t, command[0], lin_vel_b[0], lin_vel_b[1], yaw, data.qpos[2], command[1], command[2], data.qvel[5]))
        head_log.append((t, head.engaged, head.status == ACTIVE, *control.last,
                         *(data.qpos[qadr] - policy.default_joint_pos)[control.index], np.degrees(
                             np.arccos(np.clip(rot[2, 2], -1.0, 1.0)))))
        if rot[2, 2] < 0.5 or data.qpos[2] < 0.3:
            fell = True
            print(f"FELL at t={t:.2f}s")
            break
        if renderer is not None:
            renderer.update_scene(data, camera)
            frames.append(renderer.render())
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(max(0.0, policy_dt - (time.perf_counter() % policy_dt)))

    log = np.array(log)
    if commands is not None:
        passed = script_report(args, log, commands) and not fell
    else:
        passed = walk_forward_report(args, log, data, policy_dt) and not fell
    if head_provider is not None:
        passed = head_report(args, np.array(head_log), head, fell) and passed
    if frames:
        import mediapy
        args.video.parent.mkdir(parents=True, exist_ok=True)
        mediapy.write_video(str(args.video), frames, fps=round(1 / policy_dt))
        print(f"  video: {args.video}")
    print("PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)


def script_report(args, log, commands):
    """Per script segment, skipping its first second: the command the policy saw and how the robot tracked it."""
    print(f"{args.checkpoint.name}: {log[-1, 0]:.1f} s simulated, scripted commands, timeout {args.timeout} s")
    print("  segment        sent (vx, vy, yaw)    policy saw            measured (vx, vy, yaw)    ok")
    passed, start = True, 0.0
    for seconds, sent in args.script:
        expected = np.zeros(3) if sent is None else commands.clamp(*sent)  # silent provider -> timeout -> zero
        window = log[(log[:, 0] >= start + SETTLE_S) & (log[:, 0] < start + seconds)]
        start += seconds
        if not len(window):
            print(f"  {start - seconds:4.1f}-{start:4.1f} s   (not reached)")
            passed = False
            continue
        saw = window[:, [1, 6, 7]]
        measured = window[:, [2, 3, 8]].mean(axis=0)
        ok = (np.abs(saw - expected).max() < 1e-3  # clamping/timeout reached K1Policy.step()
              and abs(measured[0] - expected[0]) <= args.tol and abs(measured[1] - expected[1]) <= args.tol
              and abs(measured[2] - expected[2]) <= args.yaw_tol)
        passed = passed and ok
        sent_text = "silent (timeout)" if sent is None else "({:+.2f}, {:+.2f}, {:+.2f})".format(*sent)
        print(f"  {start - seconds:4.1f}-{start:4.1f} s  {sent_text:<20}  ({saw[:, 0].mean():+.2f}, {saw[:, 1].mean():+.2f}, "
              f"{saw[:, 2].mean():+.2f})   ({measured[0]:+.3f}, {measured[1]:+.3f}, {measured[2]:+.3f})    "
              f"{'yes' if ok else 'NO'}")
    print(f"  final heading {log[-1, 4]:+.1f} deg, mean height {log[:, 5].mean():.3f} m")
    return passed


def head_report(args, log, head, fell):
    """Per head-script segment: the head target sent to the joints and the measured angle at the segment's end."""
    print("  head segment   sent (yaw, pitch)   target (yaw, pitch)   measured (yaw, pitch)   measured yaw range   ok")
    t, engaged, active, target, measured, tilt = log[:, 0], log[:, 1], log[:, 2], log[:, 3:5], log[:, 5:7], log[:, 7]
    passed, start = not fell, 0.0
    for seconds, sent, expected, settle in head_segments(args.head_script, head):
        window = (t >= start - 1e-9) & (t < start + seconds - 1e-9)
        name = f"  {start:4.1f}-{start + seconds:4.1f} s  "
        settled = window & (t >= start + (0.0 if sent is None else settle) - 1e-9)
        # From the first time the 10 Hz provider can send this segment's command.
        held = window & (t >= start + 1.0 / SCRIPT_RATE_HZ - 1e-9)
        start += seconds
        if not settled.any():
            print(f"{name} (not reached)")
            passed = False
            continue
        # A silent segment must hand the head back once there has been time to: timeout, the ramp from the
        # far limit, then settling.
        if sent is None:
            done = args.timeout + max(head.yaw_max, head.pitch_max, -head.pitch_min) / head.max_rate + 1.0
            ok = not engaged[window][-1] if seconds >= done else None
        else:
            ok = (engaged[held].all() and active[held].all()
                  and np.abs(target[settled] - expected).max() < 1e-6
                  and np.abs(measured[settled][-1] - expected).max() <= HEAD_TOL)
        passed = passed and (ok is None or ok)
        yaw = measured[window][:, 0]
        sent_text = "silent" if sent is None else "({:+.2f}, {:+.2f})".format(*sent)
        print(f"{name} {sent_text:<18}  ({target[window][-1, 0]:+.3f}, {target[window][-1, 1]:+.3f})      "
              f"({measured[window][-1, 0]:+.3f}, {measured[window][-1, 1]:+.3f})        "
              f"[{yaw.min():+.3f}, {yaw.max():+.3f}]     {'-' if ok is None else 'yes' if ok else 'NO'}")
    tilt = tilt[t >= SETTLE_S] if t[-1] >= SETTLE_S else tilt
    print(f"  head yaw: target [{target[:, 0].min():+.3f}, {target[:, 0].max():+.3f}] rad, "
          f"measured [{measured[:, 0].min():+.3f}, {measured[:, 0].max():+.3f}] rad")
    print(f"  max trunk tilt {tilt.max():.1f} deg (after {SETTLE_S:g} s), fell: {'yes' if fell else 'no'}")
    return passed


def walk_forward_report(args, log, data, policy_dt):
    steady = log[(log[:, 1] >= args.speed - 1e-6)]
    steady = steady[steady[:, 0] >= steady[0, 0] + 1.0] if len(steady) else steady  # skip 1 s after the ramp
    print(f"{args.checkpoint.name}: {log[-1, 0]:.1f} s simulated, commanded vx={args.speed:.2f} m/s")
    passed = len(steady) > 0
    if len(steady):
        vx, vy = steady[:, 2], steady[:, 3]
        print(f"  steady state ({len(steady) * policy_dt:.1f} s): vx {vx.mean():.3f} ± {vx.std():.3f} m/s, "
              f"vy {vy.mean():+.3f} m/s, yaw drift {steady[-1, 4] - steady[0, 4]:+.1f} deg, "
              f"height {steady[:, 5].mean():.3f} m")
        print(f"  travelled {data.qpos[0]:.2f} m forward, {data.qpos[1]:+.2f} m sideways")
        passed = passed and abs(vx.mean() - args.speed) <= args.tol
    return passed


if __name__ == "__main__":
    main()
