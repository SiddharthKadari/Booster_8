# Checkpoints

Deployable ONNX policies (observation normalizer and metadata included). Add a
row for every file you commit. Sim numbers are for a 0.3 m/s forward command,
steady state, from `./b8 sim` (training robot model) and from booster_deploy's
`--mujoco` controller (Booster's `K1_22dof.xml`).

| File | Source | `./b8 sim` | booster_deploy sim | Notes |
|---|---|---|---|---|
| `hw3_ckpt2_tall.onnx` | HW3 Checkpoint 2, `model_12800.pt` (`Course-Booster-K1-Rewards`, Siddharth's HW3 rewards) | vx 0.34 m/s, yaw drift −16° / 7 s, trunk 0.51 m | vx 0.27 m/s, yaw drift −0.5° / 4 s, stands at 0.51 m | **Default** for `booster8_walk_forward` |
| `hw3_ckpt1.onnx` | HW3 Checkpoint 1, `model_12650.pt` (same task) | vx 0.35 m/s, yaw drift −6.5° / 7 s, trunk 0.42 m | vx 0.30 m/s, yaw drift −6° / 4 s, squats to 0.36 m when stopped | Crouched gait |

Both were exported from their `.pt` files with `./b8 export ... --task Booster8-K1-Walk`.
That is valid because the HW3 task differs from the baseline only in rewards.
