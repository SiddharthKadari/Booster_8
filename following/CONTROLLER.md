# Operator controller for the live follower

With `--controller`, the live follower ([LIVE.md](LIVE.md)) follows only the person the operator picks on a game controller. The robot stands until the operator confirms a person in view. It follows only that person's track ID and never switches to someone else by itself. There is also a manual mode that drives the robot from the sticks.

The controller code does not depend on the hardware. Buttons are named by where they are on the pad, so the same bindings work for the Booster remote, Xbox-layout pads (GameSir in Xbox mode) and PlayStation pads. **No physical pad is read yet** (see [Still to do on hardware](#still-to-do-on-hardware)). Until then, a pad is emulated with the keyboard.

## Try it without a robot

```bash
python3 following/controller_demo.py                 # interactive
python3 following/controller_demo.py --script "1:i; .3:o; .3:l; 3:k; 1:-"
python3 -m unittest following/tests/test_controller.py -v
```

The demo runs the real `ControllerBrain`, `PolicyLink`, `VelocityCommandInput` and `HeadCommandInput` over UDP on 127.0.0.1. Instead of a camera, it has three made-up people in front of a robot that moves exactly as commanded. Keys 1, 2 and 3 hide or show a person. Key 0 disconnects or reconnects the pad.

On the robot, add `--controller keyboard` to the brain's command in [LIVE.md section 3](LIVE.md#3-run-on-the-robot). The brain's terminal then becomes the pad. Without `--controller`, the brain behaves exactly as before.

## Mapping

| Position | Action | Key (emulated pad) | Xbox / GameSir | PlayStation | Booster remote field |
|---|---|---|---|---|---|
| FACE_TOP | Start tracking: select a person (also rearms after a stop) | i | Y | Triangle | y |
| FACE_RIGHT | Confirm the selected person and follow | l | B | Circle | b |
| FACE_LEFT | Cancel the target | j | X | Square | x |
| FACE_BOTTOM | Pause / resume following | k | A | Cross | a |
| LB | Previous visible person ID | u | LB | L1 | lb |
| RB | Next visible person ID | o | RB | R1 | rb |
| LT | Speed limit −0.02 m/s (**on release**, see below) | [ | LT | L2 | lt |
| RT | Speed limit +0.02 m/s | ] | RT | R2 | rt |
| DPAD_UP | Following distance +0.1 m | t | Up | Up | hat_u |
| DPAD_DOWN | Following distance −0.1 m | g | Down | Down | hat_d |
| BACK (minus) | **Software safety stop** | - | View | Create | back |
| START (plus) | Manual / automatic | = or + | Menu | Options | start |
| Left stick | Manual: forward speed and turning | w s a d | | | lx, ly |
| Right stick | Manual: head yaw and pitch | arrow keys | | | rx, ry |

How the inputs are read:
- Every button acts on its rising edge (`EdgeDetector`). Analog triggers count as pressed at 0.6 and released at 0.4.
- A button that is already held when the pad connects or reconnects is not a press.
- Bindings are changed with `--bindings "ACTION=POSITION[,POSITION]; ..."` (actions as in `controller_input.Action`), and the change is checked before anything loads.
- Each pad's names for the positions are a `Profile` in `controller_input.py`.

## Conflicts with booster_deploy and the robot

These were checked against booster_deploy `7bb1462` (`utils/remote_control_service.py`, `controllers/booster_robot_controller.py`) and booster_robotics_sdk `b002d9e` (`RemoteControllerState`):

- **A and X (FACE_BOTTOM, FACE_LEFT).**
  - booster_deploy reads `BTN_X` (custom mode and the prepare pose) and `BTN_A` (start the policy) from an evdev pad. As a fallback it reads fields `x`/`a` of `/remote_controller_state`.
  - It reads them only until the policy runs. That holds for `prepare_mode="standing"`, which every Booster_8 task uses.
  - The brain drops every press from before the policy's first poll, and again at every policy restart. The STOP press is the exception and is kept. So the A that starts the policy never pauses anything.
  - `check_bindings(..., prepare_mode="walking")` refuses A and X, because booster_deploy then reads A while the policy runs.
- **LT + minus (damping) and LT + plus (standing)** are the robot remote's own combinations ([deploy/README.md](../deploy/README.md#run-on-the-robot)). They go first:
  - While LT is held, minus and plus are not STOP and MODE.
  - LT changes the speed when it is released, and only if neither combination was pressed during that hold. **This is the limitation for LT:** speed down takes effect on release, not on press. RT is in no combination and acts on press.
  - A combination does latch the software stop. The robot changes mode underneath the follower, so the follower must not carry on afterwards.
- **HOME** (pairing) cannot be bound.
- **Sticks and D-pad.** booster_deploy's stick, D-pad and keyboard driving (`w/s/a/d/q/e`, space) set velocities only for tasks with `vel_command`. Every Booster_8 task has `vel_command = None`. Its keyboard keys are read in the policy's terminal, not the brain's.
- **Labels vs positions.** booster_deploy checks evdev codes, not positions. `BTN_X` is the same code as `BTN_NORTH`, and which button reports it depends on the pad and its driver. Check it with `evtest` on the actual pad (see below).

## Safety behavior

| Event | Body | Afterwards |
|---|---|---|
| Software stop (BACK) or a robot combination | zero at once, in every mode | latched. Only FACE_TOP (select) rearms it, into selecting, still standing |
| Cancel | zero | idle, no target |
| Pause | zero | target kept. Resume only if that ID is in view, otherwise selecting |
| Pad disconnected (no snapshot for 0.5 s, or the remote reports removal) | zero. Manual sticks read as centered | following becomes paused. It does not resume by itself on reconnect |
| Target missing | zero from the first frame without it | after 0.5 s (`SearchSettings.coast_s`) it counts as lost: selecting, with the old ID highlighted. **No search and no switch to another person.** Reappearing does not resume |
| Policy restart | zero | following or paused becomes selecting |
| Manual → automatic | zero | selecting. A person must be confirmed again |
| Stale robot readings in manual | zero | as in following, which the existing search already handles |

Speed and the safety checks:
- **Speed limit.** It starts at 0.10 m/s, moves in 0.02 steps and stays within 0.02 to 0.20 m/s. It caps both following and manual driving.
- **Existing caps are unchanged.** The policy side still rejects any reply with vx outside [0, 0.20] m/s, |yaw| > 0.30 rad/s while walking, or head angles outside the head input's limits. `VelocityCommandInput` still applies its limits, ramps and 0.5 s timeout.
- **Following distance.** It moves in 0.1 m steps within 1.0 to 3.0 m. `--goal-m` must lie in that range.

**Manual driving is forward and turning only.** The existing link carries no sideways speed and rejects negative vx. Allowing backward or sideways driving would mean changing those safety checks, so pulling the left stick back stands still and its sideways axis turns the robot. The right stick sets the head angles directly: up looks up, and centered returns to the default pose.

The software stop is a latched zero command through the existing ramp. **It is not an emergency stop.** Ctrl-C in the policy's window and the robot's own controls (LT + minus) remain the way to stop.

## UDP protocol

**Unchanged.** It is still `B8Q2` / `B8A2` ([LIVE.md](LIVE.md#what-happens-in-the-code)). The pad is read on the brain's side, where the follower runs, so its effects reach the policy as ordinary replies: zero velocity, or the manual command, and head targets. booster_deploy reads pads in its main process and passes only `vx, vy, vyaw` to the inference process, so the policy side never sees buttons. `PolicyLink`, `LivePolicy` and the policy's checks are untouched.

Stop latency is at most one poll cycle: the press is applied to the next reply, and the poll deadline is 450 ms. If the brain stops answering, the existing deadline stops the body.

## Code

| File | What |
|---|---|
| `controller_input.py` | Positions, actions, profiles (`xbox`, `gamesir`, `playstation`, `booster_remote`), bindings and their checks, `EdgeDetector`, `ControllerInput` (thread-safe: providers push, the brain polls), `MockController`, `state_from_remote` for `RemoteControllerState` messages |
| `operator_console.py` | `OperatorConsole` state machine, `ControllerBrain` (a `Brain` with the console in front; reuses `PersonSearch`, `Follower` and `Brain.answer_frame`) |
| `keyboard_controller.py` | The terminal as a pad |
| `controller_demo.py` | The demo above |
| `follower.py` | `Follower.max_vx` (default 0.20, as before) |
| `../perception/booster8_perception/search.py` | `PersonSearch.select(track_id)`: track a confirmed ID at once |

## Still to do on hardware

1. **A provider for the real pad.** It must push `ControllerState` snapshots into the brain's `ControllerInput` at least every 0.5 s, from a thread. Two sources exist:
   - The Booster remote's `/remote_controller_state` topic (`booster_interface/msg/RemoteControllerState`, best-effort QoS, as booster_deploy subscribes to it). `state_from_remote()` already converts a message.
   - An evdev pad, which needs a profile from its event codes.

   Each of these needs checking on the robot:
   - Whether the topic is published while booster_deploy runs.
   - At what rate (if the remote publishes only on change, the provider has to repeat the last state).
   - Whether a second reader of an evdev device interferes with booster_deploy's.
2. **Verify the Booster remote profile:**
   - that its `a/b/x/y` sit at the Xbox positions;
   - that `back`/`start` are minus/plus;
   - the sign of `ry`;
   - whether its `lt`/`rt` are buttons (they are booleans in the SDK message).
3. **Verify the reserved combinations:** that LT + minus/plus are the remote's mode switches, and whether other combinations exist.
4. **`evtest` on any evdev pad.** Find which physical buttons report `BTN_A`/`BTN_X`, which booster_deploy uses for start and prepare.
5. Everything in [LIVE.md: Not verified on hardware](LIVE.md#not-verified-on-hardware), including live `distance_m`. Without it, following asks for zero.
