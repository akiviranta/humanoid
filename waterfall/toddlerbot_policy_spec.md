# ToddlerBot policy contract

What a policy trained by ToddlerBot's upstream stack expects at inference
time, so that `SoccerEnv` can run it unchanged. Stage 0 of
`second_iteration.md`.

Source: local checkout of `hshi74/toddlerbot` at commit `e337f3b`. Paths below
are relative to its `toddlerbot/` package. `Upstream fact` means read directly
from that code. `Repository fact` describes this repository. `Open` means not
yet established.

The primary reference is `policies/mjx_policy.py`, the class upstream uses to
run a trained policy both in its simulator and on the real robot. Whatever it
does at inference is the contract; the training environment
(`locomotion/mjx_env.py`) must agree with it and has not been read in full.

## Policy artefact

| Item | Value | Status |
| --- | --- | --- |
| File | `model_best.onnx`, run with `onnxruntime` on CPU | Upstream fact |
| Companion | `env_config.json` in the same folder; holds every value marked "from config" below | Upstream fact |
| Input | one float32 vector of `frame_stack * num_single_obs` values | Upstream fact |
| Output | one float32 vector with one value per controlled motor | Upstream fact |
| Distribution | Weights & Biases artefacts, or a Google Drive folder linked from upstream's `README.md` | Upstream fact; download not yet tried |

Because `env_config.json` travels with the policy, the adapter should read
scales, sizes, and action parts from it rather than hard-code them.

## Timing

| Item | Value | Status |
| --- | --- | --- |
| Physics timestep | 0.005 s (`SimConfig.timestep`) | Upstream fact, training default |
| Physics steps per action | 4 (`ActionConfig.n_frames`) | Upstream fact |
| Control rate | 50 Hz | Derived |
| `SoccerEnv` today | 0.001 s x 25 = 40 Hz, configurable | Repository fact |

`SoccerEnv` must run these policies at 50 Hz, for example 0.001 s x 20. The
physics timestep itself differs from training (0.001 s against 0.005 s);
whether that matters is a stage 3 question.

## Motor order

Upstream speaks in *motors*: the 30 actuated joints, in the order of the
`motors` section of the robot's `robot.yml`. The inference code relies on
these index ranges:

| Indices | Part |
| --- | --- |
| 0-1 | neck |
| 2-3 | waist |
| 4-15 | legs (left 4-9, right 10-15) |
| 16-22 | left arm |
| 23-29 | right arm |

Status: the ranges are an upstream fact. Upstream's motor order for
`toddlerbot_2xc` equals, name by name, the actuator order of the MJCF model
that `SoccerEnv` loads (checked in upstream's environment). The adapter should
still assert this at load time. Gripper variants carry two extra motors that
upstream drops from the observation.

## Observation

One frame, concatenated in this order (`MJXPolicy.step`):

| Field | Size | Definition | Scale (from config; default) |
| --- | ---: | --- | --- |
| Phase | 2 for walk | `sin` and `cos` of `2 pi t / cycle_time`, `t` counted in control steps since the policy started; `cycle_time` default 0.72 s | none |
| Command | walk: 3 | the entries of the command vector selected by `command_obs_indices` | none |
| Motor position | 30 | position minus the default motor position, rad | `dof_pos`, 1.0 |
| Motor velocity | 30 | rad/s | `dof_vel`, 0.05 |
| Last action | walk: 12, get-up: 30 | previous raw network output | none |
| Angular velocity | 3 | torso gyro, rad/s | `ang_vel`, 1.0 |
| Orientation | 4 | torso quaternion, `w x y z`, sign flipped so `w >= 0`, expressed relative to the yaw at the moment the policy started | `quat`, 1.0 |

Totals: 84 per frame for walking, 102 for get-up, as stated in `walk.gin` and
`get_up.gin`. Status: upstream fact.

Details that are easy to get wrong:

- **History**: 15 frames (`frame_stack`), newest first, initialised to zeros.
- **Walking blanks the upper body**: motor position entries 0-1 and 16-29
  (neck and both arms) are set to zero before scaling. Velocities are not
  blanked.
- **Get-up has its own phase**: `sin` and `cos` of progress through the
  get-up reference motion, `2 pi * step / num_frames`, where `num_frames` is
  the length of the reference (`reference/get_up_ref.py`). After `num_frames`
  steps the policy stops and holds its last target.
- **No linear velocity** is observed. It is in the critic's privileged
  observation only (`lin_vel`, motor position error, actuator force, stance).
- **Noise and delay**: training adds observation noise (`NoiseConfig`) and
  the inference code adds none. Nothing to reproduce at inference.

`SoccerEnv` already exposes the gyro. It does not yet expose motor velocities
or the root quaternion; both are needed.

## Command

Walking uses an 8-entry command vector and observes entries 5, 6, and 7:
forward, lateral, and turn (`walk_x`, `walk_y`, `walk_turn`). Their training
ranges in `walk.gin` are +-0.1, +-0.05, and +-1.0, with deadzones of 0.05,
0.05, and 0.2. Units are not stated in the config; the measurements below show
the forward command is roughly m/s. Status: upstream fact for the numbers.

If the forward range is 0.1 m/s, crossing the 5.3 m ToddlerBot pitch takes
about 50 s. That is slow for a soccer demo, and raising it means retraining
with a wider range (stage 5), not a configuration change.

The walking wrapper also modifies the command: it integrates the turn command
into a target yaw and, when the robot is more than 0.2 rad off that target
with no turn commanded, overrides the command to turn back with zero
translation. This heading hold is part of how upstream's walking behaves and
should be reproduced or deliberately left out, not forgotten.

Get-up takes a zero command.

## Action

| Item | Value | Status |
| --- | --- | --- |
| Controlled motors | union of `action_parts`: walk `['leg']` (12), get-up `['leg', 'arm', 'waist', 'neck']` (30), sorted by motor index | Upstream fact |
| Target | `default_motor_pos + action_scale * output`, rad; `action_scale` default 0.25 | Upstream fact |
| Other motors | held at the default motor position | Upstream fact |
| Delay | in simulation, the output applied is the one from `n_steps_delay` (default 1) control steps earlier; on the real robot no delay is added | Upstream fact |
| Clipping | the full 30-motor target is clipped to the robot's motor limits | Upstream fact |
| Filter | no exponential filter was seen | Upstream fact as far as read |

Consequences for `SoccerEnv`:

- Its action filter (`u = 0.8 u + 0.2 a`) must be switched off for these
  policies (`action_filter = 0`, already configurable).
- For walking, the default motor position is upstream's home pose.
  `SoccerEnv` takes its standing pose from the same `home` keyframe, so they
  should agree; a test must confirm it.
- For get-up, the default action is the first frame of the get-up reference
  motion, not the home pose, and the robot must start lying in the pose that
  reference starts from. The adapter therefore needs two things from
  upstream's reference data: that first frame and the reference length.
- Before the policy starts, upstream spends 7 s moving to the default pose
  and holds it. `SoccerEnv` resets directly into that pose, which serves the
  same purpose.

## Motor model

`sim/motor_control.py`, evaluated every physics step. For each motor with
target `a`, position `q`, velocity `qd`, acceleration `qdd`:

- Gain: `kp`, multiplied by `passive_active_ratio` (3.0) when
  `qdd * (a - q) < 0`.
- Torque before limits: `kp_effective * (a - q) - (kd_min + kd) * qd`.
- Acceleration-side limit: `tau_max` up to `|qd| = q_dot_tau_max`, then a
  linear taper to `tau_q_dot_max` at `q_dot_max`.
- Brake-side limit: `tau_brake_max`.
- Above `q_dot_max` while still commanding in the direction of motion, the
  torque is the brake limit opposing the motion.

Simulation gains are `kp / 150` and `kd / 16` of the values in `robot.yml`
(for example a leg `kp` of 2100 becomes 14 N m/rad). Per-motor-type limits
are in `descriptions/default.yml`:

| Motor | `tau_max` | `tau_brake_max` | `q_dot_max` | `kd_min` |
| --- | ---: | ---: | ---: | ---: |
| XC330 | 0.68 N m | 1.54 N m | 6.52 rad/s | 0.341 |
| XM430-W350 | 2.95 N m | 3.0 N m | 4.55 rad/s | 0.231 |

The other motor types have rows in the same file. Status: upstream fact.

Repository fact: `SoccerEnv` currently holds ToddlerBot with the same `kp`
values but no derivative term and a flat 10 N m limit. That is three to
fifteen times more torque than the real motors have, with less damping. A
policy trained against the model above should not be expected to behave the
same until this is ported (stage 3).

## Training-side facts, for stage 5

| Item | Value |
| --- | --- |
| Parallel worlds | 4096 |
| Steps | walk 1e9, get-up 6e8 |
| Episode length | walk 1000 control steps (20 s); get-up set by its reference motion |
| Randomisation | friction 0.4-1.0; damping, armature, and friction loss +-20 %; motor gains and torque limits +-10 %; body mass +-0.2 kg; backlash; optional pushes |
| Walk terrain | one flat tile by default |
| Get-up | tracks a reference motion (`reference/get_up_ref.py`); domain randomisation is switched off in `get_up.gin` |
| Algorithm | PPO, through Brax or `rsl_rl` |

## Decisions

- **Variant**: `toddlerbot_2xc`, agreed with the author. This is already
  what `robots/toddlerbot.py` loads.
- **Sensing**: the robot's onboard camera, interpreted by a learned network.
  The author does not want to depend on upstream's stereo depth pipeline
  (`depth/`, off-board depth estimation). For this iteration it changes
  nothing, because get-up and walking are blind. For the soccer iteration it
  means ball and opponent information comes from camera images through a
  neural network, with a limited field of view, not from motion capture as
  in the paper. The author has decided that the soccer policy consumes
  pixels directly (end to end), as in the paper's vision follow-up, rather
  than positions from a separate perception model. The exact camera hardware
  has not been checked.

## Still open

- The lying pose and first frame of the get-up reference must be exported
  from upstream for the adapter (stage 2). The reference itself is known: 400
  frames, 8.0 s, starting with the torso at z = 0.13 m and pitched back about
  70 degrees, ending upright.
- The simple `kp`-only hold that `SoccerEnv` uses for ToddlerBot must be
  replaced by upstream's motor model (stage 3).

## Models and simulators upstream uses

| | Training | Upstream's own CPU simulator | `SoccerEnv` |
| --- | --- | --- | --- |
| Model file | `toddlerbot_2xc_mjx.xml` | `toddlerbot_2xc.xml` | `toddlerbot_2xc.xml` |
| Self-collision pairs | 4 | 65 | 65 |
| Physics timestep | 0.005 s | 0.001 s | 0.001 s |
| Steps per action | 4 | 20 | configurable |
| Motor model | upstream's | upstream's | simple hold, to be replaced |

The two model files differ only in their contact pairs and solver iteration
count. Upstream's CPU simulator therefore already runs MJX-trained policies
on the same model and timestep that `SoccerEnv` uses, which makes it the
reference to match in stage 3.

## Stage 1 baseline: pretrained policies in upstream's CPU simulator

Measured on macOS with `tools/upstream/run_toddlerbot_policy.py`, 22 s of
simulated time per walking run (the first 7 s is upstream's preparation
phase), one run per command unless noted.

| Walk command (forward, lateral, turn) | Outcome |
| --- | --- |
| 0, 0, 0 | stands in place, stable |
| 0.05, 0, 0 | walks forward at about 0.064 m/s, stable |
| 0.075, 0, 0 | walks forward at about 0.077 m/s, stable |
| 0.1, 0, 0 (top of the training range) | falls about 3 s after starting, in two runs out of two |
| -0.05, 0, 0 | moves backward at only about 0.014 m/s |
| 0, 0.05, 0 | moves about 0.04 m/s forward and 0.015 m/s sideways |
| 0, 0, 0.5 | turns, stable |

Get-up, started from the first frame of its reference with
`--init_from_ref`: the torso is upright at standing height after about 8 s
and stays there (two runs out of two).

What this establishes:

- The pretrained policies run and mostly work outside the simulator they were
  trained in. The baseline to match in `SoccerEnv` is this behaviour, not
  perfect tracking.
- The walking policy has a forward bias and is unreliable at its top command.
  Usable forward speed is about 0.06 to 0.08 m/s.
- Get-up has only been shown from the reference's exact start pose. From
  other lying poses (reached by letting the standing robot drop into the
  start joint configuration) it did not get up.
- Upstream's `--init_from_ref` does nothing for the get-up policy, because
  the policy does not keep its reference; the runner script works around it.
