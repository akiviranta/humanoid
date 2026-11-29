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

The executable form of this contract is `simulation/toddlerbot_policy.py`. It
is tested against observations, outputs, and motor targets recorded in
upstream's simulator (`tests/data`), so where this document and that test
disagree, the test is right.

## Policy artefact

| Item | Value | Status |
| --- | --- | --- |
| File | `model_best.onnx`, run with `onnxruntime` on CPU | Upstream fact |
| Companion | `env_config.json` in the same folder; holds every value marked "from config" below | Upstream fact |
| Input | one float32 vector of `frame_stack * num_single_obs` values | Upstream fact |
| Output | one float32 vector with one value per controlled motor | Upstream fact |
| Distribution | Weights & Biases artefacts, or a Google Drive folder linked from upstream's `README.md` | Upstream fact; the Drive folder works |
| Skill | `args.json` in the same folder, field `env` (`walk` or `get_up`) | Upstream fact |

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
- **Get-up phase rounding**: upstream recovers `step` as
  `floor(step * 0.02 / 0.02)`, which rounds down on some steps (29 becomes
  28), so the phase occasionally repeats a frame. The adapter reproduces this
  rather than correcting it.
- **Positions are relative to the home pose for both skills**, even though
  get-up actions are offsets from a different pose.
- **Angular velocity and orientation are one physics step old** in upstream's
  simulator (it reads quantities MuJoCo computed before the last 1 ms
  integration step). `SoccerEnv` has the same lag for the same reason. It is
  not modelled on purpose and is far smaller than any real sensor delay.
- **No linear velocity** is observed. It is in the critic's privileged
  observation only (`lin_vel`, motor position error, actuator force, stance).
- **Noise and delay**: training adds observation noise (`NoiseConfig`) and
  the inference code adds none. Nothing to reproduce at inference.

`SoccerEnv.observation` exposes all of this: `joint_positions`,
`joint_velocities`, `gyro`, and `orientation`.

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
translation. The turn-back rates are not symmetric: 0.8 for a positive error,
-0.2 for a negative one. While the robot is within 0.2 rad of the target, the
turn command the network sees is zero even if a turn is commanded, so a
commanded turn reaches the network only once the target has moved 0.2 rad
ahead. This heading hold is part of how upstream's walking behaves; the
adapter reproduces it and a recorded rollout checks it.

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
- During the first 3 s of a get-up, upstream overrides the two neck targets
  with the reference's first frame.
- Before the policy starts, upstream spends 7 s moving to the default pose
  and holding it (1 s of holding before a get-up). `PolicyController` holds
  the default pose for 1 s instead. This is not cosmetic: see the 0.1 m/s row
  in the comparison below.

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

Repository fact: `SoccerEnv` uses this model for ToddlerBot
(`simulation/position_loop.py`), with gains and limits read from upstream's
`default.yml` and `robot.yml`. On 298 evaluations recorded from upstream,
including speeds where the driving torque tapers, the torques agree to 1e-6
N m. No recorded joint exceeded its `q_dot_max`, so the over-speed rule is
implemented from the code and not checked against a recording. One detail of
that rule: upstream tests the sign of `q_dot * a` (the target), not of the
error; reproduced as it is.

Before this port, `SoccerEnv` held ToddlerBot with the same `kp` but no
derivative term and a flat 10 N m limit. With that, the walking policy fell
within seconds for every non-zero command and the get-up failed. The motor
model was the whole sim-to-sim gap.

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

Nothing blocks stages 4 and 5. Recorded for later:

- The over-speed rule of the motor model has no recording to check against.
- The friction cone (see "Findings" below) is a decision to take before
  training our own policies.

The get-up reference is exported by
`tools/upstream/export_get_up_reference.py` into `get_up_reference.json` next
to the policy: 400 frames (8.0 s), the first frame's motor targets, and the
lying start pose (torso at z = 0.13 m, pitched about 70 degrees).

## Models and simulators upstream uses

| | Training | Upstream's own CPU simulator | `SoccerEnv` |
| --- | --- | --- | --- |
| Model file | `toddlerbot_2xc_mjx.xml` | `toddlerbot_2xc.xml` | `toddlerbot_2xc.xml` |
| Self-collision pairs | 4 | 65 | 65 |
| Floor | flat terrain tile | generated flat terrain: a plane, friction 1.0 | pitch plane, friction 1.0 |
| Floor contacts | explicit pairs | explicit pairs | collision bitmasks (see `SoccerEnv`) |
| Friction cone | pyramidal | pyramidal | pyramidal |
| Physics timestep | 0.005 s | 0.001 s | 0.001 s |
| Steps per action | 4 | 20 | 20 for these policies |
| Motor model | upstream's | upstream's | upstream's, ported |
| MuJoCo | MJX | 3.3.4 | 3.16 |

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

## Stage 3 comparison: the same policies in `SoccerEnv`

One ToddlerBot at (-1, 0) on its scaled pitch, 15 s of walking per command
after `PolicyController`'s 1 s hold, speeds averaged from 2 s onwards.
Upstream's numbers are the stage 1 baseline above.

| Walk command (forward, lateral, turn) | Upstream's simulator | `SoccerEnv` |
| --- | --- | --- |
| 0, 0, 0 | stands | stands |
| 0.05, 0, 0 | 0.064 m/s | 0.065 m/s |
| 0.075, 0, 0 | 0.077 m/s | 0.074 m/s |
| 0.1, 0, 0 | falls about 3 s after starting | falls 1.7 s after starting |
| -0.05, 0, 0 | 0.014 m/s backward | 0.014 m/s backward |
| 0, 0.05, 0 | 0.04 m/s forward, 0.015 m/s sideways | 0.040 m/s forward, 0.016 m/s sideways |
| 0, 0, 0.5 | turns | turns at 0.39 rad/s |

Across twelve starting headings (every 30 degrees), 20 s each: 12 of 12
upright at 0.05 (0.065 to 0.066 m/s) and at 0.075 (0.074 to 0.077 m/s); 0 of
12 upright at 0.1.

Get-up from the reference start pose: upright at standing height 6.4 s after
the policy starts, when the robot faces along a pitch axis.

Tests pin the pieces this rests on: observation frames built from 160
recorded states per skill agree with upstream's to 2e-5, motor targets to
1e-6, and the network run on recorded states reproduces upstream's targets
to 1e-3.

## Findings

- **The motor model was the gap.** Nothing else had to change for the
  pretrained policies to behave in `SoccerEnv` as they do upstream.
- **The 0.1 m/s command depends on how the walk starts.** Started from the
  exact home pose at rest, the robot walks at 0.084 m/s and stays up in 12 of
  12 headings. Started after standing for 0.5 s or more, as upstream does and
  as a real robot would, it falls in every run. In upstream's own scene a
  1e-4 rad change of the starting joint angles flips the outcome. The policy
  is at the edge of what it can do there.
- **0.075 m/s is only safe when held from the start.** Stage 4 found that
  switching from a zero command to 0.075 one to five control steps into the
  gait cycle makes the robot fall about 3 s later, while switching at 0, 18,
  or 36 steps (the cycle is 36 steps) does not. A 0.05 command survived every
  switching moment tried and gives 0.065 m/s. The scripted scenarios
  therefore command 0.05. A policy for the pitch has to accept command
  changes at any moment, which is one more reason to train our own.
- **The pretrained get-up is tied to the simulator it was trained in.** It
  succeeds with the robot facing within 10 degrees of a pitch axis and fails
  from 15 degrees on. The cause is the pyramidal friction cone, MuJoCo's
  default and what upstream trains with: it gives more friction along the
  world axes than diagonally, and the get-up was trained facing one axis with
  domain randomisation switched off. With the elliptic cone, which is the
  same in every direction, it fails at every heading, and with the pyramidal
  cone at friction 0.8 instead of 1.0 it fails as well. It also only works
  from its exact start pose. A get-up for the pitch, and for a real floor,
  has to be trained by us with randomised friction, heading, and start pose
  (stage 5).
- **Walking does not have this problem**: same speeds with either cone and at
  every heading. It was trained with friction randomised from 0.4 to 1.0.
- **Decision to take before stage 5**: which friction cone `SoccerEnv` and
  our training use. Real friction does not depend on heading, which argues
  for the elliptic cone; upstream trains with the pyramidal one. `SoccerEnv`
  keeps MuJoCo's default (pyramidal) for now so that it matches upstream.
