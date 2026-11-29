# Second iteration: learned get-up and walking for ToddlerBot

## Goal

A ToddlerBot in `SoccerEnv` that gets up from the ground and walks where it
is told, driven by policies we can train ourselves, with a video and metrics
produced from any saved checkpoint. This is the demoable result of the
iteration. Soccer tasks and self-play are the third iteration.

## Decisions already made

1. **Skills**: get-up from the ground and velocity-commanded walking.
   Standing still is already solved by the position hold and is not a
   learning task.
2. **Tasks, not environments.** A skill is a reward, termination rule, reset
   distribution, and command on top of a simulation; no new environment class
   per skill.
3. **Build on ToddlerBot's upstream training stack** (`hshi74/toddlerbot`:
   MJX, PPO, domain randomisation, ONNX export) instead of writing our own.
4. **Training never renders.** Many independent worlds are simulated in
   parallel on an NVIDIA GPU; upstream's default is 4096. Video is made
   afterwards from a checkpoint.
5. **ToddlerBot only.** Berkeley Humanoid Lite stays loadable and tested.
6. **Retraining is acceptable** when the simulation changes.
7. **Variant and sensing**: `toddlerbot_2xc`. The soccer policy of the third
   iteration will take onboard camera pixels directly, without upstream's
   stereo depth pipeline. Get-up and walking in this iteration are blind.
8. **Upstream stays separate**, so `SoccerEnv` remains the one place policies
   run and stays configurable per robot.
9. **Inference before training**, to validate the simulator first. A failure
   then points at the simulator or the adapter, not at training.

## Facts about upstream this plan relies on

Checked against the local checkout at commit `e337f3b`.

| Item | Value | Where |
| --- | --- | --- |
| Train command | `python toddlerbot/locomotion/train_mjx.py --gin-file <skill> --env <skill>` | `README.md` |
| Skills present | `walk`, `get_up`, and others | `toddlerbot/locomotion/*.gin` |
| Parallel worlds | 4096 | `ppo_config.py` |
| Training length | 1e9 steps for walk, 6e8 for get-up | `walk.gin`, `get_up.gin` |
| Control rate | 50 Hz (0.005 s timestep, 4 steps per action) | `mjx_config.py` |
| Action | scaled offsets (0.25) from a default pose, one step of delay | `mjx_config.py` |
| Walk observation | phase, command, motor positions and velocities, last action, angular velocity, orientation quaternion; a larger privileged set for the critic | `walk.gin` |
| Policy file | `model_best.onnx`, run with `onnxruntime` | `policies/mjx_policy.py` |
| Pretrained policies | downloadable, linked from upstream `README.md` | not verified |
| Pinned versions | `mujoco==3.3.4`, `jax==0.4.28`, `numpy==1.26.4`, `torch==2.3.1` | `pyproject.toml` |

## Boundary decision: two environments, one contract

JUDGMENT CALL. Upstream pins `mujoco==3.3.4` and about fifty other packages;
this repository runs `mujoco` 3.16. Rather than merge them, upstream runs in
its own environment and this repository consumes what it exports:

- **Upstream environment**: training, on the GPU machine.
- **This repository**: loads the exported ONNX policy, rebuilds the policy's
  observation from `SoccerEnv`, applies its actions, evaluates, and renders.

The contract between them is the policy file plus a written specification of
its observation and action. Running a policy trained in upstream's simulator
inside ours is a sim-to-sim transfer. That is useful in itself: it is the
closest available rehearsal of sim-to-real, and a policy that survives it is
less likely to be exploiting one simulator's quirks.

## Order: inference before training

Stages 1 to 4 need no GPU and no training. They use upstream's pretrained
policies to prove the contract and the evaluation path on the Mac. Training
(stage 5) then only has to reproduce a known-good result.

## Waterfall

### 0. Freeze the policy contract

**Work**

- Read upstream's walk and get-up tasks and write
  `waterfall/toddlerbot_policy_spec.md`: every observation field with its
  order, scaling, frame, noise, delay, and history; the action's joint order,
  scale, default pose, filter, and delay; the control rate; the motor model;
  the randomisation ranges; and the reference motions the rewards track.
- Mark each item as upstream fact, repository fact, or assumption.
- Confirm that pretrained policies exist for the agreed variant.

**Gate**

- The specification exists and names every input and output of both policies.
- Every item under "Still open" in the specification is closed or listed
  as a blocker.

### 1. Run upstream as it is

**Work**

- Create upstream's environment inside the checkout on the Mac, following its
  documentation. Do not change this repository's dependencies.
- Download the pretrained walk and get-up policies and run them in upstream's
  own MuJoCo simulation.

**Gate**

- Both policies run in upstream's simulator and behave as in upstream's
  videos. If a policy cannot be obtained or run, that is a blocker to resolve
  before any code is written here.

**Result**: done; measurements are in `toddlerbot_policy_spec.md`. Setup notes
for macOS, as actually needed:

```sh
cd assets/toddlerbot
uv venv --python 3.10 .venv
echo 'pybullet ; sys_platform == "never"' > /tmp/toddlerbot_overrides.txt
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk \
  VIRTUAL_ENV=$PWD/.venv uv pip install -e ".[macos]" --overrides /tmp/toddlerbot_overrides.txt
```

`pybullet` does not build here and is only used by upstream's VR
teleoperation. `SDKROOT` is needed when the default macOS SDK is newer than
the installed linker. Checkpoints come from the Google Drive folder linked in
upstream's `README.md` and unpack into `assets/toddlerbot/ckpts/`. Policies
are run with `tools/upstream/run_toddlerbot_policy.py`.

### 2. Policy adapter in this repository

**Work**

- Add `onnxruntime` and a policy runner that loads an ONNX file.
- Build the policy's observation from `SoccerEnv` state exactly as specified
  in stage 0, and map its action back to joint targets. `SoccerEnv` needs
  motor velocities and the root orientation exposed, and a 50 Hz
  configuration.
- Expose the result as a controller alongside `stand`, `random`, and
  `passive`, with a velocity command input for walking.

**Gate**

- Tests prove observation order, shapes, and scaling against the
  specification, and action order and limits against the model.
- The same observation computed in upstream's simulator and in `SoccerEnv`
  from an identical state agrees to numerical tolerance.

**Result**: done. `simulation/toddlerbot_policy.py` is the adapter;
`--policy FOLDER` runs it in the viewer and the headless runner.
`SoccerEnv.observation` gained `joint_velocities` and `orientation`, and
`SoccerEnv.set_pose` starts a robot in a pose other than standing. The gate's
"identical state" check uses states, observation frames, network outputs, and
motor targets recorded in upstream's simulator (`tests/data`). Two
dependencies were added: `onnxruntime` and `pyyaml` (for upstream's motor
configuration files).

### 3. Close the sim-to-sim gap

**Work**

- Replace ToddlerBot's simple position hold with upstream's motor model
  (torque-speed curve, gains, and delay), keeping the OP3 and Berkeley paths
  unchanged.
- Run both policies in `SoccerEnv`; where behaviour differs from upstream's
  simulator, find the cause (contacts, friction, timestep, collision geometry,
  actuator model) and record it.
- Define the metrics: get-up success rate and time; for walking, velocity
  tracking error, fall rate, and distance covered per command.

**Gate**

- Get-up succeeds and walking tracks commands in `SoccerEnv` at rates agreed
  in stage 0, across several seeds, on the scaled pitch.
- Every remaining difference from upstream's simulator is documented.

**Result**: done; numbers and findings are in `toddlerbot_policy_spec.md`.
The motor model was the whole gap: with it ported
(`simulation/position_loop.py`, checked against torques recorded upstream),
both pretrained policies behave in `SoccerEnv` as they do in upstream's
simulator, command by command. No rates were agreed in stage 0, so the gate
was read as "matches the stage 1 baseline", which it does, including the fall
at the 0.1 m/s command. Metrics so far are measured by ad hoc scripts; stage
4 turns them into the evaluation command.

Two limits of the pretrained policies came out of this stage and shape stage
5: walking is usable up to about 0.075 m/s, and the get-up only works from
its exact start pose with the robot facing along a pitch axis.

### 4. Evaluation and video from a checkpoint

**Work**

- One headless command: policy file in, metrics and an `.mp4` out. Rendering
  uses MuJoCo's offscreen renderer (EGL on Linux without a display).
- Scripted evaluation scenarios: fall and get up, walk a square, walk to the
  ball.
- The interactive viewer accepts the same policy and a live velocity command.

**Gate**

- The command works on macOS and on headless Linux.
- A video exists for each scenario with the pretrained policies. This is the
  first demo.

**Result**: done on macOS; not yet run on Linux. `simulation/evaluate.py`
has four scenarios (`commands`, `square`, `get_up`, `to_ball`), each writing
a JSON file of metrics and an `.mp4`. With the pretrained policies: get-up
in 6.2 s; get up and walk 1.3 m to the ball in a further 21 s; a 0.4 m
square in 46 s, ending 0.11 m from its start. The viewer takes a live
walking command from the keyboard (not exercised by a test, since it needs
a window). "Fall and get up" is, as expected, "start lying in the policy's
start pose and get up". One dependency was added: `imageio[ffmpeg]`, which
brings its own video encoder.

Open at this gate: the command has to be run once on headless Linux
(`MUJOCO_GL=egl`), which will happen when the NVIDIA machine is set up in
stage 5.

### 5. Train our own

**Work**

- Set up upstream's environment on the NVIDIA machine at the pinned commit
  and record the exact versions.
- Train get-up and walking unchanged from upstream's configuration. Record
  throughput, wall-clock time, and learning curves.
- Export the policies and evaluate them with stage 4.
- Only then change something deliberately (for example the command range
  needed on the pitch) and retrain.

**Gate**

- Policies we trained meet the stage 3 metrics, on more than one seed.
- A run can be reproduced from its recorded commit, configuration, and seed.

### 6. Review

**Work**

- Test the feature set end to end and review the code added in this
  iteration.
- Write a short report: metrics, videos, known gaps, and open risks.
- Prepare the inputs for the third iteration: how locomotion skills reach the
  soccer task (frozen low-level policy, distillation, or fine-tuning), and
  whether the soccer task is built inside upstream's batched simulator, which
  would mean maintaining a fork.
- Prepare the pixel-policy inputs for the third iteration: the real camera's
  resolution, field of view, frame rate, and mounting; an egocentric camera in
  the simulated model to match; how images are rendered for thousands of
  parallel worlds; and how rendered images are made to resemble the real
  room.

**Gate**

- The report exists and the author has signed off on starting the third
  iteration.

## Risks

- **Pretrained policies may not match our variant or may not be available.**
  Stage 1 finds out immediately; the fallback is to do stage 5 first.
- **The sim-to-sim gap may be large.** Closed in stage 3: it was the motor
  model.
- **The pretrained get-up will not do for the demo.** It depends on the
  heading-dependent friction of the simulator it was trained in and on its
  exact start pose. "Fall and get up" in stage 4 can only be shown as "lie
  down in the start pose, facing a pitch axis, and get up" until we train our
  own in stage 5, with randomised friction, heading, and start pose.
- **Friction cone.** MuJoCo's default cone makes friction depend on heading.
  Upstream trains with it. Whether we keep it is a decision for stage 5.
- **Upstream changes or breaks.** The checkout is recorded but not yet
  pinned by a script; that becomes necessary at stage 5, when a second
  machine is involved.
- **Upstream's stack is large and pinned to old versions.** Installation on
  the GPU machine may take effort unrelated to robotics.

## Execution rule

One stage at a time, each ending at its gate with the checks in
`simulation/README.md` passing. Do not start training before stage 4 can turn
a policy file into a video.

## Status

- [x] 0. Freeze the policy contract (`toddlerbot_policy_spec.md`)
- [x] 1. Run upstream as it is (walk and get-up run; baseline recorded)
- [x] 2. Policy adapter in this repository (`simulation/toddlerbot_policy.py`)
- [x] 3. Close the sim-to-sim gap (upstream's motor model ported; behaviour matches)
- [x] 4. Evaluation and video from a checkpoint (macOS; headless Linux still to be run)
- [ ] 5. Train our own
- [ ] 6. Review
