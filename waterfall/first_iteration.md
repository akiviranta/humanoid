# First iteration: simulation to trainable soccer policies

## Goal

Build a reproducible MuJoCo training stack for ToddlerBot and Berkeley
Humanoid Lite that can eventually transfer the same learned skill structure to
physical robots. The first milestone is not hardware control: it is a
walkable, reproducible policy in simulation, with the simulation boundary
matching the eventual hardware command/observation boundary as closely as can
be justified before either robot is acquired.

The local reference is
[`papers/Haarnoja2023arxiv_learning_agile_soccer_skills_for_a_bipedal_robot_with_reinforcement_learning.pdf`](../papers/Haarnoja2023arxiv_learning_agile_soccer_skills_for_a_bipedal_robot_with_reinforcement_learning.pdf).
The paper is a source of design evidence, not a complete implementation
specification. Every value that cannot be recovered from it must be recorded
as an assumption and tested for sensitivity.

## Important boundary decisions

1. **Simulation must share the hardware-facing command semantics, not require
   the hardware transport.** While the robots are unavailable, we cannot
   truthfully implement or validate their final motor APIs. We will define a
   typed robot command/observation contract containing units, joint ordering,
   limits, timestamps, control mode, and latency. MuJoCo will implement that
   contract locally. A future ROS 2 or vendor-driver adapter will implement
   the same contract once the hardware and official API are available.
2. **Robot-specific output adapters are expected.** A shared policy backbone
   may feed a per-robot action head/adapter. Joint count, ordering, limits,
   actuator dynamics, and sensor layouts must not be hidden behind unsafe
   positional assumptions.
3. **One robot at a time for the first trainable baseline.** Implement and
   validate one complete robot pipeline before generalizing shared training
   infrastructure to the second robot.
4. **No unsupported claims of sim-to-real fidelity.** Actuator constants,
   backlash, friction, latency, sensor noise, and motor-controller behavior
   remain provisional until verified against hardware documentation or
   measurements.
5. **Robot class hierarchy.** The simulation-facing hierarchy is
   `Robot -> Humanoid -> ToddlerBot` and
   `Robot -> Humanoid -> BerkeleyHumanoidLite`. `Robot` owns shared metadata
   and contract validation, `Humanoid` owns bipedal conventions, and concrete
   classes own model assets and mappings. Concrete classes must fail explicitly
   until their model inventory is complete; they must not contain guessed joint
   names or motor constants.

## Waterfall

### 0. Freeze the evidence and acceptance criteria

**Work**

- Read the local paper completely and extract the exact observation fields,
  action semantics, control rate, simulator timestep, actuator/control mode,
  reward terms, termination conditions, network/training details, curriculum,
  randomization, and evaluation protocol.
- Mark every extracted item as `paper fact`, `repository fact`, or
  `assumption`.
- Record contradictions and missing details instead of filling them silently.
- Define baseline metrics: standing stability, commanded walking distance,
  fall rate, forward velocity, energy/control smoothness, episode survival,
  and reproducibility across seeds.

**Gate**

- A checked-in paper-spec table exists.
- Every required training input and output has a defined shape, unit, frame,
  ordering, and source.
- A deterministic zero/random-action smoke test is specified.

### 1. Make the project foundation training-ready

**Work**

- Rename or split package metadata only when the new package boundary is
  settled; do not mix that cleanup into robot physics changes.
- Keep `uv` as the only dependency/environment workflow.
- Add a minimal test runner and targeted tests for loading, stepping, reset,
  dimensions, action limits, control timing, and deterministic seeds.
- Add a configuration mechanism for robot, scene, timestep, control rate,
  seed, and experiment output directory.
- Make headless execution a first-class path; viewer launch remains a separate
  optional command.

**Gate**

- `uv sync` and a documented smoke-test command work on macOS and Linux.
- A fresh process can load each available scene and step it without a viewer.
- Failed configuration and malformed actions produce explicit errors.

### 2. Establish the robot model inventory

**Work**

- Locate and license-check official public MJCF/URDF/USD assets for ToddlerBot
  and Berkeley Humanoid Lite.
- For each model, inventory body/joint/actuator/sensor names, degrees of
  freedom, limits, default pose, mass/inertia, actuator type, gear, damping,
  control range, and available IMU/contact signals.
- Convert models to MuJoCo only where the source project permits it, preserving
  provenance and local modifications.
- Add a model validation script that reports the inventory and catches missing
  or duplicate mappings.

**Gate**

- Each robot has a named model configuration and a validated model asset, or a
  clearly labeled proxy with a blocking issue documented.
- No policy code depends on hard-coded OP3 names.

### 3. Define and implement the robot interface contract

**Work**

- Define explicit types/configuration for:
  - normalized policy action,
  - hardware-shaped joint command,
  - observation packet,
  - joint ordering and sign conventions,
  - position/velocity/torque control mode,
  - command and observation timestamps,
  - control period and expected latency.
- Implement a per-robot adapter from normalized actions to MuJoCo actuator
  commands and from MuJoCo state/sensors to normalized observations.
- Keep the adapter independent of ROS 2 and vendor SDK imports.
- Include action clipping, scaling, filtering, hold behavior, and safety
  bounds in one testable location.

**Gate**

- Round-trip tests prove that action dimensions, ordering, signs, limits, and
  units are correct for each robot.
- The same task code can instantiate either robot through configuration only.
- A future hardware transport can consume the command contract without
  changing the policy or task API.

### 4. Build physically meaningful individual-robot scenes

**Work**

- Create a standalone scene for each robot on the common pitch.
- Validate free fall, standing pose, contacts, self-collision, joint limits,
  actuator saturation, and numerical stability.
- Implement the paper’s control frequency by an explicit relation between
  MuJoCo timestep and control substeps.
- Add a simple scripted standing and walking-probe controller before RL.
- Keep pitch, ball, goals, and opponent as reusable world components.

**Gate**

- Both scenes run for a long horizon with zero and bounded scripted actions.
- Standing does not fail due to model wiring, invalid contacts, or unstable
  timestep choices.
- The walking probe produces interpretable motion or a documented model issue.

### 5. Add actuator and sensor realism

**Work**

- Implement the simulation-side equivalent of the intended low-level command
  interface: command hold, update rate, delay, saturation, position/velocity
  limits, and actuator dynamics.
- Add configurable motor-side effects only when justified: latency,
  quantization, backlash/deadband, friction, thermal/current limits, and
  noise.
- Add sensor latency/noise/dropout models for IMU, joint state, contacts, and
  game-state signals as appropriate.
- Separate nominal and robustness profiles so baseline results remain
  reproducible.

**Gate**

- A configuration can turn each realism effect on/off independently.
- Unit tests cover delay, saturation, filtering, and timestamp behavior.
- Parameters are versioned and labeled provisional until hardware evidence
  exists.

### 6. Reconstruct task observations, rewards, and episode mechanics

**Work**

- Implement the paper’s state-based observation specification exactly where
  recoverable, including frame transforms and temporal stacking.
- Implement reward terms and termination/reset logic from the paper, with each
  term independently inspectable.
- Add a walking-only task before soccer so locomotion failures are separated
  from ball/opponent/task failures.
- Add the 1v1 world, ball interaction, goals, opponent behavior, and
  evaluation reset distributions only after locomotion is stable.
- Add diagnostic logging for reward components, falls, contacts, action
  saturation, and episode outcomes.

**Gate**

- Observation and reward shapes are stable and tested.
- A scripted or reference behavior can be replayed and diagnosed.
- Walking and soccer failures can be distinguished from environment bugs.

### 7. Implement the paper-aligned RL baseline

**Work**

- Select an existing, maintained implementation strategy for the paper’s RL
  method only after the extracted training specification is complete.
- Implement the smallest walking baseline first, with fixed seeds, checkpoint
  saving, evaluation-only mode, and resumable runs.
- Keep algorithm code separate from task, robot adapters, and world physics.
- Add experiment configuration/version capture and scalar/video diagnostics.
- Add the second robot only after the first robot’s training/evaluation loop is
  proven.

**Gate**

- The walker learns above the predefined baseline metrics across multiple
  seeds, not merely one visually plausible rollout.
- Evaluation uses frozen checkpoints and no training-time randomization leaks.
- A failed run is reproducible from its saved configuration and seed.

### 8. Generalize the shared intelligence across robots

**Work**

- Compare observation/action representations and decide which parts can be
  shared safely.
- Implement robot-specific output heads/adapters rather than forcing equal
  joint spaces.
- Decide whether a shared backbone uses normalized kinematic features,
  robot identity/configuration, or separate policies.
- Train and evaluate each robot independently before attempting transfer or
  multi-robot sharing.

**Gate**

- Each robot retains a separately measurable walking baseline.
- Any shared model is no worse than the robot-specific baseline under the
  chosen acceptance criteria, or the reason is documented.

### 9. Prepare, but do not implement, hardware integration

**Blocked until hardware is acquired**

- Verify official motor API, firmware, transport, ROS 2 distribution/packages,
  safety controller, calibration process, and timing for each platform.
- Implement and test the hardware adapter against the exact command contract.
- Measure latency, limits, actuator response, and sensor characteristics.
- Replay recorded hardware packets through the simulator and replay simulated
  commands through a hardware-in-the-loop test only after safety review.

**Gate**

- No physical motor command is sent until platform-specific limits and an
  emergency-stop path are verified.

## Required outputs of first iteration

- A paper/repository/assumption specification table.
- Validated per-robot model inventory and scene configuration.
- Robot-independent task API and robot-specific simulation adapters.
- Headless deterministic smoke tests and viewer commands.
- Walking task with diagnostics and reproducible experiment configuration.
- Paper-aligned RL baseline only after the preceding gates pass.
- A short experiment report containing metrics, seeds, known assumptions, and
  unresolved blockers.

## Current blockers and unknowns

- ToddlerBot and Berkeley Humanoid Lite are not yet available for measurement.
- Final motor APIs, low-level control modes, firmware behavior, and ROS 2
  interfaces are therefore unverified.
- Public model assets are installed locally (both MIT-licensed) but their
  versions are not yet pinned in this repository.
- The repository contains no RL implementation; that is deliberate at this
  stage.

## Execution rule

Implement one waterfall stage at a time. Do not proceed past a gate with
silently guessed robot physics or an untested interface. At each stage, add
the smallest validating test or executable probe before moving to the next
stage. This file is the execution checklist; update checkboxes and the
assumption/blocker sections as evidence changes.

## Status

- [x] 0. Freeze the evidence and acceptance criteria (`haarnoja_spec.md`)
- [x] 1. Make the project foundation training-ready (uv, tests, ruff, mypy;
  asset pinning still open)
- [~] 2. Establish the robot model inventory (official models load for both
  robots; ToddlerBot variant and asset versions unconfirmed)
- [~] 3. Define and implement the robot interface contract (actions and
  observations documented in `soccer_env.py`; no latency, timestamps, or
  hardware-shaped command type yet)
- [~] 4. Build physically meaningful individual-robot scenes (one configurable
  `SoccerEnv`; standing, random-action and unpowered checks pass; no walking
  probe)
- [ ] 5. Add actuator and sensor realism
- [ ] 6. Reconstruct task observations, rewards, and episode mechanics
  (state observations exist; no rewards or episode logic)
- [ ] 7. Implement the paper-aligned RL baseline
- [ ] 8. Generalize the shared intelligence across robots
- [ ] 9. Prepare hardware integration after acquisition
