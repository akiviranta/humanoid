# AGENTS.md

## Project

This project reconstructs a MuJoCo-based soccer simulation for eventual
zero-shot transfer to physical humanoid robots. The long-term demonstration
is a 1v1 football match between two robots, first in simulation and later on
hardware.

The supported robot targets are:

- **ToddlerBot**, an open-source small humanoid platform.
- **Berkeley Humanoid Lite**, an open-source Berkeley humanoid platform.

The reference is Haarnoja et al. 2023, *Learning Agile Soccer Skills for a
Bipedal Robot with Deep Reinforcement Learning* (arXiv:2304.13653), which used
the Robotis OP3. The OP3 is available as a third robot in the same environment
for comparison with the paper; it is not a deployment target. Do not treat
OP3-specific assumptions as requirements for either target robot.

There is exactly one environment, `simulation/soccer_env.py`, configured by
robot placements and a pitch configuration. Do not add a second environment
class for a new robot or task variant; extend the configuration instead.

## Current phase

**Second waterfall: learned locomotion for ToddlerBot.** The plan and its
gates are in `waterfall/second_iteration.md`; the first waterfall (the
simulation environment) is in `waterfall/first_iteration.md`. One waterfall
is one full feature set, followed by a review before the next one starts.

In scope now: running and training get-up and velocity-commanded walking
policies for ToddlerBot, evaluating them in `SoccerEnv`, and producing videos
from saved checkpoints. Training never renders; visualisation is a separate
step that loads a checkpoint.

Training builds on ToddlerBot's upstream stack (MJX and PPO in the
`hshi74/toddlerbot` repository) rather than a reimplementation. Upstream runs
in its own environment with its own pinned dependencies; this repository
consumes its exported policies. Do not copy upstream training code into this
repository or add its dependencies here without an explicit decision.

Soccer tasks, self-play, and anything on the pitch beyond evaluating
locomotion policies belong to the third waterfall. Hardware integration,
motor drivers, and ROS 2 deployment are deferred until the corresponding
physical platform is acquired. Berkeley Humanoid Lite stays loadable and
tested but gets no training work in this waterfall.

The simulation should be easy to run through `uv`, with a small smoke test
and a graphical viewer command documented for each supported scene.

## Author's intent

The author wants to learn MuJoCo, MJCF, robot modeling, and deployment
interfaces hands-on rather than receive a wholesale generated implementation.

- Prefer small, reviewable increments over large generated diffs.
- Explain why a structure or abstraction is needed.
- Surface ambiguous paper, hardware, or SDK details and label judgment calls.
- Validate behavior in simulation before adding deployment plumbing.
- Do not silently substitute a proxy robot, actuator, sensor, or transport for
  the real target. Name the approximation and record what must be verified.

## Stack and workflow

- Manage Python and dependencies with **uv** (`uv add`, `uv sync`, `uv run`);
  do not use pip or conda directly.
- Use native `mujoco` and MJCF as the primary simulation/API layer.
- Keep the simulation as a plain Python interface for now. Do not introduce
  Gym/Gymnasium solely to make an environment look familiar.
- Preserve macOS (Apple Silicon) and Linux compatibility for everything in
  this repository: simulation, policy inference, evaluation, and video. Only
  training needs an NVIDIA GPU, and it runs in the upstream environment, so
  this repository takes no CUDA-only dependencies.
- Keep GUI launch details and platform-specific workarounds in the relevant
  README or run script, not hidden in library code.
- Write typed Python. After each change run the tests, `ruff check`,
  `ruff format --check`, and `mypy` (strict); the commands are in
  `simulation/README.md`. MuJoCo ships no type information, so its objects
  are untyped at that boundary.

## Architecture

Separate the project into layers so one policy backbone can eventually serve
both robots without pretending their bodies are interchangeable:

1. **Task and world**: pitch, goals, ball, opponent, state observations, and
   episode mechanics.
2. **Robot model**: one MJCF/model configuration per robot platform.
3. **Robot interface**: normalized observations, action limits, timing, and
   actuator/sensor mappings.
4. **Intelligence**: shared policy/backbone where practical, with a
   robot-specific action head or output adapter when joint count, ordering,
   limits, gear ratios, or motor behavior differ.
5. **Deployment**: hardware transport and safety/control-rate integration.

The normalized interface must not hide important morphology differences.
Document coordinate conventions, joint ordering, units, limits, control mode,
latency, and any action rescaling at the boundary. Prefer explicit
configuration and typed mappings over positional assumptions spread through
the code.

Do not couple the policy or simulation core directly to ROS 2 message types.
Use an adapter boundary so simulation runs without ROS 2. Do not add
hardware-transport code or select a motor API based only on assumptions while
the robots are unavailable; capture those as future integration points instead.

## Robot models and hardware assumptions

Use the official or project-approved model/assets for ToddlerBot and Berkeley
Humanoid Lite when available. Do not hand-build a replacement model merely to
avoid integrating the real asset. If an asset is unavailable, use a clearly
labeled proxy only as a temporary simulation milestone.

Do not assume that both robots expose identical motors, joint layouts,
firmware, control modes, or timing. Confirm each platform against its current
official repository and hardware documentation before implementing deployment.

ROS 2 is the intended integration direction for motor communication, but it is
not yet a project fact for both platforms. Verify the supported ROS 2
distribution, packages, message/API contract, low-level transport, and safety
path separately for ToddlerBot and Berkeley Humanoid Lite. Keep ROS 2 out of
the simulation dependency set unless it becomes necessary for an explicitly
requested integration test.

## Initial simulation contract

The first environment contract remains state-based and steppable:

- The control frequency must be explicit and derived from the MuJoCo physics
  timestep and substep count.
- Actions must have documented units, ordering, limits, and filtering.
- Observations must have documented frame conventions and shapes.
- A scene must load, advance for multiple steps, and be viewable with random
  or scripted actions.
- Provisional geometry and physical parameters must be recorded as
  assumptions and revisited when robot or hardware data becomes available.

The OP3 paper provides useful initial soccer reference values, not universal
robot requirements: a 5 m x 4 m pitch, 0.8 m goal openings, boundary ramps,
and 40 Hz control with `u_t = 0.8 * u_{t-1} + 0.2 * a_t`. The pitch and ball
are scaled to the robot's size, and the ramps are made tall enough to keep the
ball in play. Reuse the paper's values only where they make physical and
architectural sense for the new targets.

## Explicitly out of scope until requested

- Soccer rewards, 1v1 tasks, self-play, and teacher distillation (third
  waterfall).
- A reimplementation of PPO, MPO/DMPO, or a batched simulator in this
  repository.
- Vision-based observations or NeRF rendering.
- Gym/Gymnasium wrappers around `SoccerEnv`.
- ROS 2 package generation, launch files, hardware motor commands, or driver
  work before the corresponding physical robot is acquired and its official
  interface and safety requirements can be verified.

## Open questions to resolve explicitly

- Official MJCF/URDF assets and licensing/integration method for both robots.
- Exact joint list, ordering, limits, actuator types, and control modes for
  each platform.
- Whether a shared policy input/output representation is practical, and where
  robot-specific adapters belong.
- Supported ROS 2 distributions and the actual motor communication path for
  each robot.
- Simulation timestep, control frequency, latency, and safety behavior for
  eventual hardware deployment.
- Pitch boundary geometry and ball physical parameters.
