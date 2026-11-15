# Haarnoja et al. 2023 implementation specification

Source: [Haarnoja et al. 2023](../papers/Haarnoja2023arxiv_learning_agile_soccer_skills_for_a_bipedal_robot_with_reinforcement_learning.pdf).

This is an evidence table for the first implementation iteration. Page
numbers refer to the PDF page numbers printed in the paper. `Paper fact` means
the paper states it directly. `Repository fact` means it is already present in
this repository. `Assumption` means it is a deliberate implementation choice
that still needs validation.

## Environment and control

| Item | Specification | Evidence | Status |
| --- | --- | --- | --- |
| Physics engine | MuJoCo, based on DeepMind Control Suite | Paper p. 3 | Paper fact |
| Pitch | 5 m long by 4 m wide | Paper p. 3 | Paper fact |
| Goal openings | 0.8 m each | Paper p. 3 | Paper fact |
| Boundary | Ramps keep the ball in bounds; real pitch uses rubber floor tiles | Paper pp. 3-4 | Paper fact |
| Action dimension | 20-dimensional joint-position set points | Paper p. 3 | Paper fact for OP3 |
| Action limits | Manually selected per-joint limits; zero is the T-pose | Paper pp. 3, 31 | Paper fact for OP3 |
| Control rate | 40 Hz | Paper p. 3 | Paper fact |
| Action filter | `u_t = 0.8 * u_(t-1) + 0.2 * a_t` | Paper p. 3 | Paper fact |
| Low-level control | Filtered targets feed PID controllers; torque in simulation, voltage on hardware | Paper p. 3 | Paper fact |
| Soccer episode | Ends on a goal or after 50 seconds | Paper p. 3 | Paper fact |
| Reset | Ball and opponent location/orientation randomized; players start standing | Paper p. 3 and p. 7 | Paper fact |
| Physics timestep | Not specified in the paper | Paper | Unresolved |
| Substeps per action | Not specified in the paper | Paper | Unresolved |

The current repository uses a `0.001 s` MuJoCo timestep and 25 physics
substeps per action, which gives 40 Hz. This is a `Repository fact`, not a
paper fact, and is configurable through `SoccerConfig`.

## Observations

The policy receives proprioception and game state. Proprioception and agent
velocity are stacked over the five most recent timesteps. Game-state positions
and velocities are planar two-dimensional vectors in the agent frame.

| Field | Shape | Units/frame | Evidence | Status |
| --- | ---: | --- | --- | --- |
| Joint positions | `5 * 20` | radians, robot joint order | Paper p. 4 | Paper fact for OP3 |
| Linear acceleration | `5 * 3` | IMU frame | Paper p. 4 | Paper fact |
| Angular velocity | `5 * 3` | roll/pitch/yaw IMU channels | Paper p. 4 | Paper fact |
| Gravity direction | `5 * 3` | robot frame | Paper p. 4 | Paper fact |
| Previous action/filter state | `5 * 20` | policy action units | Paper p. 4 | Paper fact |
| Ball position | `2` | planar agent frame, metres | Paper p. 4 | Paper fact |
| Ball velocity | `2` | planar agent frame, metres/second | Paper p. 4 | Paper fact |
| Opponent position | `2` | planar agent frame, metres | Paper p. 4 | Paper fact |
| Opponent velocity | `2` | planar agent frame, metres/second | Paper p. 4 | Paper fact |
| Goal position | `2` | planar agent frame, metres | Paper p. 4 | Paper fact |
| Opponent-goal position | `2` | planar agent frame, metres | Paper p. 4 | Paper fact |
| Agent velocity | `5 * 2` | planar agent frame, metres/second | Paper p. 4 | Paper fact |

The paper says velocities are obtained by finite differentiation from
positions. The precise differentiation window, filtering, missing-data
behavior, and observation timestamp alignment are not specified.

## Training stages

| Stage | Behavior and termination | Reward/regularization | Evidence | Status |
| --- | --- | --- | --- | --- |
| Get-up teacher | Additional task observation; ground-start task | Target-pose reward | Paper pp. 5-7 | Paper fact, details incomplete |
| Soccer teacher | Scores against an untrained opponent; ends on fall, out of bounds, penalty area, or opponent score | Scoring, velocity-to-ball, velocity, interference, upright, knee-torque terms | Paper pp. 5-7, 11 | Paper fact |
| 1v1 policy | Plays against increasingly strong previous policies | Teacher regularization, self-play, soccer rewards, sim-to-real terms | Paper pp. 5-10 | Paper fact |
| Self-play | Opponents sampled from previous policy snapshots; critic conditioned on opponent ID | Automatic curriculum | Paper p. 10 | Paper fact |

The reward table on paper p. 7 gives these weights:

| Component | Soccer teacher | Get-up teacher | 1v1 policy |
| --- | ---: | ---: | ---: |
| Scoring | 1000 | — | 1000 |
| Conceding | 0 | — | 1000 |
| Velocity to ball | 0.05 | — | 0.05 |
| Velocity | 0.1 | — | 0.1 |
| Interference | 1 | — | 1 |
| Termination | — | — | 0.5 |
| Upright | 0.015 | — | 0.02 |
| Joint torque | 0.01 | — | 0.01 |
| Target pose | — | 1 | — |

The exact mathematical definitions should be transcribed into code tests
before training. In particular, the paper describes termination and upright
thresholds, but not every geometric implementation detail.

## Sim-to-real measures reported by the paper

| Measure | Value/configuration | Evidence | Status |
| --- | --- | --- | --- |
| Actuator model | Position control with damping, armature, friction, max torque, and proportional gain | Paper p. 10 | Paper fact for OP3 |
| Identified actuator values | Damping `1.084 Nm/(rad/s)`, armature `0.045 kg m²`, friction `0.03`, max torque `4.1 Nm`, proportional gain `21.1 N/rad` | Paper p. 10 | Paper fact for OP3 |
| Floor friction randomization | `0.5` to `1.0` | Paper p. 10 | Paper fact for OP3 |
| Joint offset randomization | ±2.9 degrees | Paper p. 10 | Paper fact for OP3 |
| IMU orientation randomization | Up to 2 degrees | Paper p. 10 | Paper fact for OP3 |
| IMU position randomization | Up to 5 mm | Paper p. 10 | Paper fact for OP3 |
| Random torso mass | Up to 0.5 kg, random location | Paper p. 10 | Paper fact for OP3 |
| Observation delay | 10 ms to 50 ms | Paper p. 10 | Paper fact for OP3 |
| External perturbation | 5 Nm to 15 Nm, 0.05 s to 0.15 s, every 1 s to 3 s | Paper pp. 10-11 | Paper fact for OP3 |
| Torque regularization | Penalize knee torque peaks above 5 Nm | Paper p. 11 | Paper fact for OP3 |
| Upright regularization | Tilt thresholds at 0.2 and 0.4 radians | Paper p. 11 | Paper fact |

These values must not be copied into ToddlerBot or Berkeley Humanoid Lite
without a robot-specific model and actuator inventory. They are useful
initial robustness-profile defaults only.

## RL algorithm and reported hyperparameters

The paper uses Distributional MPO (DMPO): 5-step distributional Q-learning
with a categorical critic, MPO policy improvement, and a Gaussian policy.

| Item | Value |
| --- | --- |
| Critic hidden layers | `(400, 400, 400, 300)` |
| Critic support | `[-150, 150]` |
| Critic atoms | `51` |
| Return horizon | `5` steps |
| Discount | `0.99` |
| Actor hidden layers | `(256, 256, 128)` |
| Minimum policy variance | `0.001` |
| Hidden activation | ELU |
| First-layer normalization | Layer norm, then tanh |
| Actions sampled per state | `20` |
| MPO epsilon | `0.1` |
| Mean KL constraint | `0.0025` |
| Covariance KL constraint | `1e-6` |
| Dual-variable learning rate | `1e-2` |
| Network learning rate | `1e-4` |
| Batch size | `256` |
| Trajectory segment length | `48` |
| Replay buffer | `1e6` |
| Actor target update period | `25` |
| Critic target update period | `100` |

Source: paper pp. 31-33. The paper does not provide enough implementation
detail to guarantee bit-for-bit reproduction, so the first implementation
must include algorithm-level tests and small-scale overfit tests.

## Acceptance criteria for stage 0

- The required observation fields and dimensions are captured above.
- Action filtering, 40 Hz control, and 5-step history are identified.
- Reward/training stages and DMPO hyperparameters are recorded.
- Paper facts are separated from repository facts and assumptions.
- Robot-specific values are explicitly marked as OP3-only until new model
  inventories exist.

## Unresolved items

- Exact MuJoCo timestep and substep count used by the original environment.
- Exact target-pose task observation and reset distribution.
- Exact episode geometry for the penalty area and out-of-bounds checks.
- Exact finite-difference and observation-delay implementation.
- Full DMPO update equations and numerical safeguards needed for a stable
  implementation.
- Whether the public ToddlerBot and Berkeley Humanoid Lite model assets expose
  equivalent observations or position-control semantics.
