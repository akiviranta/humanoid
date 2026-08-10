# AGENTS.md

## Project

Replicating the **simulation environment** from Haarnoja et al. 2023,
*"Learning Agile Soccer Skills for a Bipedal Robot with Deep Reinforcement
Learning"* (arXiv:2304.13653), ahead of physical OP3 hardware arriving.
The paper trains a Robotis OP3 humanoid to play 1v1 soccer via a two-stage
RL pipeline (DMPO), then transfers zero-shot to real robots. The paper does
not release code — there is no upstream repo to clone or diff against.
Everything here is a from-scratch reconstruction from the paper's text.

## Current phase

**Simulation environment only.** No RL algorithm, no reward functions, no
training loop, no self-play, no domain randomization yet. The goal right
now is a correct, steppable MuJoCo environment that can be driven with
random or scripted actions and visually sanity-checked in the viewer.

Do not add RL training code, gymnasium wrappers, or DMPO/MPO implementation
work unless explicitly asked — that is a deliberately separate, later phase.

## Author's intent for this phase

The person working on this wants to learn MuJoCo and MJCF hands-on rather
than have an agent generate the environment wholesale. Prefer:
- Explaining *why* something is structured a certain way over just producing
  a finished file.
- Small, reviewable increments over large generated diffs.
- Flagging where the paper's spec is ambiguous and a judgment call was made,
  rather than silently picking a default.

## Stack

- Python, managed with **uv** (`uv add`, `uv sync`, `pyproject.toml`) —
  not pip/conda directly.
- `mujoco` (native Python bindings) as the primary physics/API layer.
  `dm_control` is intentionally **not** used yet — the paper's own env is
  dm_control-based, but staying in plain MuJoCo + MJCF while learning makes
  it clearer what dm_control abstracts away later.
- No gymnasium/gym API wrapper yet — keep the environment interface as a
  plain Python class for now.
- Must run on both **macOS (Apple Silicon)** and **Linux with an Nvidia
  GPU**. At this phase nothing is GPU-bound (MuJoCo stepping is CPU-only),
  so avoid introducing CUDA-only dependencies.

## Robot model

Uses the Robotis OP3 MJCF from `google-deepmind/mujoco_menagerie`
(`robotis_op3/`), cloned locally (currently gitignored — may become a
submodule later). Do not hand-build the robot model from scratch; wire the
existing MJCF into the custom pitch scene via MJCF's `<include>` mechanism.

## Paper spec to follow (arXiv:2304.13653)

- **Pitch**: 5m x 4m, two goals with 0.8m opening width, bordered by ramps
  to keep the ball in bounds (Section 2.1, Figure 1). Exact ramp geometry
  isn't given in the paper — treat as a documented assumption.
- **Control**: agent acts at 40 Hz. Actions pass through an exponential
  filter before being applied: `u_t = 0.8 * u_{t-1} + 0.2 * a_t`, where
  `a_t` is the raw policy output and `u_t` drives the position-controlled
  joints (Section 2.1).
- **Joint limits**: Appendix A.1, Table 4 — per-joint min/max in radians,
  T-pose as the zero reference.
- **Observations**: Table 1 — proprioception (joint positions, IMU linear
  acceleration, angular velocity, gravity direction, previous action; last
  5 timesteps stacked) plus game state (ball/opponent/goal positions and
  velocities in the agent's egocentric frame).
- **Action space**: 20-dimensional, one per actuated OP3 joint.

## Explicitly out of scope for now

- Reward functions, episode termination logic (Table 2, Section 3.2).
- DMPO / MPO, distributional critic, any RL training loop.
- Self-play, teacher policy distillation (Section 3.2.2).
- Domain randomization, sim-to-real transfer techniques (Section 3.3).
- Vision-based observations / NeRF rendering (Section 6.3) — state-based
  observations only, as in the paper's main results.

## Working notes / open questions

- Ramp geometry: not specified in the paper, using a reasonable low-angle
  approximation.
- Ball physical properties (mass, friction): not specified, using
  reasonable size-5-ball-like defaults pending better data.
- Exact substep count needed to hit 40 Hz control given MuJoCo's internal
  timestep: to be determined and documented once decided.