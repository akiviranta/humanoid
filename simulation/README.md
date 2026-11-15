# Soccer simulation

`SoccerEnv` (`soccer_env.py`) is the one environment: a pitch, a ball, and any
number of robots, configured through `SoccerConfig`. It is intentionally a
small plain Python class, not a Gym environment, and has no rewards or episode
logic. The OP3 from the paper is one of the available robots, not a separate
environment.

```python
from simulation.soccer_env import Placement, SoccerConfig, SoccerEnv

env = SoccerEnv(
    SoccerConfig([Placement("toddlerbot", -0.8, 0.0), Placement("toddlerbot", 0.8, 0.0, 180.0)])
)
env.step()  # everyone holds the standing pose
env.step({"toddlerbot_0": joint_targets})  # radians, in env.players[...].joint_names order
observation = env.observation("toddlerbot_0")
```

Timing, action semantics, and observation fields with their shapes and frames
are documented in the `soccer_env.py` module and `SoccerEnv.observation`
docstrings. By default the physics step is `0.001 s` with 25 steps per control
step, giving the paper's 40 Hz, and targets are filtered as
`u = 0.8 * u_previous + 0.2 * action`.

## Viewer

```sh
./run_viewer.sh
./run_viewer.sh toddlerbot@-1,0 toddlerbot@1,0.5,180 berkeley_humanoid_lite@0,-1,90
./run_viewer.sh op3 --controller random
./run_viewer.sh --empty
```

Each robot is `NAME[@X,Y[,YAW_DEG]]`, with `NAME` one of `toddlerbot`,
`berkeley_humanoid_lite`, `op3`. Positions are metres in the pitch frame:
origin at the centre spot, +x towards the right goal, +y across the width.
Yaw 0 faces +x. Up to 30 robots can be placed. Press `R` to reset; double-click
a body and Ctrl+right-drag to push it.

On macOS, MuJoCo's viewer must run under `mjpython`; `run_viewer.sh` does that
and supplies the directory containing `libpython` for the uv-installed Python.

Controllers (`baseline_controllers.py`):

- `stand` (default) holds each robot's standing pose.
- `random` sends uniform random joint targets around the standing pose.
- `passive` switches the actuators off, so the robots collapse.

## Headless runs and tests

```sh
uv run python -m simulation.headless toddlerbot@-1,0 toddlerbot@1,0,180 --steps 400 --output results/rollout.npz
./run_viewer.sh --trajectory results/rollout.npz
```

Checks to run after every change:

```sh
uv run python -m unittest discover -s tests -v
uv run ruff check simulation tests
uv run ruff format --check simulation tests
uv run mypy
```

The headless runner creates no graphics context. The saved `.npz` holds the
`qpos` trajectory and the robot placements, which is what the viewer replays.

## Pitch and ball

`pitch.py` builds the world from a `PitchConfig`. Paper facts are the 5 m by
4 m pitch and the 0.8 m goal openings. Everything else is an assumption listed
in the `PitchConfig` docstring: goal height and depth, penalty-area size, the
0.6 m flat margin between the lines and the ramps, the ramp profile, and the
ball. The ramps are sized so a 3 m/s ball cannot leave; they are 0.65 m tall
at OP3 scale, which is much taller than the paper's foam ramps look.

The pitch and ball scale with the robot: all lengths by standing height
relative to the OP3, ball mass as 1.5 % of robot mass. With several robots the
tallest one sets the scale; pass `SoccerConfig(pitch=...)` to override.

| Robot | Height | Mass | Pitch | Ball radius | Ball mass |
| --- | ---: | ---: | --- | ---: | ---: |
| `op3` | 0.52 m | 3.1 kg | 5.0 m x 4.0 m | 0.066 m | 0.047 kg |
| `toddlerbot` | 0.55 m | 3.5 kg | 5.3 m x 4.3 m | 0.070 m | 0.052 kg |
| `berkeley_humanoid_lite` | 0.82 m | 16.3 kg | 7.9 m x 6.3 m | 0.104 m | 0.245 kg |

Heights and masses are measured on the models (`Robot.standing_size`).

## Robots and low-level control

Robots start in a standing pose with their feet touching the ground. A
position loop tracks the filtered joint targets every physics step:

- ToddlerBot and Berkeley Humanoid Lite have torque motors, driven by
  `torque = kp * (target - q) - kd * qdot`, clipped to a per-joint limit.
- The OP3 uses the position actuators of its MuJoCo Menagerie model.

Poses and gains are in `robots/`, with their sources. Two are not upstream
values: Berkeley Humanoid Lite uses a leg `kp` of 80 instead of 20 and an
ankle pitch of -0.2 rad instead of -0.3, because upstream stands with a
learned policy and its defaults fall over under a plain pose hold. ToddlerBot
uses upstream's simple position-gain model rather than its Dynamixel
torque-speed model, and has no IMU in its model, so one is assumed at the
torso origin.

## Robot model inventory

Print the joints and actuators of an installed robot model with:

```sh
uv run python -m simulation.inspect_robot toddlerbot
uv run python -m simulation.inspect_robot berkeley_humanoid_lite --model path/to/variant.xml
```

Models are loaded from upstream checkouts under `assets/` and
`mujoco_menagerie/`, which are not part of this repository. A missing model is
an explicit error; no proxy is substituted. The Berkeley checkout has a
mesh-path mismatch in its MJCF, which `BerkeleyHumanoidLite.load_spec` repairs
in memory without modifying the checkout.

The checkouts are not pinned yet. The code was last tested against these
upstream commits; avoid pulling inside the checkouts without re-running the
tests:

| Checkout | Upstream | Commit |
| --- | --- | --- |
| `assets/toddlerbot` | `github.com/hshi74/toddlerbot` | `e337f3b` |
| `assets/berkeley_humanoid_lite` | `github.com/HybridRobotics/Berkeley-Humanoid-Lite` | `984741a` (assets submodule `fc90fed`) |
| `mujoco_menagerie` | `github.com/google-deepmind/mujoco_menagerie` | `c1a4eeb` |
