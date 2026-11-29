"""View the soccer environment live, or replay a saved headless trajectory.

Examples:

    ./run_viewer.sh
    ./run_viewer.sh toddlerbot@-1,0 toddlerbot@1,0.5,180
    ./run_viewer.sh berkeley_humanoid_lite op3@1,1,90 --controller passive
    ./run_viewer.sh --empty
    ./run_viewer.sh --trajectory results/rollout.npz
    ./run_viewer.sh toddlerbot@-1,0 --policy assets/toddlerbot/ckpts/WALK --command 0.05 0 0
    ./run_viewer.sh toddlerbot@-1,0 --policy assets/toddlerbot/ckpts/GET_UP

Each robot is ``NAME[@X,Y[,YAW_DEG]]`` in pitch-frame metres: the origin is
the centre spot, +x points at the right goal, and yaw 0 faces +x. The pitch
and ball are scaled to the tallest robot placed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from .baseline_controllers import CONTROLLERS, Controller
from .soccer_env import ROBOTS, Placement, SoccerConfig, SoccerEnv
from .toddlerbot_policy import PolicyController, add_policy_arguments, policy_config

# Live walking command for --policy: GLFW key code -> (command index, change).
# Up/down: forward, left/right: turn, comma/period: sideways, slash: stop.
COMMAND_KEYS = {
    265: (0, 0.025),
    264: (0, -0.025),
    263: (2, 0.25),
    262: (2, -0.25),
    ord(","): (1, 0.025),
    ord("."): (1, -0.025),
    ord("/"): (0, 0.0),
}
COMMAND_LIMITS = (0.1, 0.05, 1.0)  # the ranges the pretrained walk was trained on

DEFAULT_ROBOTS = ("toddlerbot@-0.8,0,0", "toddlerbot@0.8,0,180")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "robots",
        nargs="*",
        default=DEFAULT_ROBOTS,
        metavar="NAME[@X,Y[,YAW_DEG]]",
        help=f"robots to place; NAME is one of {sorted(ROBOTS)}",
    )
    parser.add_argument("--controller", choices=sorted(CONTROLLERS), default="stand")
    add_policy_arguments(parser)
    parser.add_argument("--empty", action="store_true", help="show the pitch without robots")
    parser.add_argument(
        "--trajectory", type=Path, help="replay a file saved by simulation.headless"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    trajectory = None
    robots = [] if args.empty else list(args.robots)
    if args.trajectory:
        saved = np.load(args.trajectory)
        trajectory, robots = saved["qpos"], [str(text) for text in saved["robots"]]
    try:
        placements = [Placement.parse(text) for text in robots]
        env = SoccerEnv(policy_config(placements) if args.policy else SoccerConfig(placements))
    except ValueError as error:
        parser.error(str(error))
    # A replay plays at the rate it was recorded at.
    frame_dt = float(saved["control_dt"]) if args.trajectory else env.control_dt
    if trajectory is not None and trajectory.shape[1:] != (env.model.nq,):
        parser.error(f"trajectory does not match this scene (expected {env.model.nq} positions)")

    command = list(args.command)

    def make_controller() -> Controller:
        # A policy keeps state between steps, so each episode gets a new one.
        if args.policy:
            return PolicyController(args.policy, command)
        return CONTROLLERS[args.controller]

    controller = make_controller()
    rng = np.random.default_rng(args.seed)

    # The viewer's own Backspace reset returns to the model's zero pose, not
    # the standing pose, so R is bound to the environment reset instead. Key
    # callbacks run on the viewer thread; only set a flag there.
    reset_requested = False

    def on_key(key: int) -> None:
        nonlocal reset_requested
        if key == ord("R"):
            reset_requested = True
        elif args.policy and key in COMMAND_KEYS:
            index, change = COMMAND_KEYS[key]
            limit = COMMAND_LIMITS[index]
            if change == 0:
                command[:] = [0.0, 0.0, 0.0]
            else:
                command[index] = float(np.clip(command[index] + change, -limit, limit))
            print(
                f"command: forward {command[0]:+.3f}  lateral {command[1]:+.3f}  "
                f"turn {command[2]:+.2f}",
                flush=True,
            )

    print("R: reset.  Double-click a body, then Ctrl+right-drag to push it.", flush=True)
    if args.policy:
        print(
            "Walking command: arrows forward/back and turn, comma/period sideways, slash stops.",
            flush=True,
        )
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        index = 0
        while viewer.is_running():
            frame_start = time.perf_counter()
            if reset_requested:
                env.reset()
                controller = make_controller()
                reset_requested, index = False, 0
            if trajectory is None:
                if isinstance(controller, PolicyController):
                    controller.command = tuple(command)
                controller(env, rng)
            else:
                env.data.qpos[:] = trajectory[index]
                mujoco.mj_forward(env.model, env.data)
                index = (index + 1) % len(trajectory)
            viewer.sync()
            time.sleep(max(0.0, frame_dt - (time.perf_counter() - frame_start)))


if __name__ == "__main__":
    main()
