"""Run the soccer environment without creating a graphics context."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .baseline_controllers import CONTROLLERS, Controller
from .soccer_env import ROBOTS, Placement, SoccerConfig, SoccerEnv
from .toddlerbot_policy import PolicyController, add_policy_arguments, policy_config


def run(
    robots: list[str],
    controller: str,
    steps: int,
    seed: int,
    output: Path | None,
    policy: Path | None = None,
    command: Sequence[float] = (0.0, 0.0, 0.0),
) -> None:
    if steps < 0:
        raise ValueError("steps must be non-negative")
    placements = [Placement.parse(text) for text in robots]
    env = SoccerEnv(policy_config(placements) if policy else SoccerConfig(placements))
    advance: Controller = PolicyController(policy, command) if policy else CONTROLLERS[controller]
    if policy:
        controller = f"policy {policy.name}"
    rng = np.random.default_rng(seed)
    qpos = np.empty((steps + 1, env.model.nq))
    qpos[0] = env.data.qpos
    for index in range(1, steps + 1):
        advance(env, rng)
        qpos[index] = env.data.qpos

    print(
        f"completed {steps} steps: control_dt={env.control_dt:.4f}s, "
        f"simulated_time={env.data.time:.3f}s"
    )
    for name, player in env.players.items():
        x, y = env.data.qpos[player.root_qpos : player.root_qpos + 2]
        print(f"  {name}: upright={env.upright(name):.3f} x={x:.2f} y={y:.2f}")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            qpos=qpos,
            robots=np.array(robots),
            controller=np.array(controller),
            control_dt=np.array(env.control_dt),
            seed=np.array(seed),
        )
        print(f"saved trajectory: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "robots",
        nargs="*",
        default=["toddlerbot"],
        metavar="NAME[@X,Y[,YAW_DEG]]",
        help=f"robots to place; NAME is one of {sorted(ROBOTS)}",
    )
    parser.add_argument("--controller", choices=sorted(CONTROLLERS), default="stand")
    add_policy_arguments(parser)
    parser.add_argument("--steps", type=int, default=400, help="control steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(
        args.robots,
        args.controller,
        args.steps,
        args.seed,
        args.output,
        args.policy,
        args.command,
    )


if __name__ == "__main__":
    main()
