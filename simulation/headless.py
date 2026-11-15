"""Run the soccer environment without creating a graphics context."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .baseline_controllers import CONTROLLERS
from .soccer_env import ROBOTS, Placement, SoccerConfig, SoccerEnv


def run(robots: list[str], controller: str, steps: int, seed: int, output: Path | None) -> None:
    if steps < 0:
        raise ValueError("steps must be non-negative")
    env = SoccerEnv(SoccerConfig([Placement.parse(text) for text in robots]))
    rng = np.random.default_rng(seed)
    qpos = np.empty((steps + 1, env.model.nq))
    qpos[0] = env.data.qpos
    for index in range(1, steps + 1):
        CONTROLLERS[controller](env, rng)
        qpos[index] = env.data.qpos

    print(
        f"completed {steps} steps: control_dt={env.control_dt:.4f}s, "
        f"simulated_time={steps * env.control_dt:.3f}s"
    )
    for name in env.players:
        print(f"  {name}: upright={env.upright(name):.3f}")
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
    parser.add_argument("--steps", type=int, default=400, help="control steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.robots, args.controller, args.steps, args.seed, args.output)


if __name__ == "__main__":
    main()
