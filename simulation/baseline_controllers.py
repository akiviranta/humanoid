"""Scripted, non-learned ways to drive every robot in a ``SoccerEnv``.

Each controller advances the environment by one control step.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .soccer_env import SoccerEnv

Controller = Callable[[SoccerEnv, np.random.Generator], None]

RANDOM_AMPLITUDE = 0.3  # rad, around the standing pose


def stand(env: SoccerEnv, rng: np.random.Generator) -> None:
    """Hold the standing pose with the low-level position loop."""
    env.step()


def random_targets(env: SoccerEnv, rng: np.random.Generator) -> None:
    """Uniform random joint targets around the standing pose; robots fall."""
    env.step(
        {
            name: player.standing_targets
            + rng.uniform(-RANDOM_AMPLITUDE, RANDOM_AMPLITUDE, len(player.joint_names))
            for name, player in env.players.items()
        }
    )


def passive(env: SoccerEnv, rng: np.random.Generator) -> None:
    """Actuators off: robots collapse under gravity."""
    env.step(powered=False)


CONTROLLERS: dict[str, Controller] = {
    "stand": stand,
    "random": random_targets,
    "passive": passive,
}
