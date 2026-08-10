"""Open the scene and drive it with a gentle random policy."""

import time

import mujoco
import mujoco.viewer
import numpy as np

from .op3_soccer import OP3SoccerEnv


def main() -> None:
    env = OP3SoccerEnv(seed=0)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            env.step(np.zeros(env.action_size))
            viewer.sync()
            time.sleep(env.dt)


if __name__ == "__main__":
    main()
