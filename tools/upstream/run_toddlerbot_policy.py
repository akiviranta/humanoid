"""Run a ToddlerBot upstream policy in upstream's own simulator, bounded.

This script runs in UPSTREAM's environment, not this repository's. It exists
because upstream's ``run_policy.py`` never stops in simulation and its
``--init_from_ref`` flag silently does nothing for the get-up policy.

From ``assets/toddlerbot``, with upstream's environment at ``.venv`` and the
checkpoints unpacked under ``ckpts/``:

    WANDB_MODE=disabled .venv/bin/python ../../tools/upstream/run_toddlerbot_policy.py \
        1100 /tmp/walk.npz --robot toddlerbot_2xc --sim mujoco --vis render \
        --policy walk --path toddlerbot_2xc_walk_rsl_20251226_114612 \
        --command "0 0 0 0 0 0.05 0 0"

    WANDB_MODE=disabled .venv/bin/python ../../tools/upstream/run_toddlerbot_policy.py \
        600 /tmp/get_up.npz --robot toddlerbot_2xc --sim mujoco --vis render \
        --policy get_up --path toddlerbot_2xc_get_up_rsl_20260214_145222 --init_from_ref

Arguments: the number of 50 Hz control steps, an output ``.npz`` for the
``qpos`` trajectory, then upstream's own ``run_policy.py`` arguments. With
``--vis render`` upstream writes ``results/<run>/eval.mp4``.
"""

import sys

import numpy as np
import toddlerbot.policies as policies
from toddlerbot.policies import run_policy
from toddlerbot.policies.get_up import GetUpPolicy
from toddlerbot.reference.get_up_ref import GetUpReference
from toddlerbot.sim.mujoco_sim import MuJoCoSim

n_steps, out = int(sys.argv[1]), sys.argv[2]

# Upstream policies run forever in simulation; give them an end.
original_init = policies.BasePolicy.__init__


def bounded_init(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
    original_init(self, *args, **kwargs)
    self.n_steps_total = n_steps


policies.BasePolicy.__init__ = bounded_init

# GetUpPolicy builds its reference motion but does not keep it, so upstream's
# --init_from_ref (which looks for `policy.motion_ref`) skips it. Keep it.
get_up_init = GetUpPolicy.__init__


def get_up_init_keeping_reference(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
    get_up_init(self, *args, **kwargs)
    self.motion_ref = GetUpReference(self.robot, self.control_dt)


GetUpPolicy.__init__ = get_up_init_keeping_reference

qpos_log, time_log = [], []
original_step = MuJoCoSim.step


def logging_step(self):  # noqa: ANN001, ANN201
    original_step(self)
    qpos_log.append(self.data.qpos.copy())
    time_log.append(self.data.time)


MuJoCoSim.step = logging_step

try:
    run_policy.main(sys.argv[3:])
finally:
    qpos = np.array(qpos_log)
    np.savez_compressed(out, qpos=qpos, time=np.array(time_log))
    if len(qpos):
        x, y = qpos[:, 4], qpos[:, 5]
        upright = 1 - 2 * (x * x + y * y)  # world-z component of the torso z axis
        print(f"steps={len(qpos)} sim_time={time_log[-1]:.2f}s")
        for i in np.linspace(0, len(qpos) - 1, 9).astype(int):
            print(
                f"  t={time_log[i]:6.2f}  xyz={np.round(qpos[i, :3], 3)}  upright={upright[i]:.3f}"
            )
