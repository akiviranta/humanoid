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

Arguments: the number of 50 Hz control steps, an output ``.npz``, then
upstream's own ``run_policy.py`` arguments. With ``--vis render`` upstream
writes ``results/<run>/eval.mp4``.

The ``.npz`` holds the ``qpos`` trajectory and, for every step on which the
network ran, the simulator state it saw (``policy_qpos``, ``policy_qvel``),
its newest observation frame, its raw output, and the motor targets that
resulted. It also holds every evaluation of upstream's motor model
(``motor_*``: position, velocity, acceleration, target, and the torque
returned, 20 per control step). ``tests/data`` in this repository is made
from these files.

Set ``TODDLERBOT_FORWARD_AFTER_STEP=1`` to call ``mj_forward`` after every
control step. Upstream reads the torso orientation and angular velocity from
quantities MuJoCo last computed one physics step (1 ms) before the state it
reads motor positions from; with this set, everything describes the same
state, so a recorded observation can be reproduced exactly from the recorded
state. It changes upstream's behaviour very slightly and is meant for
recording test data only.
"""

import os
import sys

import mujoco
import numpy as np
import toddlerbot.policies as policies
from toddlerbot.policies import run_policy
from toddlerbot.policies.get_up import GetUpPolicy
from toddlerbot.policies.walk import WalkPolicy
from toddlerbot.reference.get_up_ref import GetUpReference
from toddlerbot.sim.motor_control import MotorController
from toddlerbot.sim.mujoco_sim import MuJoCoSim

n_steps, out = int(sys.argv[1]), sys.argv[2]
forward_after_step = os.environ.get("TODDLERBOT_FORWARD_AFTER_STEP") == "1"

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
    if forward_after_step:
        mujoco.mj_forward(self.model, self.data)
    qpos_log.append(self.data.qpos.copy())
    time_log.append(self.data.time)


MuJoCoSim.step = logging_step

# What the network saw and produced, for every step on which it ran.
policy_log: dict[str, list] = {
    key: [] for key in ("qpos", "qvel", "frame", "output", "target", "command")
}
seen: dict[str, object] = {}


def recording(step):  # noqa: ANN001, ANN201
    def recorded_step(self, obs, sim):  # noqa: ANN001, ANN202
        step_before = self.step_curr
        qpos, qvel = sim.data.qpos.copy(), sim.data.qvel.copy()
        control_inputs, motor_target = step(self, obs, sim)
        if self.step_curr > step_before:
            seen.update(policy=self, sim=sim)
            policy_log["qpos"].append(qpos)
            policy_log["qvel"].append(qvel)
            policy_log["frame"].append(self.obs_history[: self.obs_size].copy())
            policy_log["output"].append(self.action_buffer[: self.num_action].copy())
            policy_log["target"].append(np.array(motor_target))
            policy_log["command"].append(np.array(self.command_list[-1]))
        return control_inputs, motor_target

    return recorded_step


WalkPolicy.step = recording(WalkPolicy.step)
GetUpPolicy.step = recording(GetUpPolicy.step)


# Every evaluation of upstream's motor model: its inputs and the torque.
motor_log: dict[str, list] = {
    key: [] for key in ("position", "velocity", "acceleration", "target", "torque")
}
motor_step = MotorController.step


def recorded_motor_step(self, q, q_dot, q_dot_dot, a, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
    torque = motor_step(self, q, q_dot, q_dot_dot, a, *args, **kwargs)
    for key, value in zip(motor_log, (q, q_dot, q_dot_dot, a, torque), strict=True):
        motor_log[key].append(np.array(value, dtype=float))
    return torque


MotorController.step = recorded_motor_step


def metadata() -> dict[str, object]:
    """Upstream's own description of the robot, to check this repository against."""
    if not seen:
        return {}
    policy, model = seen["policy"], seen["sim"].model
    robot = policy.robot
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    return {
        "motor_names": np.array(robot.motor_ordering),
        "motor_groups": np.array(robot.motor_groups),
        "motor_limits": np.array([robot.motor_limits[name] for name in robot.motor_ordering]),
        "default_motor_pos": np.array(policy.default_motor_pos),
        "default_action": np.array(policy.default_action),
        "action_mask": np.array(policy.action_mask),
        "control_dt": np.array(policy.control_dt),
        "num_frames": np.array(getattr(policy, "num_frames", 0)),
        # Hinge joints with their addresses in qpos and qvel.
        "joint_names": np.array([model.joint(j).name for j in hinges]),
        "joint_qposadr": model.jnt_qposadr[hinges],
        "joint_dofadr": model.jnt_dofadr[hinges],
    }


try:
    run_policy.main(sys.argv[3:])
finally:
    qpos = np.array(qpos_log)
    np.savez_compressed(
        out,
        qpos=qpos,
        time=np.array(time_log),
        **{f"policy_{key}": np.array(values) for key, values in policy_log.items()},
        **{f"motor_{key}": np.array(values) for key, values in motor_log.items()},
        **metadata(),
    )
    if len(qpos):
        x, y = qpos[:, 4], qpos[:, 5]
        upright = 1 - 2 * (x * x + y * y)  # world-z component of the torso z axis
        print(f"steps={len(qpos)} sim_time={time_log[-1]:.2f}s")
        for i in np.linspace(0, len(qpos) - 1, 9).astype(int):
            print(
                f"  t={time_log[i]:6.2f}  xyz={np.round(qpos[i, :3], 3)}  upright={upright[i]:.3f}"
            )
