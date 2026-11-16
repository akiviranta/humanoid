"""Export what this repository needs from upstream's get-up reference motion.

This script runs in UPSTREAM's environment, not this repository's. From
``assets/toddlerbot``:

    .venv/bin/python ../../tools/upstream/export_get_up_reference.py \
        ckpts/toddlerbot_2xc_get_up_rsl_20260214_145222/get_up_reference.json

The get-up policy's action is an offset from the first frame of the reference
motion, its phase counts through the reference's length, and it expects to
start lying in the reference's first pose. None of that is in the policy
folder upstream distributes, so it is written next to the policy here.
"""

import json
import sys

import mujoco
import numpy as np
from toddlerbot.reference.get_up_ref import GetUpReference
from toddlerbot.sim.robot import Robot

CONTROL_DT = 0.02

robot = Robot(sys.argv[2] if len(sys.argv) > 2 else "toddlerbot_2xc")
reference = GetUpReference(robot, CONTROL_DT)
state = reference.get_state_ref(0.0, np.zeros(3), reference.get_default_state())
qpos = np.asarray(reference.motion_ref["qpos"][0], dtype=float)

model = mujoco.MjModel.from_xml_path(f"toddlerbot/descriptions/{robot.name}/scene.xml")
assert qpos.shape == (model.nq,), (qpos.shape, model.nq)
hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]

with open(sys.argv[1], "w") as file:
    json.dump(
        {
            "robot": robot.name,
            "control_dt": CONTROL_DT,
            "num_frames": int(reference.full_episode_length),
            # Motor targets of the first frame: the pose actions are offsets from.
            "first_motor_targets": dict(
                zip(robot.motor_ordering, map(float, state["motor_pos"]), strict=True)
            ),
            # The lying start pose: torso orientation (w x y z, world frame),
            # torso height above the floor, and every hinge joint.
            "first_root_quat": qpos[3:7].tolist(),
            "first_root_height": float(qpos[2]),
            "first_joint_positions": {
                model.joint(j).name: float(qpos[model.jnt_qposadr[j]]) for j in hinges
            },
        },
        file,
        indent=2,
    )
print(f"wrote {sys.argv[1]}: {reference.full_episode_length} frames")
