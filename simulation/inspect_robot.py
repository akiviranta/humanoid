"""Inspect a robot model asset and report its MuJoCo inventory."""

from __future__ import annotations

import argparse
from pathlib import Path

from .robots import Robot
from .soccer_env import ROBOTS


def inspect(robot: type[Robot], model_path: Path | None = None) -> None:
    path = model_path or robot.model_path()
    model = robot.load_spec(path).compile()
    print(f"robot: {robot.name}")
    print(f"model: {path}")
    print(f"bodies: {model.nbody}, joints: {model.njnt}, actuators: {model.nu}")
    print(f"sensors: {model.nsensordata} values across {model.nsensor} sensors")
    print("joints:")
    for joint_id in range(model.njnt):
        joint = model.joint(joint_id)
        print(f"  {joint.name}: type={joint.type} qpos={joint.qposadr} dof={joint.dofadr}")
    print("actuators:")
    for actuator_id in range(model.nu):
        actuator = model.actuator(actuator_id)
        joint_id = model.actuator_trnid[actuator_id, 0]
        joint_name = model.joint(joint_id).name if joint_id >= 0 else "unassigned"
        print(f"  {actuator.name}: joint={joint_name} gear={model.actuator_gear[actuator_id, 0]:g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=sorted(ROBOTS))
    parser.add_argument("--model", type=Path, help="another variant of the robot's model")
    args = parser.parse_args()
    inspect(ROBOTS[args.robot], args.model)


if __name__ == "__main__":
    main()
