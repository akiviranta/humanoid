"""ToddlerBot simulation definition."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, ClassVar

import mujoco
import yaml

from .humanoid import Humanoid
from .standing_reference import JointPD, StandingReference


class ToddlerBot(Humanoid):
    """ToddlerBot, loaded from the official ``hshi74/toddlerbot`` checkout.

    JUDGMENT CALL: ``variant`` selects which upstream description is used.
    ``toddlerbot_2xc`` is the default robot of the upstream policy scripts;
    confirm it against the motors and hands of the hardware the lab orders.
    """

    name: ClassVar[str] = "toddlerbot"
    variant: ClassVar[str] = "toddlerbot_2xc"

    @classmethod
    def _description_dir(cls) -> Path:
        root = Path(__file__).resolve().parents[2]
        return root / "assets" / "toddlerbot" / "toddlerbot" / "descriptions" / cls.variant

    @classmethod
    def _upstream_config(cls) -> dict[str, Any]:
        """Upstream's robot configuration: defaults overridden per variant."""

        def merge(base: dict[str, Any], override: dict[str, Any]) -> None:
            for key, value in override.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    merge(base[key], value)
                else:
                    base[key] = value

        directory = cls._description_dir()
        config: dict[str, Any] = yaml.safe_load((directory.parent / "default.yml").read_text())
        for name in ("robot.yml", "motors.yml"):
            if (directory / name).is_file():
                merge(config, yaml.safe_load((directory / name).read_text()) or {})
        return config

    @classmethod
    def model_candidates(cls) -> tuple[Path, ...]:
        # The torque-motor model: PD control is applied outside MuJoCo, as in
        # upstream's own simulator.
        return (cls._description_dir() / f"{cls.variant}.xml",)

    @classmethod
    def enable_scene_collisions(
        cls, spec: mujoco.MjSpec, own_bit: int, other_robot_bits: int
    ) -> None:
        # Upstream disables bitmask collisions on every geom (contype=0,
        # conaffinity=0) and lists self-collisions and floor contacts as
        # explicit <pair>s against a geom named "floor", which does not exist
        # here. The self-collision pairs survive attachment; this re-enables
        # contact with everything that is not this robot. Collision geoms are
        # the ones upstream puts in group 3.
        for geom in spec.geoms:
            if geom.group == 3:
                geom.contype = own_bit
                geom.conaffinity = 1 | other_robot_bits

    @classmethod
    @functools.cache
    def standing_reference(cls) -> StandingReference:
        model = cls.load_spec().compile()
        home = model.key("home")
        positions = {
            model.joint(j).name: float(home.qpos[model.jnt_qposadr[j]])
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        }
        # Upstream's Dynamixel motor model (toddlerbot/sim/motor_control.py),
        # the one its policies are trained against, with parameters read from
        # upstream's own configuration files. Upstream identified the
        # per-motor-type limits on real motors. `kp` and `kd` in the files
        # are Dynamixel register values; the two ratios convert them to
        # N m/rad and N m s/rad.
        config = cls._upstream_config()
        actuators = config["actuators"]
        gains = {}
        for joint, motor in config["motors"].items():
            if joint not in positions:
                continue  # a motor of another variant, such as a gripper
            limits = actuators[motor["motor"]]
            gains[joint] = JointPD(
                kp=motor["kp"] / actuators["kp_ratio"],
                kd=limits["kd_min"] + motor["kd"] / actuators["kd_ratio"],
                torque_limit=limits["tau_max"],
                brake_limit=limits["tau_brake_max"],
                taper_speed=limits["q_dot_tau_max"],
                max_speed=limits["q_dot_max"],
                torque_at_max_speed=limits["tau_q_dot_max"],
                yielding_gain=actuators["passive_active_ratio"],
            )
        return StandingReference(joint_positions=positions, gains=gains)
