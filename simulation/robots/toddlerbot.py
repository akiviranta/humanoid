"""ToddlerBot simulation definition."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import ClassVar

import mujoco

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
        # APPROXIMATION: gains come from upstream's `_pos` variant of the same
        # model, which holds positions with plain `kp` actuators, +-10 N m
        # force range, and no derivative term (the joints' own damping and
        # friction loss provide it). Upstream's higher-fidelity path is a
        # Dynamixel model with a torque-speed curve
        # (toddlerbot/sim/motor_control.py); it is not reproduced here and
        # should replace this before any training.
        pos_path = cls._description_dir() / f"{cls.variant}_pos.xml"
        pos_model = mujoco.MjModel.from_xml_path(str(pos_path))
        gains = {}
        for a in range(pos_model.nu):
            joint = pos_model.joint(pos_model.actuator_trnid[a, 0]).name
            gains[joint] = JointPD(
                kp=float(pos_model.actuator_gainprm[a, 0]),
                kd=0.0,
                torque_limit=float(pos_model.actuator_forcerange[a, 1]),
            )
        return StandingReference(joint_positions=positions, gains=gains)
