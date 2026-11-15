"""Berkeley Humanoid Lite simulation definition."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import ClassVar

import mujoco

from .humanoid import Humanoid
from .standing_reference import JointPD, StandingReference


class BerkeleyHumanoidLite(Humanoid):
    """Berkeley Humanoid Lite, loaded from the official
    ``HybridRobotics/Berkeley-Humanoid-Lite`` checkout."""

    name: ClassVar[str] = "berkeley_humanoid_lite"
    imu_site: ClassVar[str | None] = "imu"

    @classmethod
    def _robot_dir(cls) -> Path:
        root = Path(__file__).resolve().parents[2]
        return (
            root
            / "assets"
            / "berkeley_humanoid_lite"
            / "source"
            / "berkeley_humanoid_lite_assets"
            / "data"
            / "robots"
            / "berkeley_humanoid"
            / "berkeley_humanoid_lite"
        )

    @classmethod
    def model_candidates(cls) -> tuple[Path, ...]:
        # Full 22-joint humanoid first, then the 12-joint legs-only biped.
        mjcf = cls._robot_dir() / "mjcf"
        return (mjcf / "berkeley_humanoid_lite.xml", mjcf / "berkeley_humanoid_lite_biped.xml")

    @classmethod
    def load_spec(cls, path: Path | None = None) -> mujoco.MjSpec:
        # Upstream MJCF declares meshdir="assets" and mesh files under
        # "merged/", but the checkout stores them flat in a sibling "meshes"
        # directory. Repair the paths in memory; the checkout stays untouched.
        spec = mujoco.MjSpec.from_file(str(path or cls.model_path()))
        spec.meshdir = str(cls._robot_dir() / "meshes")
        for mesh in spec.meshes:
            mesh.file = mesh.file.removeprefix("merged/")
        return spec

    @classmethod
    @functools.cache
    def standing_reference(cls) -> StandingReference:
        # Starting point: upstream configs/policy_humanoid.yaml
        # (default_joint_positions, joint_kp, joint_kd, effort_limits), with
        # two JUDGMENT CALLS, because upstream stands with a learned policy
        # and its defaults do not hold a pose on their own:
        # - Leg kp is 80, not upstream's 20. An open-loop pose hold is an
        #   inverted pendulum on the ankles and needs ankle stiffness above
        #   m*g*h (about 16 kg * 9.81 * 0.45 m = 70 N m/rad for two ankles);
        #   20 per ankle falls over, 60 and above stands in simulation.
        # - Ankle pitch is -0.2, not upstream's -0.3, so that
        #   hip + knee + ankle = 0 and the soles are flat on the ground.
        # Torque limits are upstream's. These are viewer gains, not a claim
        # about what the hardware should run.
        legs = JointPD(kp=80.0, kd=2.0, torque_limit=6.0)
        arms = JointPD(kp=10.0, kd=2.0, torque_limit=4.0)
        positions: dict[str, float] = {}
        gains: dict[str, JointPD] = {}
        for side in ("left", "right"):
            for joint in (
                "shoulder_pitch",
                "shoulder_roll",
                "shoulder_yaw",
                "elbow_pitch",
                "elbow_roll",
            ):
                name = f"arm_{side}_{joint}_joint"
                positions[name], gains[name] = 0.0, arms
            for joint, angle in (
                ("hip_roll", 0.0),
                ("hip_yaw", 0.0),
                ("hip_pitch", -0.2),
                ("knee_pitch", 0.4),
                ("ankle_pitch", -0.2),
                ("ankle_roll", 0.0),
            ):
                name = f"leg_{side}_{joint}_joint"
                positions[name], gains[name] = angle, legs
        return StandingReference(joint_positions=positions, gains=gains)
