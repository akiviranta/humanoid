"""Robotis OP3 simulation definition (the robot of Haarnoja et al. 2023)."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import numpy as np

from .humanoid import Humanoid
from .standing_reference import StandingReference

# Haarnoja et al. 2023, appendix A.1: manually selected action ranges in
# radians. Zero is the T-pose.
PAPER_JOINT_LIMITS = {
    "head_pan": (-0.79, 0.79),
    "head_tilt": (-0.63, -0.16),
    "l_ank_pitch": (-0.4, 1.8),
    "l_ank_roll": (-0.4, 0.4),
    "l_el": (-1.4, 0.2),
    "l_hip_pitch": (-1.6, 0.5),
    "l_hip_roll": (-0.4, -0.1),
    "l_hip_yaw": (-0.3, 0.3),
    "l_knee": (-0.2, 2.2),
    "l_sho_pitch": (-2.2, 2.2),
    "l_sho_roll": (-0.8, 1.6),
    "r_ank_pitch": (-1.8, 0.4),
    "r_ank_roll": (-0.4, 0.4),
    "r_el": (-0.2, 1.4),
    "r_hip_pitch": (-0.5, 1.6),
    "r_hip_roll": (0.1, 0.4),
    "r_hip_yaw": (-0.3, 0.3),
    "r_knee": (-2.2, 0.2),
    "r_sho_pitch": (-2.2, 2.2),
    "r_sho_roll": (-1.6, 0.8),
}


class OP3(Humanoid):
    """Robotis OP3 from MuJoCo Menagerie; not a deployment target.

    Its 20 actuators are MuJoCo position actuators (kp 21.1, +-5 N m), so no
    external PD gains are needed.
    """

    name: ClassVar[str] = "op3"
    imu_site: ClassVar[str | None] = "torso"

    @classmethod
    def model_candidates(cls) -> tuple[Path, ...]:
        root = Path(__file__).resolve().parents[2]
        return (root / "mujoco_menagerie" / "robotis_op3" / "op3.xml",)

    @classmethod
    def action_limits(cls) -> Mapping[str, tuple[float, float]]:
        return PAPER_JOINT_LIMITS

    @classmethod
    @functools.cache
    def standing_reference(cls) -> StandingReference:
        # The T-pose, moved into the paper's action range where zero is
        # outside it (head tilt and hip roll).
        positions = {
            joint: float(np.clip(0.0, low, high))
            for joint, (low, high) in PAPER_JOINT_LIMITS.items()
        }
        return StandingReference(joint_positions=positions, gains={})
