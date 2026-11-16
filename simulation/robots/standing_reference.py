"""Per-robot data needed to hold a nominal standing pose."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class JointPD:
    """Position loop of one torque-driven joint, with optional motor limits.

    With only the first three fields this is a PD law with a symmetric torque
    clip. The remaining fields describe a real motor's torque-speed envelope;
    ``SoccerEnv.step`` documents how they are applied. Units: ``kp`` in
    N m/rad, ``kd`` in N m s/rad, torques in N m, speeds in rad/s.
    """

    kp: float
    kd: float
    torque_limit: float  # largest torque in the direction of motion
    brake_limit: float | None = None  # largest torque against the motion; None: torque_limit
    taper_speed: float = math.inf  # above this speed the driving torque falls off linearly
    max_speed: float = math.inf  # ... reaching torque_at_max_speed here
    torque_at_max_speed: float | None = None  # None: torque_limit
    yielding_gain: float = 1.0  # kp multiplier while the joint accelerates away from its target

    def __post_init__(self) -> None:
        if self.kp < 0 or self.kd < 0 or self.torque_limit <= 0:
            raise ValueError("gains must be non-negative and torque_limit positive")
        if math.isfinite(self.max_speed) and not self.taper_speed < self.max_speed:
            raise ValueError("taper_speed must be below max_speed")


@dataclass(frozen=True)
class StandingReference:
    """A nominal standing pose and the PD gains that hold it.

    Everything is keyed by the robot's own joint names (no scene prefix), so
    nothing depends on joint ordering in a compiled model.

    ``joint_positions`` is the reset pose in radians. It may include passive
    joints: ToddlerBot has gear-driven and closed-chain joints that must start
    consistent with the actuated ones. Joints not listed start at zero.
    ``gains`` has one entry per joint driven by a torque motor; joints with
    MuJoCo position actuators carry their gain in the model and need none.
    The root height is not stored: scenes lower the posed robot until it
    touches the ground.
    """

    joint_positions: Mapping[str, float]
    gains: Mapping[str, JointPD]

    def __post_init__(self) -> None:
        missing = set(self.gains) - set(self.joint_positions)
        if missing:
            raise ValueError(f"actuated joints without a reference position: {sorted(missing)}")
