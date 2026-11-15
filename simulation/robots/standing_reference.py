"""Per-robot data needed to hold a nominal standing pose."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class JointPD:
    """Joint-space PD gains for one actuated joint.

    Units: ``kp`` in N m/rad, ``kd`` in N m s/rad, ``torque_limit`` in N m.
    """

    kp: float
    kd: float
    torque_limit: float

    def __post_init__(self) -> None:
        if self.kp < 0 or self.kd < 0 or self.torque_limit <= 0:
            raise ValueError("gains must be non-negative and torque_limit positive")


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
