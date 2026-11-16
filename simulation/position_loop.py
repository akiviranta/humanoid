"""The motor-side position loop of torque-driven joints."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from .robots import JointPD

FloatArray = npt.NDArray[np.float64]


class PositionLoop:
    """Position loops of a set of joints, evaluated together.

    A PD law, ``kp * (target - q) - kd * qd``, limited by each motor's
    torque-speed envelope (``JointPD``). The envelope and its two quirks
    follow ToddlerBot's upstream motor model, ``sim/motor_control.py``, so
    that policies trained against it meet the same motor here. With a
    ``JointPD``'s default limits it reduces to a symmetric torque clip.

    - Driving torque (in the direction of motion) is at most ``torque_limit``
      up to ``taper_speed`` and falls linearly beyond it. Braking torque is
      at most ``brake_limit``.
    - ``kp`` is multiplied by ``yielding_gain`` while the joint's
      acceleration points away from its target.
    - Above ``max_speed``, when velocity and target have the same sign, the
      motor brakes at ``brake_limit``. Upstream tests the sign of the target
      itself, not of the error; reproduced as it is.
    """

    def __init__(self, gains: Sequence[JointPD]) -> None:
        def column(value: Callable[[JointPD], float]) -> FloatArray:
            return np.array([value(gain) for gain in gains], dtype=float)

        self._kp = column(lambda g: g.kp)
        self._kd = column(lambda g: g.kd)
        self._yielding_gain = column(lambda g: g.yielding_gain)
        self._torque_limit = column(lambda g: g.torque_limit)
        self._brake_limit = column(
            lambda g: g.torque_limit if g.brake_limit is None else g.brake_limit
        )
        self._taper_speed = column(lambda g: g.taper_speed)
        self._max_speed = column(lambda g: g.max_speed)
        # N m per rad/s by which the driving torque falls off above taper_speed.
        self._taper_slope = column(
            lambda g: (
                0.0
                if g.torque_at_max_speed is None or not np.isfinite(g.max_speed)
                else (g.torque_at_max_speed - g.torque_limit) / (g.max_speed - g.taper_speed)
            )
        )

    def torque(
        self,
        target: FloatArray,
        position: FloatArray,
        velocity: FloatArray,
        acceleration: FloatArray,
    ) -> FloatArray:
        """Torque in N m for one physics step; all arguments in joint order."""
        error = target - position
        yielding = acceleration * error < 0
        torque = np.where(yielding, self._yielding_gain, 1.0) * self._kp * error
        torque -= self._kd * velocity
        speed = np.abs(velocity)
        drive_limit = self._torque_limit + self._taper_slope * np.maximum(
            speed - self._taper_speed, 0.0
        )
        forward = velocity > 0
        torque = np.clip(
            torque,
            np.where(forward, -self._brake_limit, -drive_limit),
            np.where(forward, drive_limit, self._brake_limit),
        )
        protecting = (speed > self._max_speed) & (velocity * target > 0)
        return np.where(protecting, -np.sign(velocity) * self._brake_limit, torque)
