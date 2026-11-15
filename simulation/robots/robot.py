"""Contract shared by all simulated robot platforms."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import mujoco
import numpy as np

from .standing_reference import StandingReference


class Robot:
    """Base class for a robot's simulation definition.

    Subclasses name the upstream model asset and provide the model-specific
    data a scene needs. Hardware transport such as ROS 2 stays outside this
    contract.
    """

    morphology: ClassVar[str]
    name: ClassVar[str]
    # Site carrying the IMU in the upstream model, or None if it has none.
    imu_site: ClassVar[str | None] = None

    @classmethod
    def model_candidates(cls) -> tuple[Path, ...]:
        """Return local paths where the approved model may be installed."""
        raise NotImplementedError(f"{cls.__name__} has no model asset configured")

    @classmethod
    def model_path(cls) -> Path:
        """Return the first installed model asset, or fail explicitly.

        There is deliberately no fallback to a proxy model.
        """
        candidates = cls.model_candidates()
        for path in candidates:
            if path.is_file():
                return path
        listing = "\n".join(f"  - {path}" for path in candidates)
        raise FileNotFoundError(
            f"{cls.name} model asset is unavailable. Expected one of:\n{listing}"
        )

    @classmethod
    def load_spec(cls, path: Path | None = None) -> mujoco.MjSpec:
        """Return a fresh, editable spec of the upstream model.

        A spec is MuJoCo's in-memory form of an MJCF file. Scenes attach one
        spec per robot instance, so each call must return a new object.
        Subclasses override this to repair upstream quirks in memory. ``path``
        selects another variant of the same robot's model.
        """
        return mujoco.MjSpec.from_file(str(path or cls.model_path()))

    @classmethod
    def enable_scene_collisions(
        cls, spec: mujoco.MjSpec, own_bit: int, other_robot_bits: int
    ) -> None:
        """Make the robot collide with a shared scene; see ``SoccerEnv``.

        The default does nothing, which is right for models whose collision
        geoms keep MuJoCo's default ``contype=1 conaffinity=1``.
        """

    @classmethod
    def action_limits(cls) -> Mapping[str, tuple[float, float]]:
        """Per-joint position-target limits in radians, tighter than the model's.

        Joints not listed are limited by their MJCF joint range.
        """
        return {}

    @classmethod
    def standing_reference(cls) -> StandingReference:
        """Return the nominal standing pose and PD gains for this robot."""
        raise NotImplementedError(f"{cls.__name__} has no standing reference configured")

    @classmethod
    @functools.cache
    def standing_size(cls) -> tuple[float, float]:
        """Return ``(height in m, mass in kg)`` measured on the model.

        Height is the vertical extent of all geoms in the standing pose.
        """
        model = cls.load_spec().compile()
        data = mujoco.MjData(model)
        for joint, angle in cls.standing_reference().joint_positions.items():
            data.qpos[model.joint(joint).qposadr[0]] = angle
        mujoco.mj_forward(model, data)
        # geom_aabb is (centre, half-size) of each geom's box in its own frame.
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        centre = data.geom_xpos[:, 2] + np.einsum(
            "gi,gi->g", rotation[:, 2], model.geom_aabb[:, :3]
        )
        half = np.einsum("gi,gi->g", np.abs(rotation[:, 2]), model.geom_aabb[:, 3:])
        height = float((centre + half).max() - (centre - half).min())
        return height, float(model.body_subtreemass[0])
