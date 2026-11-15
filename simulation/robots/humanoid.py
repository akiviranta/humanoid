"""Common base for bipedal humanoid robot platforms."""

from __future__ import annotations

from typing import ClassVar

from .robot import Robot


class Humanoid(Robot):
    """Base class for humanoids; shared bipedal conventions will live here."""

    morphology: ClassVar[str] = "humanoid"
