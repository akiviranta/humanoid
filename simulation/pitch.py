"""The robot-free world: pitch, boundary ramps, goals, markings, and ball.

Frame: origin at the centre spot, +x along the length towards the "right"
goal, +y along the width, +z up. Units are metres and kilograms.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import mujoco

# Standing height of the Robotis OP3 as measured on its MuJoCo model by
# `Robot.standing_size` (the paper quotes 51 cm). The paper's pitch was built
# for this robot, so it is the reference for scaling.
REFERENCE_ROBOT_HEIGHT = 0.52

GRAVITY = 9.81


@dataclass(frozen=True)
class PitchConfig:
    """Pitch dimensions; the defaults are for an OP3-sized robot.

    Only ``length``, ``width`` and ``goal_width`` are paper facts (section
    2.1). Every other default is an ASSUMPTION to revisit:

    - ``margin`` is flat ground between the boundary lines and the ramps, so
      the ball can be detected as out of bounds while it is still in play.
    - ``ramp_height`` is what a ball rolling without slipping at 3 m/s climbs
      (0.7 v^2 / g); the paper's fastest kicks are about 2.6 m/s. The ball then
      rolls back into play.
    - ``ball_radius`` matches the FIFA size 1 ball used in RoboCup KidSize.
    - ``ball_mass`` is 1.5 % of the OP3's 3.5 kg.
    """

    length: float = 5.0
    width: float = 4.0
    goal_width: float = 0.8
    goal_height: float = 0.6
    goal_depth: float = 0.4
    penalty_area_depth: float = 0.5
    penalty_area_width: float = 1.6
    margin: float = 0.6
    ramp_height: float = 0.65
    ramp_angle_deg: float = 30.0
    line_width: float = 0.03
    post_radius: float = 0.025
    ball_radius: float = 0.066
    ball_mass: float = 0.05

    def __post_init__(self) -> None:
        if min(dataclasses.astuple(self)) <= 0:
            raise ValueError("all pitch dimensions must be positive")
        if self.margin < self.goal_depth + 2 * self.post_radius:
            raise ValueError("margin must leave room for the goals in front of the ramps")
        if not 0 < self.ramp_angle_deg < 90:
            raise ValueError("ramp_angle_deg must be between 0 and 90")

    @classmethod
    def for_robot(cls, height: float, mass: float) -> PitchConfig:
        """Scale the OP3 pitch to a robot of the given standing height and mass.

        JUDGMENT CALL: every length scales with robot height, and the ball
        keeps the same mass relative to the robot. Ball speeds scale with the
        square root of length (Froude scaling), so the ramp height formula
        above stays valid when scaled linearly.
        """
        scale = height / REFERENCE_ROBOT_HEIGHT
        base = cls()
        lengths = {
            field.name: getattr(base, field.name) * scale
            for field in dataclasses.fields(cls)
            if field.name not in ("ramp_angle_deg", "ball_mass")
        }
        return cls(**lengths, ball_mass=0.015 * mass)

    @property
    def ramp_run(self) -> float:
        """Horizontal extent of a ramp."""
        return self.ramp_height / math.tan(math.radians(self.ramp_angle_deg))

    def in_bounds(self, x: float, y: float) -> bool:
        """Whether a point is on or inside the boundary lines."""
        return abs(x) <= self.length / 2 and abs(y) <= self.width / 2


def build_pitch(config: PitchConfig) -> mujoco.MjSpec:
    """Return an editable spec of the pitch; robots are attached to it later."""
    c = config
    half_l, half_w = c.length / 2, c.width / 2
    lw = c.line_width / 2
    # Painted markings are 2 mm tall boxes that never collide.
    mark = 'class="marking"'
    markings = f"""
    <geom name="line_north" {mark} pos="0 {half_w - lw} 0.001" size="{half_l} {lw} 0.001"/>
    <geom name="line_south" {mark} pos="0 {-half_w + lw} 0.001" size="{half_l} {lw} 0.001"/>
    <geom name="line_left" {mark} pos="{-half_l + lw} 0 0.001" size="{lw} {half_w} 0.001"/>
    <geom name="line_right" {mark} pos="{half_l - lw} 0 0.001" size="{lw} {half_w} 0.001"/>
    <geom name="line_halfway" {mark} pos="0 0 0.001" size="{lw} {half_w} 0.001"/>
    <geom name="centre_spot" {mark} type="cylinder" pos="0 0 0.001" size="{2 * c.line_width} 0.001"/>"""

    # Ramps start `margin` outside the lines and surround the whole pitch; the
    # goals stand in the margin in front of them. Each ramp is a thin slab
    # rotated so that its top face starts at ground level on its inner edge.
    angle = math.radians(c.ramp_angle_deg)
    half_slope = c.ramp_height / math.sin(angle) / 2
    thickness = 0.01
    out = half_slope * math.cos(angle) + thickness * math.sin(angle)
    up = half_slope * math.sin(angle) - thickness * math.cos(angle)
    edge_x, edge_y = half_l + c.margin, half_w + c.margin
    long_x, long_y = edge_x + c.ramp_run, edge_y + c.ramp_run
    ramps = f"""
    <geom name="ramp_north" class="ramp" pos="0 {edge_y + out} {up}" axisangle="1 0 0 {angle}" size="{long_x} {half_slope} {thickness}"/>
    <geom name="ramp_south" class="ramp" pos="0 {-edge_y - out} {up}" axisangle="1 0 0 {-angle}" size="{long_x} {half_slope} {thickness}"/>
    <geom name="ramp_right" class="ramp" pos="{edge_x + out} 0 {up}" axisangle="0 1 0 {-angle}" size="{half_slope} {long_y} {thickness}"/>
    <geom name="ramp_left" class="ramp" pos="{-edge_x - out} 0 {up}" axisangle="0 1 0 {angle}" size="{half_slope} {long_y} {thickness}"/>"""

    goals = ""
    post_y = c.goal_width / 2 + c.post_radius  # clear opening == goal_width
    half_h, half_d = c.goal_height / 2, c.goal_depth / 2
    net = 0.005
    for side, sign in (("left", -1), ("right", 1)):
        line = sign * half_l
        mid = sign * (half_l + half_d)
        goals += f"""
    <site name="goal_{side}" pos="{line} 0 {c.ball_radius}" size="0.03"/>
    <geom name="penalty_area_{side}" {mark} material="penalty_area" pos="{sign * (half_l - c.penalty_area_depth / 2)} 0 0.001" size="{c.penalty_area_depth / 2} {c.penalty_area_width / 2} 0.001"/>
    <geom name="{side}_post_a" class="goal_frame" pos="{line} {-post_y} {half_h}" size="{c.post_radius} {half_h}"/>
    <geom name="{side}_post_b" class="goal_frame" pos="{line} {post_y} {half_h}" size="{c.post_radius} {half_h}"/>
    <geom name="{side}_crossbar" class="goal_frame" pos="{line} 0 {c.goal_height + c.post_radius}" zaxis="0 1 0" size="{c.post_radius} {post_y + c.post_radius}"/>
    <geom name="{side}_net_back" class="goal_net" pos="{sign * (half_l + c.goal_depth)} 0 {half_h}" size="{net} {post_y} {half_h}"/>
    <geom name="{side}_net_side_a" class="goal_net" pos="{mid} {-post_y} {half_h}" size="{half_d} {net} {half_h}"/>
    <geom name="{side}_net_side_b" class="goal_net" pos="{mid} {post_y} {half_h}" size="{half_d} {net} {half_h}"/>
    <geom name="{side}_net_top" class="goal_net" pos="{mid} 0 {c.goal_height}" size="{half_d} {post_y} {net}"/>"""

    # Ball contact: condim=6 enables rolling friction (third coefficient, in
    # metres) so the ball decelerates at roughly 0.5 m/s^2 instead of rolling
    # forever; priority=1 makes these coefficients win in every ball contact.
    # ASSUMPTION: all three friction coefficients are provisional.
    ball = f"""
    <body name="ball" pos="0 0 {c.ball_radius}">
      <freejoint name="ball_freejoint"/>
      <geom name="ball" type="sphere" size="{c.ball_radius}" mass="{c.ball_mass}" material="ball"
            condim="6" priority="1" friction="0.7 0.005 {0.05 * c.ball_radius}"/>
    </body>"""

    xml = f"""
<mujoco model="soccer pitch">
  <compiler angle="radian"/>
  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35"/>
    <global azimuth="135" elevation="-25" offwidth="1280" offheight="720"/>
  </visual>
  <statistic center="0 0 {0.2 * c.length / 5}" extent="{0.8 * c.length}"/>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.45 0.6 0.8" rgb2="0.1 0.12 0.18" width="256" height="1536"/>
    <texture name="grass" type="2d" builtin="checker" width="256" height="256" rgb1="0.08 0.36 0.12" rgb2="0.12 0.48 0.16"/>
    <material name="grass" texture="grass" texuniform="true" texrepeat="{10 / c.length} {10 / c.length}"/>
    <material name="white" rgba="0.9 0.9 0.9 1"/>
    <material name="ramp" rgba="0.25 0.27 0.32 1"/>
    <material name="goal_net" rgba="0.85 0.85 0.85 0.3"/>
    <material name="penalty_area" rgba="0.8 0.1 0.1 0.35"/>
    <material name="ball" rgba="0.95 0.75 0.05 1"/>
  </asset>
  <default>
    <default class="marking">
      <geom type="box" contype="0" conaffinity="0" material="white"/>
    </default>
    <default class="ramp">
      <geom type="box" material="ramp"/>
    </default>
    <default class="goal_frame">
      <geom type="cylinder" material="white"/>
    </default>
    <default class="goal_net">
      <geom type="box" material="goal_net"/>
    </default>
  </default>
  <worldbody>
    <light pos="0 0 {c.length}" dir="0 0 -1" directional="true"/>
    <!-- Planes are infinite for collision; `size` is only the drawn extent. -->
    <geom name="pitch" type="plane" size="{long_x + 0.5} {long_y + 0.5} 0.02" material="grass"/>
    {markings}
    {ramps}
    {goals}
    {ball}
  </worldbody>
</mujoco>"""
    return mujoco.MjSpec.from_string(xml)
