"""Run policies trained by ToddlerBot's upstream stack inside ``SoccerEnv``.

The contract implemented here is written down in
``waterfall/toddlerbot_policy_spec.md``; this module is its executable form.
It mirrors what upstream's ``policies/mjx_policy.py`` does at inference and
deliberately copies none of upstream's training code.

A policy folder holds what upstream distributes (``model_best.onnx``,
``env_config.json``, ``args.json``) and, for get-up, ``get_up_reference.json``
written by ``tools/upstream/export_get_up_reference.py``.

Timing
    The policy runs at 50 Hz. The environment must be configured to match
    and with its action filter off; see ``policy_config``.

Observation (one frame, newest of ``frame_stack`` frames first)
    phase (2), command (3), motor position minus home pose (30), motor
    velocity (30), previous action (12 for walking, 30 for get-up), torso
    angular velocity (3), torso quaternion w x y z relative to the yaw at the
    first step (4).

Action
    Raw network output, one value per controlled motor. The position target
    is ``default + action_scale * output`` using the output of the previous
    step (one step of delay), clipped to the motor limits.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt

from .soccer_env import FloatArray, Placement, Player, SoccerConfig, SoccerEnv

Float32Array = npt.NDArray[np.float32]

# Upstream's motor groups for ``toddlerbot_2xc``, in upstream's motor order.
# The policy's inputs and outputs are positional, so the order is part of the
# contract; ``ToddlerBotPolicy`` refuses a model whose actuators differ.
MOTOR_GROUPS: dict[str, tuple[str, ...]] = {
    "neck": ("neck_yaw_drive", "neck_pitch_act"),
    "waist": ("waist_act_1", "waist_act_2"),
    "leg": (
        "left_hip_pitch",
        "left_hip_roll",
        "left_hip_yaw_drive",
        "left_knee",
        "left_ankle_roll",
        "left_ankle_pitch",
        "right_hip_pitch",
        "right_hip_roll",
        "right_hip_yaw_drive",
        "right_knee",
        "right_ankle_roll",
        "right_ankle_pitch",
    ),
    "arm": (
        "left_shoulder_pitch",
        "left_shoulder_roll",
        "left_shoulder_yaw_drive",
        "left_elbow_roll",
        "left_elbow_yaw_drive",
        "left_wrist_pitch_drive",
        "left_wrist_roll",
        "right_shoulder_pitch",
        "right_shoulder_roll",
        "right_shoulder_yaw_drive",
        "right_elbow_roll",
        "right_elbow_yaw_drive",
        "right_wrist_pitch_drive",
        "right_wrist_roll",
    ),
}
MOTOR_NAMES: tuple[str, ...] = tuple(name for group in MOTOR_GROUPS.values() for name in group)

# Upstream's walking wrapper holds a heading: see ``_heading_hold``.
HEADING_DEADZONE = 0.2  # rad
HEADING_CORRECTION = (0.8, -0.2)  # turn command when the error is positive, negative
# Upstream keeps the neck at its start pose for the first seconds of a get-up.
GET_UP_NECK_HOLD = 3.0  # s
# How long ``PolicyController`` holds the policy's default pose before the
# policy starts. Upstream does the same (1 s lying before a get-up, at least
# 2 s standing before a walk). It matters: a walk started from the exact home
# pose at rest, before the joints have sagged under load, is more stable than
# one started from a robot that has been standing.
SETTLE = 1.0  # s


def policy_config(robots: Sequence[Placement], control_dt: float = 0.02) -> SoccerConfig:
    """Environment configuration these policies need: 50 Hz, no action filter."""
    defaults = SoccerConfig()
    return SoccerConfig(
        robots,
        control_substeps=round(control_dt / defaults.physics_dt),
        action_filter=0.0,
    )


def yaw(quat: FloatArray) -> float:
    """Heading of a w x y z quaternion: rotation about world z, in radians."""
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def without_yaw(quat: FloatArray, base_yaw: float) -> FloatArray:
    """Express a world-frame quaternion relative to a heading; ``w >= 0``."""
    undo = np.array([np.cos(base_yaw / 2), 0.0, 0.0, -np.sin(base_yaw / 2)])
    relative = np.zeros(4)
    mujoco.mju_mulQuat(relative, undo, np.asarray(quat, dtype=float))
    return -relative if relative[0] < 0 else relative


class ToddlerBotPolicy:
    """One upstream policy driving one ToddlerBot.

    ``step`` is the normal entry point. ``observe`` and ``act`` are its two
    halves, public so that tests can check each against recordings from
    upstream's simulator without running the network.
    """

    def __init__(self, folder: Path, player: Player) -> None:
        if player.joint_names != MOTOR_NAMES:
            raise ValueError(
                f"{player.name}: actuators do not match the motor order these policies "
                "were trained with"
            )
        self.folder = folder
        config: dict[str, Any] = json.loads((folder / "env_config.json").read_text())
        self.skill: str = json.loads((folder / "args.json").read_text())["env"]
        if self.skill not in ("walk", "get_up"):
            raise ValueError(f"unsupported skill {self.skill!r} in {folder}")

        action, obs, scales = config["action"], config["obs"], config["obs_scales"]
        self.control_dt: float = config["sim"]["timestep"] * action["n_frames"]
        self.frame_stack: int = obs["frame_stack"]
        self.frame_size: int = obs["num_single_obs"]
        self._position_scale: float = scales["dof_pos"]
        self._velocity_scale: float = scales["dof_vel"]
        self._gyro_scale: float = scales["ang_vel"]
        self._quat_scale: float = scales["quat"]
        self._action_scale: float = action["action_scale"]
        self._delay: int = action["n_steps_delay"]
        self._cycle_time: float = action["cycle_time"]
        self.command_size = len(config["commands"]["command_obs_indices"])
        # Indices into MOTOR_NAMES of the motors the network drives.
        self.controlled = np.array(
            sorted(
                MOTOR_NAMES.index(name)
                for part in action["action_parts"]
                for name in MOTOR_GROUPS[part]
            )
        )
        self._neck = np.array([MOTOR_NAMES.index(name) for name in MOTOR_GROUPS["neck"]])
        # Walking was trained without seeing the neck and arms.
        self._blanked = np.array(
            [MOTOR_NAMES.index(n) for part in ("neck", "arm") for n in MOTOR_GROUPS[part]]
        )
        expected = 2 + self.command_size + 2 * len(MOTOR_NAMES) + len(self.controlled) + 3 + 4
        if expected != self.frame_size:
            raise ValueError(f"{folder}: frame has {self.frame_size} values, expected {expected}")

        self._lower, self._upper = player.lower, player.upper
        # Observed positions are relative to the home pose for both skills.
        self._home = player.standing_targets
        # Targets are offsets from this pose; motors the network does not
        # drive hold it.
        self._default = self._home
        self.num_frames = 0
        # Get-up only: joint angles and root orientation to start lying in.
        self.start_pose: tuple[dict[str, float], list[float]] | None = None
        if self.skill == "get_up":
            reference = json.loads((folder / "get_up_reference.json").read_text())
            self._default = np.array([reference["first_motor_targets"][n] for n in MOTOR_NAMES])
            self.num_frames = reference["num_frames"]
            self.start_pose = (reference["first_joint_positions"], reference["first_root_quat"])

        self._session: Any = None
        self.reset()

    def reset(self) -> None:
        """Forget everything from the previous episode."""
        self._history: Float32Array = np.zeros(self.frame_stack * self.frame_size, dtype=np.float32)
        self._outputs: Float32Array = np.zeros(
            (self._delay + 1, len(self.controlled)), dtype=np.float32
        )
        self._last_action: Float32Array = np.zeros(len(self.controlled), dtype=np.float32)
        self._step = 0
        self._base_yaw: float | None = None
        self._target_yaw = 0.0
        self._heading = 0.0
        self._held: FloatArray | None = None
        # The walking command after the heading hold, as the network saw it.
        self.command: FloatArray = np.zeros(self.command_size)

    @property
    def done(self) -> bool:
        """True once a get-up has run its course and holds its last target."""
        return self._held is not None

    def hold_current_heading(self) -> None:
        """Make the heading hold keep the direction the robot faces now.

        After a commanded turn the held heading is where the turn command
        would have taken an ideal robot, which is usually further than the
        real one got; without this the robot keeps turning to catch up.
        """
        self._target_yaw = self._heading

    @property
    def default_targets(self) -> FloatArray:
        """The pose targets are offsets from: home, or the get-up start pose."""
        return self._default.copy()

    def step(
        self, observation: Mapping[str, FloatArray], command: Sequence[float] = (0.0, 0.0, 0.0)
    ) -> FloatArray:
        """Return position targets (rad, ``MOTOR_NAMES`` order) for one control step.

        ``observation`` is ``SoccerEnv.observation(name)``. ``command`` is
        (forward, lateral, turn) for walking, in upstream's units (roughly
        m/s, m/s, rad/s); get-up ignores it.
        """
        self.observe(
            observation["joint_positions"][-1],
            observation["joint_velocities"][-1],
            observation["gyro"][-1],
            observation["orientation"][-1],
            command,
        )
        if self._session is None:
            self._session = _load_network(self.folder / "model_best.onnx")
        name = self._session.get_inputs()[0].name
        output: Float32Array = self._session.run(None, {name: self._history[None]})[0][0]
        return self.act(output)

    def observe(
        self,
        joint_positions: FloatArray,
        joint_velocities: FloatArray,
        gyro: FloatArray,
        orientation: FloatArray,
        command: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Float32Array:
        """Build this step's frame, push it onto the history, and return it."""
        if self._base_yaw is None:
            self._base_yaw = yaw(orientation)
        relative = without_yaw(orientation, self._base_yaw)
        position = joint_positions - self._home
        if self.skill == "walk":
            angle = 2 * np.pi * self._step * self.control_dt / self._cycle_time
            self._heading = yaw(relative)
            self.command = self._heading_hold(np.array(command, dtype=float), self._heading)
            position[self._blanked] = 0.0
        else:
            # Upstream recovers the step count from the elapsed time, and the
            # division rounds down on some steps (29 becomes 28), so the
            # phase occasionally repeats a frame. Reproduced, not corrected.
            count = int(np.floor(self._step * self.control_dt / self.control_dt))
            angle = 2 * np.pi * (count % self.num_frames) / self.num_frames
            self.command = np.zeros(self.command_size)
        frame = np.concatenate(
            [
                [np.sin(angle), np.cos(angle)],
                self.command,
                position * self._position_scale,
                joint_velocities * self._velocity_scale,
                self._last_action,
                gyro * self._gyro_scale,
                relative * self._quat_scale,
            ]
        ).astype(np.float32)
        self._history = np.concatenate([frame, self._history[: -self.frame_size]])
        return frame

    def act(self, output: Float32Array) -> FloatArray:
        """Turn the network's raw output for this step into position targets."""
        self._outputs = np.roll(self._outputs, 1, axis=0)
        self._outputs[0] = output
        delayed = self._outputs[-1]
        targets = self._default.copy()
        targets[self.controlled] += self._action_scale * delayed
        targets = np.clip(targets, self._lower, self._upper)
        if self.skill == "get_up":
            if self._step * self.control_dt < GET_UP_NECK_HOLD:
                targets[self._neck] = self._default[self._neck]
            if self._step + 1 == self.num_frames:
                self._held = targets
            if self._held is not None:
                targets = self._held.copy()
        self._last_action = delayed.copy()
        self._step += 1
        return targets

    def _heading_hold(self, command: FloatArray, heading: float) -> FloatArray:
        """Upstream's rewrite of the walking command, reproduced as it is.

        The turn command is integrated into a target heading. While the robot
        is within the deadzone of that target, the turn command it sees is
        zero. Outside it, a non-zero turn command passes through; with no
        turn commanded, the robot is told to stop translating and turn back.
        The turn-back rates are not symmetric upstream.
        """
        self._target_yaw += command[2] * self.control_dt
        error = self._target_yaw - heading
        error = float(np.arctan2(np.sin(error), np.cos(error)))
        if abs(error) <= HEADING_DEADZONE:
            command[2] = 0.0
        elif command[2] == 0.0:
            command[:] = (0.0, 0.0, HEADING_CORRECTION[0 if error > 0 else 1])
        return command


def _load_network(path: Path) -> Any:  # noqa: ANN401 - onnxruntime is untyped here
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def add_policy_arguments(parser: argparse.ArgumentParser) -> None:
    """Command-line options shared by the viewer and the headless runner."""
    parser.add_argument(
        "--policy",
        type=Path,
        metavar="FOLDER",
        help="drive every ToddlerBot with the upstream policy in this folder "
        "(replaces --controller and runs the environment at the policy's 50 Hz)",
    )
    parser.add_argument(
        "--command",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("FORWARD", "LATERAL", "TURN"),
        help="walking command for --policy, roughly m/s, m/s, rad/s",
    )


class PolicyController:
    """Drive every ToddlerBot in an environment with one policy.

    Usable wherever a baseline controller is: each call advances the
    environment by one control step. Other robots hold their standing pose.
    A get-up policy first lays its robots down in the pose it was trained to
    start from. The first call also holds the policy's default pose for
    ``SETTLE`` seconds before the policy takes over. ``command`` may be
    changed between calls.
    """

    def __init__(self, folder: Path, command: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        self.folder = folder
        self.command = tuple(command)
        self.policies: dict[str, ToddlerBotPolicy] | None = None

    def __call__(self, env: SoccerEnv, rng: np.random.Generator) -> None:
        if self.policies is None:
            self.policies = self._start(env)
        env.step(
            {
                name: policy.step(env.observation(name), self.command)
                for name, policy in self.policies.items()
            }
        )

    def _start(self, env: SoccerEnv) -> dict[str, ToddlerBotPolicy]:
        policies = {
            name: ToddlerBotPolicy(self.folder, player)
            for name, player in env.players.items()
            if player.robot.name == "toddlerbot"
        }
        for name, policy in policies.items():
            if abs(env.control_dt - policy.control_dt) > 1e-9 or env.config.action_filter != 0:
                raise ValueError(
                    f"this policy needs a {policy.control_dt} s control step and no action "
                    "filter; build the environment with policy_config()"
                )
            if policy.start_pose is not None:
                env.set_pose(name, *policy.start_pose)
        hold = {name: policy.default_targets for name, policy in policies.items()}
        for _ in range(round(SETTLE / env.control_dt)):
            env.step(hold)
        return policies
