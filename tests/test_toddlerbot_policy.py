"""The ToddlerBot policy adapter, checked against recordings from upstream.

``tests/data/toddlerbot_*`` holds, per skill, the configuration upstream
ships with its pretrained policy and ``rollout.npz``: simulator states, the
observation frames upstream built from them, the network's outputs, and the
motor targets upstream derived. They were recorded in upstream's own
simulator with ``tools/upstream/run_toddlerbot_policy.py`` (walking with the
command 0.05 forward, 0.3 turn; get-up from its reference start pose).

The network files themselves are not in this repository; tests that run them
are skipped unless the checkpoints are unpacked under ``assets/toddlerbot``.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import numpy.typing as npt

from simulation.evaluate import evaluate
from simulation.position_loop import PositionLoop
from simulation.robots import JointPD
from simulation.soccer_env import (
    ROBOTS,
    FloatArray,
    Placement,
    Player,
    SoccerConfig,
    SoccerEnv,
)
from simulation.toddlerbot_policy import (
    MOTOR_GROUPS,
    MOTOR_NAMES,
    PolicyController,
    ToddlerBotPolicy,
    policy_config,
    without_yaw,
    yaw,
)

DATA = Path(__file__).parent / "data"
CHECKPOINTS = Path(__file__).parents[1] / "assets" / "toddlerbot" / "ckpts"
NETWORKS = {
    "walk": CHECKPOINTS / "toddlerbot_2xc_walk_rsl_20251226_114612",
    "get_up": CHECKPOINTS / "toddlerbot_2xc_get_up_rsl_20260214_145222",
}
WALK_COMMAND = (0.05, 0.0, 0.3)  # the command the walking rollout was recorded with

Rollout = Mapping[str, npt.NDArray[Any]]


def setup(
    skill: str, folder: Path | None = None
) -> tuple[SoccerEnv, Player, ToddlerBotPolicy, Rollout]:
    env = SoccerEnv(policy_config([Placement("toddlerbot")]))
    player = env.players["toddlerbot_0"]
    policy = ToddlerBotPolicy(folder or DATA / f"toddlerbot_{skill}", player)
    return env, player, policy, dict(np.load(DATA / f"toddlerbot_{skill}" / "rollout.npz"))


def set_state(env: SoccerEnv, player: Player, rollout: Rollout, step: int) -> None:
    """Put the robot in a state recorded in upstream's simulator."""
    qpos, qvel = rollout["qpos"][step], rollout["qvel"][step]
    root_dof = env.model.body_dofadr[player.root_body]
    env.data.qpos[player.root_qpos : player.root_qpos + 7] = qpos[:7]
    env.data.qvel[root_dof : root_dof + 6] = qvel[:6]
    for name, qposadr, dofadr in zip(
        rollout["joint_names"], rollout["joint_qposadr"], rollout["joint_dofadr"], strict=True
    ):
        joint = env.model.joint(f"{player.name}/{name}")
        env.data.qpos[joint.qposadr[0]] = qpos[qposadr]
        env.data.qvel[joint.dofadr[0]] = qvel[dofadr]
    mujoco.mj_forward(env.model, env.data)


def sensed(env: SoccerEnv, player: Player) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """What the policy observes, read from the current simulator state."""
    return (
        env.data.qpos[player.joint_qpos].copy(),
        env.data.qvel[player.joint_dofs].copy(),
        env.data.sensordata[player.gyro : player.gyro + 3].copy(),
        env.data.xquat[player.root_body].copy(),
    )


class ContractTests(unittest.TestCase):
    def test_model_matches_upstreams_description_of_the_robot(self) -> None:
        _, player, _, rollout = setup("walk")
        self.assertEqual(player.joint_names, MOTOR_NAMES)
        self.assertEqual(tuple(rollout["motor_names"]), MOTOR_NAMES)
        for group, names in MOTOR_GROUPS.items():
            recorded = rollout["motor_names"][rollout["motor_groups"] == group]
            self.assertEqual(tuple(recorded), names)
        np.testing.assert_allclose(player.lower, rollout["motor_limits"][:, 0])
        np.testing.assert_allclose(player.upper, rollout["motor_limits"][:, 1])
        np.testing.assert_allclose(player.standing_targets, rollout["default_motor_pos"])

    def test_environment_runs_at_the_policy_rate(self) -> None:
        env, _, policy, rollout = setup("walk")
        self.assertAlmostEqual(policy.control_dt, float(rollout["control_dt"]))
        self.assertAlmostEqual(env.control_dt, policy.control_dt)
        self.assertEqual(env.config.action_filter, 0.0)

    def test_frame_layout(self) -> None:
        for skill, controlled, size in (("walk", 12, 84), ("get_up", 30, 102)):
            _, _, policy, _ = setup(skill)
            self.assertEqual(len(policy.controlled), controlled)
            self.assertEqual(policy.frame_size, size)
            self.assertEqual(policy.frame_stack, 15)

    def test_yaw_is_removed_from_the_orientation(self) -> None:
        tilted = np.zeros(4)
        mujoco.mju_euler2Quat(tilted, np.array([0.3, -0.2, 0.0]), "XYZ")
        for heading in (-2.5, 0.4, 3.0):
            turn = np.array([np.cos(heading / 2), 0.0, 0.0, np.sin(heading / 2)])
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, turn, tilted)
            self.assertAlmostEqual(yaw(quat), heading + yaw(tilted))
            np.testing.assert_allclose(without_yaw(quat, heading), tilted, atol=1e-12)
            np.testing.assert_allclose(without_yaw(-quat, heading), tilted, atol=1e-12)


class MotorModelTests(unittest.TestCase):
    def test_position_loop_matches_upstreams_motor_model(self) -> None:
        # 298 evaluations of upstream's motor model recorded during a walk
        # that ends in a fall. They reach the speeds where driving torque
        # tapers, but no joint exceeds its rated maximum speed, so the
        # over-speed branch is only covered by the next test.
        recorded = np.load(DATA / "toddlerbot_motor_model.npz")
        self.assertEqual(tuple(recorded["motor_names"]), MOTOR_NAMES)
        gains = ROBOTS["toddlerbot"].standing_reference().gains
        loop = PositionLoop([gains[name] for name in MOTOR_NAMES])
        taper_speed = np.array([gains[name].taper_speed for name in MOTOR_NAMES])
        self.assertTrue(np.any(np.abs(recorded["velocity"]) > taper_speed))
        for target, position, velocity, acceleration, torque in zip(
            *(
                recorded[key]
                for key in ("target", "position", "velocity", "acceleration", "torque")
            ),
            strict=True,
        ):
            np.testing.assert_allclose(
                loop.torque(target, position, velocity, acceleration), torque, atol=1e-6
            )

    def test_motor_brakes_above_its_maximum_speed(self) -> None:
        # Not checked against a recording: this is the over-speed rule as
        # read from upstream's code, including its test on the target's sign.
        motor = JointPD(
            kp=10.0,
            kd=0.0,
            torque_limit=2.0,
            brake_limit=3.0,
            taper_speed=1.0,
            max_speed=5.0,
            torque_at_max_speed=0.5,
        )
        loop = PositionLoop([motor] * 4)
        target = np.array([1.0, 1.0, 1.0, -1.0])
        velocity = np.array([0.5, 3.0, 6.0, 6.0])
        torque = loop.torque(target, np.zeros(4), velocity, np.zeros(4))
        # Full torque; tapered torque; braking; target of opposite sign, so
        # the ordinary limits apply and the motor brakes as hard as it may.
        np.testing.assert_allclose(torque, [2.0, 1.25, -3.0, -3.0])

    def test_default_limits_reduce_to_a_clipped_pd_law(self) -> None:
        loop = PositionLoop([JointPD(kp=10.0, kd=1.0, torque_limit=2.0)] * 4)
        target = np.array([0.1, 0.1, 5.0, -5.0])
        position = np.zeros(4)
        velocity = np.array([0.0, 0.5, 100.0, 100.0])
        torque = loop.torque(target, position, velocity, np.array([1.0, -1.0, 1.0, -1.0]))
        np.testing.assert_allclose(torque, [1.0, 0.5, -2.0, -2.0])


class RecordedRolloutTests(unittest.TestCase):
    def test_observations_match_upstream_from_identical_states(self) -> None:
        for skill, command in (("walk", WALK_COMMAND), ("get_up", (0.0, 0.0, 0.0))):
            env, player, policy, rollout = setup(skill)
            for step in range(len(rollout["qpos"])):
                set_state(env, player, rollout, step)
                frame = policy.observe(*sensed(env, player), command)
                np.testing.assert_allclose(
                    frame, rollout["frame"][step], atol=2e-5, err_msg=f"{skill} step {step}"
                )
                policy.act(rollout["output"][step])

    def test_heading_hold_rewrites_the_command_as_upstream_does(self) -> None:
        env, player, policy, rollout = setup("walk")
        seen = []
        for step in range(len(rollout["qpos"])):
            set_state(env, player, rollout, step)
            policy.observe(*sensed(env, player), WALK_COMMAND)
            policy.act(rollout["output"][step])
            seen.append(policy.command.copy())
        np.testing.assert_allclose(seen, rollout["command"][:, 5:], atol=1e-7)
        # The rollout exercises both branches: turn suppressed, then passed.
        self.assertEqual({float(command[2]) for command in seen}, {0.0, 0.3})

    def test_targets_match_upstream_for_the_same_outputs(self) -> None:
        for skill in ("walk", "get_up"):
            _, player, policy, rollout = setup(skill)
            for step, output in enumerate(rollout["output"]):
                targets = policy.act(output)
                np.testing.assert_allclose(
                    targets, rollout["target"][step], atol=1e-6, err_msg=f"{skill} step {step}"
                )
                self.assertTrue(np.all(targets >= player.lower) and np.all(targets <= player.upper))
            self.assertEqual(policy.done, skill == "get_up")

    def test_history_is_newest_first(self) -> None:
        env, player, policy, rollout = setup("walk")
        frames = []
        for step in range(3):
            set_state(env, player, rollout, step)
            frames.append(policy.observe(*sensed(env, player), WALK_COMMAND))
            policy.act(rollout["output"][step])
        history = policy._history.reshape(policy.frame_stack, policy.frame_size)
        np.testing.assert_array_equal(history[:3], frames[::-1])
        self.assertFalse(history[3:].any())

    def test_reset_starts_a_new_episode(self) -> None:
        env, player, policy, rollout = setup("walk")
        set_state(env, player, rollout, 0)
        first = policy.observe(*sensed(env, player), WALK_COMMAND)
        policy.act(rollout["output"][0])
        policy.reset()
        np.testing.assert_array_equal(policy.observe(*sensed(env, player), WALK_COMMAND), first)


class EnvironmentTests(unittest.TestCase):
    def test_observation_exposes_what_the_policy_reads(self) -> None:
        env, player, _, _ = setup("walk")
        env.step()
        observation = env.observation(player.name)
        positions, velocities, _, _ = sensed(env, player)
        np.testing.assert_array_equal(observation["joint_positions"][-1], positions)
        np.testing.assert_array_equal(observation["joint_velocities"][-1], velocities)
        self.assertEqual(observation["orientation"].shape, (env.config.frame_stack, 4))
        np.testing.assert_allclose(observation["orientation"][-1], [1, 0, 0, 0], atol=1e-2)

    def test_set_pose_lays_a_robot_on_the_ground(self) -> None:
        env = SoccerEnv(
            policy_config([Placement("toddlerbot", 1.0, -0.5, 90.0), Placement("toddlerbot")])
        )
        _, _, policy, _ = setup("get_up")
        assert policy.start_pose is not None
        joints, root_quat = policy.start_pose
        other = env.data.qpos[env.players["toddlerbot_1"].root_qpos :].copy()
        env.set_pose("toddlerbot_0", joints, root_quat)
        player = env.players["toddlerbot_0"]
        root = env.data.qpos[player.root_qpos : player.root_qpos + 7]
        np.testing.assert_allclose(root[:2], [1.0, -0.5])
        self.assertLess(env.upright(player.name), 0.5)
        # Same pose as recorded upstream, turned by the placement's yaw.
        self.assertAlmostEqual(yaw(root[3:]), np.pi / 2 + yaw(np.array(root_quat)), places=6)
        np.testing.assert_allclose(without_yaw(root[3:], np.pi / 2), root_quat, atol=1e-9)
        clearance = min(
            mujoco.mj_geomDistance(env.model, env.data, geom, env.model.geom("pitch").id, 1.0, None)
            for geom in player.collision_geoms
        )
        self.assertAlmostEqual(clearance, 0.0, places=6)
        np.testing.assert_array_equal(env.data.qpos[env.players["toddlerbot_1"].root_qpos :], other)
        # The position targets now hold the new pose.
        np.testing.assert_allclose(
            env.observation(player.name)["filter_state"][-1],
            [joints[name] for name in player.joint_names],
        )

    def test_controller_refuses_a_mismatched_environment(self) -> None:
        env = SoccerEnv(SoccerConfig([Placement("toddlerbot")]))  # 40 Hz, filtered
        controller = PolicyController(DATA / "toddlerbot_walk")
        with self.assertRaises(ValueError):
            controller(env, np.random.default_rng(0))


@unittest.skipUnless(
    all((folder / "model_best.onnx").is_file() for folder in NETWORKS.values()),
    "pretrained ToddlerBot policies are not installed",
)
class NetworkTests(unittest.TestCase):
    def test_network_reproduces_upstreams_targets_from_recorded_states(self) -> None:
        for skill, command in (("walk", WALK_COMMAND), ("get_up", (0.0, 0.0, 0.0))):
            env, player, policy, rollout = setup(skill, NETWORKS[skill])
            for step in range(len(rollout["qpos"])):
                set_state(env, player, rollout, step)
                positions, velocities, gyro, orientation = sensed(env, player)
                targets = policy.step(
                    {
                        "joint_positions": positions[None],
                        "joint_velocities": velocities[None],
                        "gyro": gyro[None],
                        "orientation": orientation[None],
                    },
                    command,
                )
                np.testing.assert_allclose(
                    targets, rollout["target"][step], atol=1e-3, err_msg=f"{skill} step {step}"
                )

    def test_evaluation_writes_metrics_and_video(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            metrics = evaluate("get_up", None, NETWORKS["get_up"], output, size=(160, 120))
            self.assertTrue(metrics["success"])
            self.assertLess(metrics["time_to_stand_s"], 8.0)
            self.assertEqual(json.loads((output / "get_up.json").read_text()), metrics)
            # About 11 s of video at 25 frames per second.
            frames = imageio.mimread(output / "get_up.mp4", memtest=False)
            self.assertGreater(len(frames), 250)
            self.assertEqual(frames[0].shape, (120, 160, 3))
            self.assertGreater(float(np.std(frames[-1])), 1.0)  # not a blank image

    def test_walk_to_ball_after_getting_up(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            metrics = evaluate(
                "to_ball", NETWORKS["walk"], NETWORKS["get_up"], Path(folder), video=False
            )
        self.assertTrue(metrics["reached_ball"])
        self.assertIsNone(metrics["fell_at_s"])

    def test_evaluation_needs_the_right_policy(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                evaluate("square", None, NETWORKS["get_up"], Path(folder))

    def test_controller_drives_only_toddlerbots(self) -> None:
        env = SoccerEnv(policy_config([Placement("toddlerbot", -0.5), Placement("op3", 0.5)]))
        controller = PolicyController(NETWORKS["walk"])
        for _ in range(5):
            controller(env, np.random.default_rng(0))
        assert controller.policies is not None
        self.assertEqual(list(controller.policies), ["toddlerbot_0"])


if __name__ == "__main__":
    unittest.main()
