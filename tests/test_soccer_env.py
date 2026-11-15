"""Smoke tests for the pitch and the unified soccer environment."""

from __future__ import annotations

import unittest

import mujoco
import numpy as np

from simulation.baseline_controllers import CONTROLLERS
from simulation.pitch import PitchConfig, build_pitch
from simulation.soccer_env import ROBOTS, Placement, SoccerConfig, SoccerEnv


def make(*robots: str, physics_dt: float = 0.001, control_substeps: int = 25) -> SoccerEnv:
    placements = [Placement.parse(text) for text in robots]
    return SoccerEnv(
        SoccerConfig(placements, physics_dt=physics_dt, control_substeps=control_substeps)
    )


class PitchTests(unittest.TestCase):
    def test_default_pitch_matches_paper_dimensions(self) -> None:
        model = build_pitch(PitchConfig()).compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.site("goal_left").xpos[:2], [-2.5, 0.0])
        np.testing.assert_allclose(data.site("goal_right").xpos[:2], [2.5, 0.0])
        gap = data.geom("right_post_b").xpos[1] - data.geom("right_post_a").xpos[1]
        self.assertAlmostEqual(gap - 2 * model.geom("right_post_a").size[0], 0.8)

    def test_pitch_and_ball_scale_with_the_robot(self) -> None:
        small, large = PitchConfig.for_robot(0.52, 3.0), PitchConfig.for_robot(1.04, 24.0)
        self.assertAlmostEqual(small.length, 5.0)
        self.assertAlmostEqual(large.length, 2 * small.length)
        self.assertAlmostEqual(large.ball_radius, 2 * small.ball_radius)
        self.assertAlmostEqual(large.ball_mass, 8 * small.ball_mass)

    def test_ramps_keep_a_hard_kick_in_play(self) -> None:
        for config in (PitchConfig(), PitchConfig.for_robot(0.82, 16.0)):
            model = build_pitch(config).compile()
            data = mujoco.MjData(model)
            # 3 m/s at OP3 scale, scaled with the square root of length.
            speed = 3.0 * np.sqrt(config.length / 5.0)
            reach_x = config.length / 2 + config.margin + config.ramp_run
            reach_y = config.width / 2 + config.margin + config.ramp_run
            for direction in ([1, 0], [-1, 0], [0, 1], [0, -1], [0.7, 0.7], [-0.6, 0.8]):
                mujoco.mj_resetData(model, data)
                data.qvel[:2] = speed * np.array(direction)
                for _ in range(40):
                    mujoco.mj_step(model, data, nstep=250)
                    self.assertLess(abs(data.qpos[0]), reach_x)
                    self.assertLess(abs(data.qpos[1]), reach_y)
                self.assertLess(np.linalg.norm(data.qvel[:3]), 0.05)

    def test_there_is_a_flat_margin_outside_the_lines(self) -> None:
        config = PitchConfig()
        self.assertTrue(config.in_bounds(2.5, -2.0))
        self.assertFalse(config.in_bounds(2.6, 0.0))
        model = build_pitch(config).compile()
        data = mujoco.MjData(model)
        data.qpos[:3] = [0.0, config.width / 2 + config.margin / 2, config.ball_radius]
        mujoco.mj_step(model, data, nstep=1000)
        self.assertLess(np.linalg.norm(data.qvel[:3]), 1e-3)


class PlacementTests(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(Placement.parse("toddlerbot"), Placement("toddlerbot"))
        self.assertEqual(Placement.parse("op3@1,-2,90"), Placement("op3", 1.0, -2.0, 90.0))
        for bad in ("nao@0,0", "toddlerbot@1", "toddlerbot@a,b"):
            with self.assertRaises(ValueError):
                Placement.parse(bad)


class SoccerEnvTests(unittest.TestCase):
    def test_control_rate_is_derived_from_the_physics_step(self) -> None:
        self.assertAlmostEqual(make().control_dt, 1 / 40)
        self.assertAlmostEqual(make(physics_dt=0.002, control_substeps=10).control_dt, 1 / 50)

    def test_every_robot_stands_on_the_ground_where_it_was_placed(self) -> None:
        env = make("toddlerbot@-1,0.5,90", "berkeley_humanoid_lite@1,0,180", "op3@0,-1")
        for player in env.players.values():
            touching = [
                mujoco.mj_geomDistance(
                    env.model, env.data, g, env.model.geom("pitch").id, 10.0, None
                )
                for g in player.collision_geoms
            ]
            self.assertAlmostEqual(min(touching), 0.0, places=6)
        for _ in range(200):
            env.step()
        for placement, (name, player) in zip(env.config.robots, env.players.items(), strict=True):
            xy = env.data.qpos[player.root_qpos : player.root_qpos + 2]
            np.testing.assert_allclose(xy, [placement.x, placement.y], atol=0.05)
            self.assertGreater(env.upright(name), 0.95)

    def test_pitch_scales_to_the_tallest_robot(self) -> None:
        self.assertAlmostEqual(make().pitch.length, 5.0)
        self.assertAlmostEqual(make("op3").pitch.length, 5.0, delta=0.05)
        mixed = make("toddlerbot@-1,0", "berkeley_humanoid_lite@1,0")
        self.assertAlmostEqual(mixed.pitch.length, make("berkeley_humanoid_lite").pitch.length)
        self.assertGreater(mixed.pitch.length, make("toddlerbot").pitch.length)

    def test_unpowered_and_random_robots_fall(self) -> None:
        rng = np.random.default_rng(0)
        for name in ROBOTS:
            env = make(name)
            for _ in range(120):
                CONTROLLERS["passive"](env, rng)
            self.assertLess(env.upright(f"{name}_0"), 0.5)
        env = make("toddlerbot")
        for _ in range(200):
            CONTROLLERS["random"](env, rng)
        self.assertTrue(np.all(np.isfinite(env.data.qpos)))

    def test_actions_are_validated_clipped_and_filtered(self) -> None:
        env = make("op3")
        player = env.players["op3_0"]
        with self.assertRaises(ValueError):
            env.step({"op3_0": np.zeros(len(player.joint_names) - 1)})
        start = env.observation("op3_0")["filter_state"][-1]
        env.step({"op3_0": np.full(len(player.joint_names), 100.0)})
        after = env.observation("op3_0")["filter_state"][-1]
        np.testing.assert_allclose(after, 0.8 * start + 0.2 * player.upper)

    def test_observation_shapes_and_frames(self) -> None:
        env = make("toddlerbot@-1,0", "toddlerbot@1,0,180")
        env.step()
        for name in ("toddlerbot_0", "toddlerbot_1"):
            observation = env.observation(name)
            joints = len(env.players[name].joint_names)
            self.assertEqual(observation["joint_positions"].shape, (5, joints))
            self.assertEqual(observation["filter_state"].shape, (5, joints))
            for key in ("accelerometer", "gyro", "gravity"):
                self.assertEqual(observation[key].shape, (5, 3))
            self.assertEqual(observation["velocity"].shape, (5, 2))
            self.assertEqual(observation["others_position"].shape, (1, 2))
            # Both robots face the ball and each other, 1 m and 2 m ahead.
            np.testing.assert_allclose(observation["ball_position"], [1.0, 0.0], atol=0.05)
            np.testing.assert_allclose(observation["others_position"], [[2.0, 0.0]], atol=0.05)
            np.testing.assert_allclose(observation["gravity"][-1], [0.0, 0.0, -1.0], atol=0.05)
            self.assertAlmostEqual(observation["accelerometer"][-1][2], 9.81, delta=1.0)

    def test_robots_collide_with_each_other_but_not_spuriously_with_themselves(self) -> None:
        env = make("toddlerbot@0,1", "toddlerbot@0.05,1,180")
        model = env.model
        roots = [
            tuple(int(model.body_rootid[model.geom_bodyid[g]]) for g in (c.geom1, c.geom2))
            for c in env.data.contact
        ]
        self.assertTrue(any(a != b and 0 not in (a, b) for a, b in roots))
        self.assertFalse(any(a == b for a, b in roots))

    def test_reset_restores_the_initial_state(self) -> None:
        env = make("toddlerbot@0.5,0.5")
        initial = env.data.qpos.copy()
        for _ in range(20):
            env.step(powered=False)
        env.reset()
        np.testing.assert_allclose(env.data.qpos, initial)


if __name__ == "__main__":
    unittest.main()
