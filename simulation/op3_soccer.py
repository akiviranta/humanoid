"""Steppable, state-based OP3 soccer environment.

This deliberately is not a Gym/Gymnasium environment.  The public interface is
``reset()``, ``step(action)`` and ``observation()`` so the MuJoCo mechanics are
visible while the environment is being developed.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "simulation" / "scene.xml"

PAPER_JOINT_LIMITS = {
    "head_pan": (-0.79, 0.79), "head_tilt": (-0.63, -0.16),
    "l_ank_pitch": (-0.4, 1.8), "l_ank_roll": (-0.4, 0.4),
    "l_el": (-1.4, 0.2), "l_hip_pitch": (-1.6, 0.5),
    "l_hip_roll": (-0.4, -0.1), "l_hip_yaw": (-0.3, 0.3),
    "l_knee": (-0.2, 2.2), "l_sho_pitch": (-2.2, 2.2),
    "l_sho_roll": (-0.8, 1.6), "r_ank_pitch": (-1.8, 0.4),
    "r_ank_roll": (-0.4, 0.4), "r_el": (-0.2, 1.4),
    "r_hip_pitch": (-0.5, 1.6), "r_hip_roll": (0.1, 0.4),
    "r_hip_yaw": (-0.3, 0.3), "r_knee": (-2.2, 0.2),
    "r_sho_pitch": (-2.2, 2.2), "r_sho_roll": (-1.6, 0.8),
}


class OP3SoccerEnv:
    """OP3, ball, opponent proxy, and a 5 m x 4 m pitch.

    Actions are 20 joint-position set points in radians, one per OP3 position
    actuator.  Each is clipped to the corresponding paper limit before the
    exponential filter is applied.
    """

    action_size = 20
    control_hz = 40
    physics_substeps = 10
    frame_stack = 5

    def __init__(self, scene_path: str | Path = SCENE, seed: int | None = None):
        self.scene_path = Path(scene_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.actuator_ids = np.arange(self.model.nu)
        if self.model.nu != self.action_size:
            raise ValueError(f"OP3 must have 20 actuators, found {self.model.nu}")
        self.joint_ids = np.array([self.model.actuator_trnid[i, 0] for i in self.actuator_ids])
        self.joint_qpos = np.array([self.model.jnt_qposadr[j] for j in self.joint_ids])
        self.joint_ranges = np.array([PAPER_JOINT_LIMITS[self.model.joint(i).name] for i in self.joint_ids])
        self.model.jnt_range[self.joint_ids] = self.joint_ranges
        self.model.jnt_limited[self.joint_ids] = 1
        self._ball = self.model.body("ball").id
        self._opponent = self.model.body("opponent").id
        self._torso = self.model.body("body_link").id
        self._goal_left = self.model.site("goal_left").id
        self._goal_right = self.model.site("goal_right").id
        self._previous_action = np.zeros(self.action_size)
        self._history: list[np.ndarray] = []
        self._agent_velocity_history: list[np.ndarray] = []
        self.reset()

    @property
    def dt(self) -> float:
        return self.model.opt.timestep * self.physics_substeps

    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        # The model's body_link is already placed at a standing-height root.
        # Keep the ball/opponent deterministic for now; randomization is a
        # later phase explicitly excluded by AGENTS.md.
        ball_qpos = self.model.jnt_qposadr[self.model.body_jntadr[self._ball]]
        opponent_qpos = self.model.jnt_qposadr[self.model.body_jntadr[self._opponent]]
        self.data.qpos[ball_qpos : ball_qpos + 7] = [0.0, 0.0, 0.05, 1, 0, 0, 0]
        self.data.qpos[opponent_qpos : opponent_qpos + 7] = [0.9, 0.0, 0.35, 1, 0, 0, 0]
        self._previous_action.fill(0)
        mujoco.mj_forward(self.model, self.data)
        first = self._proprioception()
        self._history = [first.copy() for _ in range(self.frame_stack)]
        zero_velocity = np.zeros(2)
        self._agent_velocity_history = [zero_velocity.copy() for _ in range(self.frame_stack)]
        return self.observation()

    def step(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=float).reshape(-1)
        if action.size != self.action_size:
            raise ValueError(f"expected action shape ({self.action_size},), got {action.shape}")
        lo, hi = self.joint_ranges.T
        action = np.clip(action, lo, hi)
        filtered = 0.8 * self._previous_action + 0.2 * action
        self._previous_action = filtered
        self.data.ctrl[:] = filtered
        mujoco.mj_step(self.model, self.data, nstep=self.physics_substeps)
        self._history.append(self._proprioception())
        del self._history[:-self.frame_stack]
        self._agent_velocity_history.append(self._body_velocity(self._torso)[:2])
        del self._agent_velocity_history[:-self.frame_stack]
        return self.observation()

    def observation(self) -> np.ndarray:
        """Return five stacked proprioceptive frames followed by game state."""
        return np.concatenate([*self._history, self._game_state()])

    def _proprioception(self) -> np.ndarray:
        torso = self._torso
        # Native sensor readings are expressed in the torso frame. Gravity is
        # derived from the torso rotation, avoiding an extra model sensor.
        accelerometer = self.data.sensordata[self.model.sensor_adr[self.model.sensor("imu_accel").id] :][:3]
        gyro = self.data.sensordata[self.model.sensor_adr[self.model.sensor("imu_gyro").id] :][:3]
        gravity = self.data.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        return np.concatenate([self.data.qpos[self.joint_qpos], accelerometer, gyro, gravity, self._previous_action])

    def _game_state(self) -> np.ndarray:
        pos = self.data.xpos[self._torso]
        rotation = self.data.xmat[self._torso].reshape(3, 3)
        # xmat maps local coordinates to world coordinates; transpose changes
        # world-relative vectors into the robot's egocentric frame.
        def local(body_id: int) -> np.ndarray:
            return rotation.T @ (self.data.xpos[body_id] - pos)

        def local_velocity(body_id: int) -> np.ndarray:
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
            return rotation.T @ velocity[3:]

        ball = local(self._ball)
        opponent = local(self._opponent)
        ball_vel = local_velocity(self._ball)
        opponent_vel = local_velocity(self._opponent)
        goals = [rotation.T @ (self.data.site_xpos[s] - pos) for s in (self._goal_left, self._goal_right)]
        agent_vel = np.concatenate(self._agent_velocity_history)
        return np.concatenate([ball[:2], ball_vel[:2], opponent[:2], opponent_vel[:2], goals[0][:2], goals[1][:2], agent_vel])

    def _body_velocity(self, body_id: int) -> np.ndarray:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
        rotation = self.data.xmat[self._torso].reshape(3, 3)
        return rotation.T @ velocity[3:]


if __name__ == "__main__":
    env = OP3SoccerEnv()
    for _ in range(10):
        env.step(np.zeros(env.action_size))
    print(f"loaded: nq={env.model.nq}, nv={env.model.nv}, nu={env.model.nu}, control_dt={env.dt:.4f}s")
    print(f"observation shape: {env.observation().shape}")
