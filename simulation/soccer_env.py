"""The one steppable soccer environment: a pitch, a ball, and any robots.

This deliberately is not a Gym/Gymnasium environment and has no rewards or
episode logic. The public interface is ``reset()``, ``step(actions)`` and
``observation(player)``.

Timing
    ``control_dt = physics_dt * control_substeps`` (0.001 s * 25 = 40 Hz by
    default, the paper's control rate).

Actions
    One array per player: joint-position targets in radians, ordered as
    ``player.joint_names`` (the actuator order of the robot's upstream model).
    Targets are clipped to ``player.lower``/``player.upper``, then filtered
    once per control step as ``u = f * u_previous + (1 - f) * a`` with
    ``f = action_filter`` (0.8 in the paper). A low-level position loop tracks
    ``u`` at the physics rate: the model's own position actuators where a
    robot has them, otherwise the torque law in ``position_loop.PositionLoop``.

Observations
    See ``SoccerEnv.observation``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
import numpy.typing as npt

from .pitch import PitchConfig, build_pitch
from .position_loop import PositionLoop
from .robots import OP3, BerkeleyHumanoidLite, JointPD, Robot, ToddlerBot

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]

ROBOTS: dict[str, type[Robot]] = {
    robot.name: robot for robot in (ToddlerBot, BerkeleyHumanoidLite, OP3)
}

# contype/conaffinity are 32-bit masks. Bit 0 is the world (pitch, ball) and
# robots with default collision settings; each robot instance gets one more.
MAX_ROBOTS = 30


@dataclass(frozen=True)
class Placement:
    """Where one robot starts: pitch-frame metres, yaw in degrees about +z.

    Yaw 0 faces +x, towards the right goal.
    """

    robot: str
    x: float = 0.0
    y: float = 0.0
    yaw_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.robot not in ROBOTS:
            raise ValueError(f"unknown robot {self.robot!r}; choose from {sorted(ROBOTS)}")

    @classmethod
    def parse(cls, text: str) -> Placement:
        """Parse ``NAME``, ``NAME@X,Y`` or ``NAME@X,Y,YAW_DEG``."""
        name, _, pose = text.partition("@")
        try:
            values = [float(value) for value in pose.split(",")] if pose else []
        except ValueError:
            values = None
        if values is None or len(values) not in (0, 2, 3):
            raise ValueError(f"expected NAME[@X,Y[,YAW_DEG]], got {text!r}")
        return cls(name, *values)

    @property
    def quat(self) -> FloatArray:
        half = np.deg2rad(self.yaw_deg) / 2
        return np.array([np.cos(half), 0.0, 0.0, np.sin(half)])


@dataclass(frozen=True)
class SoccerConfig:
    """Everything that distinguishes one soccer scene from another.

    ``pitch=None`` scales the pitch and ball to the tallest robot placed, or
    uses the paper's OP3-sized pitch when there are no robots.
    """

    robots: Sequence[Placement] = ()
    pitch: PitchConfig | None = None
    physics_dt: float = 0.001
    control_substeps: int = 25
    action_filter: float = 0.8
    frame_stack: int = 5

    def __post_init__(self) -> None:
        if len(self.robots) > MAX_ROBOTS:
            raise ValueError(f"at most {MAX_ROBOTS} robots are supported, got {len(self.robots)}")
        if self.physics_dt <= 0 or self.control_substeps < 1 or self.frame_stack < 1:
            raise ValueError("physics_dt, control_substeps and frame_stack must be positive")
        if not 0 <= self.action_filter < 1:
            raise ValueError("action_filter must be in [0, 1)")


@dataclass(frozen=True)
class Player:
    """One robot instance and where its quantities live in the model.

    Model names carry the prefix ``"<name>/"``, e.g. ``toddlerbot_0/left_knee``.
    Index arrays are ordered as ``joint_names``.
    """

    name: str
    robot: type[Robot]
    joint_names: tuple[str, ...]
    lower: FloatArray  # action limits, rad
    upper: FloatArray
    standing_targets: FloatArray  # rad
    root_body: int
    root_qpos: int  # address of the free joint's [x y z qw qx qy qz]
    joint_qpos: IntArray
    joint_dofs: IntArray
    actuators: IntArray
    collision_geoms: tuple[int, ...]
    imu_site: int
    accelerometer: int  # address in sensordata
    gyro: int
    controls: slice  # this player's part of the env-wide filter state


class SoccerEnv:
    """Pitch, ball, and one robot per placement.

    Collisions between robot instances use MuJoCo's bitmasks: two geoms
    collide when ``contype`` of one shares a bit with ``conaffinity`` of the
    other. Giving each instance its own bit lets a robot whose upstream model
    disables bitmask collisions touch the world and other robots without
    colliding with itself (see ``Robot.enable_scene_collisions``).
    """

    def __init__(self, config: SoccerConfig | None = None) -> None:
        self.config = config or SoccerConfig()
        placements = tuple(self.config.robots)
        if self.config.pitch is not None:
            self.pitch = self.config.pitch
        elif placements:
            sizes = [ROBOTS[p.robot].standing_size() for p in placements]
            self.pitch = PitchConfig.for_robot(*max(sizes))
        else:
            self.pitch = PitchConfig()

        spec = build_pitch(self.pitch)
        spec.option.timestep = self.config.physics_dt
        names = tuple(f"{p.robot}_{i}" for i, p in enumerate(placements))
        imu_sites = []
        all_bits = sum(1 << (i + 1) for i in range(len(placements)))
        for i, (placement, name) in enumerate(zip(placements, names, strict=True)):
            robot = ROBOTS[placement.robot]
            child = robot.load_spec()
            robot.enable_scene_collisions(child, 1 << (i + 1), all_bits & ~(1 << (i + 1)))
            imu_site = robot.imu_site
            if imu_site is None:
                # APPROXIMATION: no IMU in the upstream model, so one is
                # assumed at the root body's origin. Verify on hardware.
                imu_site = "env_imu"
                child.worldbody.first_body().add_site(name=imu_site)
            imu_sites.append(imu_site)
            frame = spec.worldbody.add_frame(
                pos=[placement.x, placement.y, 0.0], quat=placement.quat
            )
            spec.attach(child, prefix=f"{name}/", frame=frame)
            for sensor, kind in (
                ("accelerometer", mujoco.mjtSensor.mjSENS_ACCELEROMETER),
                ("gyro", mujoco.mjtSensor.mjSENS_GYRO),
            ):
                spec.add_sensor(
                    name=f"{name}/env_{sensor}",
                    type=kind,
                    objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname=f"{name}/{imu_site}",
                )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._placements = dict(zip(names, placements, strict=True))

        self.players: dict[str, Player] = {}
        offset = 0
        for placement, name, imu_site in zip(placements, names, imu_sites, strict=True):
            player = self._make_player(name, ROBOTS[placement.robot], imu_site, offset)
            self.players[name] = player
            offset = player.controls.stop
        self._ball = self.model.body("ball").id
        self._goals = (self.model.site("goal_left").id, self.model.site("goal_right").id)
        self._pitch_geom = self.model.geom("pitch").id

        # Env-wide arrays for the low-level position loop, one entry per
        # actuated joint of every robot.
        players = list(self.players.values())
        none = np.zeros(0, dtype=int)  # keeps concatenate valid without robots
        self._actuators: IntArray = np.concatenate([none, *(p.actuators for p in players)])
        self._qpos: IntArray = np.concatenate([none, *(p.joint_qpos for p in players)])
        self._dofs: IntArray = np.concatenate([none, *(p.joint_dofs for p in players)])
        self._standing: FloatArray = np.concatenate(
            [np.zeros(0), *(p.standing_targets for p in players)]
        )
        # Torque motors have no bias term; position actuators do.
        self._is_motor = self.model.actuator_biastype[self._actuators] == mujoco.mjtBias.mjBIAS_NONE
        unused = JointPD(kp=0.0, kd=0.0, torque_limit=1.0)
        gains: list[JointPD] = []
        for player in players:
            reference = player.robot.standing_reference()
            for joint, actuator in zip(player.joint_names, player.actuators, strict=True):
                if self.model.actuator_biastype[actuator] != mujoco.mjtBias.mjBIAS_NONE:
                    gains.append(unused)
                elif joint in reference.gains:
                    gains.append(reference.gains[joint])
                else:
                    raise ValueError(
                        f"{player.robot.name}: torque-driven joint {joint!r} has no PD gains"
                    )
        self._position_loop = PositionLoop(gains)
        self._filter_state = self._standing.copy()
        self._history: dict[str, deque[dict[str, FloatArray]]] = {}
        self.reset()

    def _make_player(self, name: str, robot: type[Robot], imu_site: str, offset: int) -> Player:
        model, prefix = self.model, f"{name}/"
        actuators = [a for a in range(model.nu) if model.actuator(a).name.startswith(prefix)]
        joints = [model.joint(model.actuator_trnid[a, 0]) for a in actuators]
        joint_names = tuple(joint.name.removeprefix(prefix) for joint in joints)
        limits = np.array([joint.range for joint in joints], dtype=float).reshape(-1, 2)
        for joint, (low, high) in robot.action_limits().items():
            limits[joint_names.index(joint)] = (low, high)
        reference = robot.standing_reference()
        root_body = next(
            b
            for b in range(model.nbody)
            if model.body(b).name.startswith(prefix)
            and model.body_jntnum[b] == 1
            and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
        )
        return Player(
            name=name,
            robot=robot,
            joint_names=joint_names,
            lower=limits[:, 0],
            upper=limits[:, 1],
            standing_targets=np.array([reference.joint_positions.get(j, 0.0) for j in joint_names]),
            root_body=root_body,
            root_qpos=int(model.jnt_qposadr[model.body_jntadr[root_body]]),
            joint_qpos=np.array([joint.qposadr[0] for joint in joints], dtype=int),
            joint_dofs=np.array([joint.dofadr[0] for joint in joints], dtype=int),
            actuators=np.array(actuators, dtype=int),
            collision_geoms=tuple(
                g
                for g in range(model.ngeom)
                if model.geom_conaffinity[g]
                and model.body(model.geom_bodyid[g]).name.startswith(prefix)
            ),
            imu_site=model.site(prefix + imu_site).id,
            accelerometer=int(model.sensor(f"{prefix}env_accelerometer").adr[0]),
            gyro=int(model.sensor(f"{prefix}env_gyro").adr[0]),
            controls=slice(offset, offset + len(actuators)),
        )

    @property
    def control_dt(self) -> float:
        return float(self.model.opt.timestep) * self.config.control_substeps

    def reset(self) -> None:
        """Put the ball on the centre spot and every robot at its placement.

        Robots start at rest in their standing pose. Each is then moved
        vertically until its lowest collision geom touches the ground, so no
        per-robot root height has to be maintained by hand. Start positions
        are deterministic; randomisation is a later phase.
        """
        mujoco.mj_resetData(self.model, self.data)
        for player in self.players.values():
            prefix = f"{player.name}/"
            for joint, angle in player.robot.standing_reference().joint_positions.items():
                self.data.qpos[self.model.joint(prefix + joint).qposadr[0]] = angle
        mujoco.mj_forward(self.model, self.data)
        for player in self.players.values():
            self._ground(player)
        mujoco.mj_forward(self.model, self.data)
        self._filter_state = self._standing.copy()
        self._history = {name: self._fresh_history(player) for name, player in self.players.items()}

    def set_pose(
        self,
        name: str,
        joint_positions: Mapping[str, float],
        root_quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        """Put one robot at rest in a given pose, on the ground at its placement.

        This is how a task starts a robot anywhere other than standing, for
        example lying down. ``joint_positions`` maps joint names (actuated or
        passive, without the player prefix) to radians; joints not named keep
        their current position. ``root_quat`` is the root body's orientation
        (w x y z) relative to the placement, so the default is upright and
        facing the placement's yaw. The robot's velocities are zeroed, its
        position targets become the new pose, and its observation history
        restarts from it. Other robots and the ball are left as they are.
        """
        player = self.players[name]
        prefix = f"{name}/"
        for joint, angle in joint_positions.items():
            self.data.qpos[self.model.joint(prefix + joint).qposadr[0]] = angle
            if joint in player.joint_names:
                self._filter_state[player.controls][player.joint_names.index(joint)] = angle
        placement = self._placements[name]
        root = player.root_qpos
        self.data.qpos[root : root + 2] = (placement.x, placement.y)
        mujoco.mju_mulQuat(
            self.data.qpos[root + 3 : root + 7], placement.quat, np.array(root_quat, dtype=float)
        )
        for index in range(self.model.njnt):
            if self.model.joint(index).name.startswith(prefix):
                dof = self.model.jnt_dofadr[index]
                width = 6 if self.model.jnt_type[index] == mujoco.mjtJoint.mjJNT_FREE else 1
                self.data.qvel[dof : dof + width] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._ground(player)
        mujoco.mj_forward(self.model, self.data)
        self._history[name] = self._fresh_history(player)

    def _ground(self, player: Player) -> None:
        """Move a robot vertically until its lowest collision geom touches the pitch.

        Geom positions must be current (``mj_forward``) before the call and
        are stale after it.
        """
        clearance = min(
            mujoco.mj_geomDistance(self.model, self.data, geom, self._pitch_geom, 10.0, None)
            for geom in player.collision_geoms
        )
        self.data.qpos[player.root_qpos + 2] -= clearance

    def _fresh_history(self, player: Player) -> deque[dict[str, FloatArray]]:
        stack = self.config.frame_stack
        return deque([self._frame(player)] * stack, maxlen=stack)

    def step(
        self, actions: Mapping[str, FloatArray] | None = None, *, powered: bool = True
    ) -> None:
        """Advance one control step.

        ``actions`` maps player names to joint-position targets; players
        without an entry hold their standing pose. ``powered=False`` disables
        all actuators for this step, so the robots go limp.
        """
        targets = self._standing.copy()
        for name, action in (actions or {}).items():
            player = self.players[name]
            action = np.asarray(action, dtype=float)
            if action.shape != player.lower.shape:
                raise ValueError(
                    f"{name}: expected action shape {player.lower.shape}, got {action.shape}"
                )
            targets[player.controls] = np.clip(action, player.lower, player.upper)
        f = self.config.action_filter
        self._filter_state = f * self._filter_state + (1 - f) * targets

        flag = int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
        self.model.opt.disableflags = (self.model.opt.disableflags & ~flag) | (
            0 if powered else flag
        )
        for _ in range(self.config.control_substeps):
            # Evaluated every physics step: this stands in for a motor-side
            # position loop, which is much faster than the policy.
            # The acceleration is the one computed during the previous step.
            torque = self._position_loop.torque(
                self._filter_state,
                self.data.qpos[self._qpos],
                self.data.qvel[self._dofs],
                self.data.qacc[self._dofs],
            )
            self.data.ctrl[self._actuators] = np.where(self._is_motor, torque, self._filter_state)
            mujoco.mj_step(self.model, self.data)
        for name, player in self.players.items():
            self._history[name].append(self._frame(player))

    def upright(self, name: str) -> float:
        """World-z component of the root body's z axis: 1 upright, 0 lying."""
        return float(self.data.xmat[self.players[name].root_body].reshape(3, 3)[2, 2])

    def observation(self, name: str) -> dict[str, FloatArray]:
        """State-based observation for one player, after Haarnoja et al. table 1.

        With ``S = frame_stack`` (oldest first), ``n`` actuated joints and
        ``k`` other robots:

        ====================  ========  =======================================
        joint_positions       (S, n)    rad, ``player.joint_names`` order
        joint_velocities      (S, n)    rad/s, same order
        orientation           (S, 4)    root body quaternion, w x y z, world
        accelerometer         (S, 3)    m/s^2, IMU site frame
        gyro                  (S, 3)    rad/s, IMU site frame
        gravity               (S, 3)    unit vector, IMU site frame
        filter_state          (S, n)    rad, the filtered targets ``u``
        velocity              (S, 2)    m/s, own root velocity
        ball_position         (2,)      m
        ball_velocity         (2,)      m/s
        others_position       (k, 2)    m, other robots in ``players`` order
        others_velocity       (k, 2)    m/s
        goal_left, goal_right (2,)      m, goal-line centres
        ====================  ========  =======================================

        Positions are relative to the player's root body; positions and
        velocities are expressed in the root body frame and only x and y are
        kept. APPROXIMATION: velocities and the orientation are exact
        simulator values, while the paper differentiates motion-capture
        positions and a real robot estimates its orientation from the IMU;
        there is no noise or delay.
        """
        player = self.players[name]
        frames = self._history[name]
        stacked = {
            key: np.stack([frame[key] for frame in frames])
            for key in (
                "joint_positions",
                "joint_velocities",
                "orientation",
                "accelerometer",
                "gyro",
                "gravity",
                "filter_state",
                "velocity",
            )
        }
        origin: FloatArray = self.data.xpos[player.root_body]
        to_local: FloatArray = self.data.xmat[player.root_body].reshape(3, 3).T
        others = [other for other in self.players.values() if other is not player]

        def position(point: FloatArray) -> FloatArray:
            return (to_local @ (point - origin))[:2]

        def velocity(body: int) -> FloatArray:
            return (to_local @ self._linear_velocity(body))[:2]

        return {
            **stacked,
            "ball_position": position(self.data.xpos[self._ball]),
            "ball_velocity": velocity(self._ball),
            "others_position": np.array(
                [position(self.data.xpos[o.root_body]) for o in others]
            ).reshape(-1, 2),
            "others_velocity": np.array([velocity(o.root_body) for o in others]).reshape(-1, 2),
            "goal_left": position(self.data.site_xpos[self._goals[0]]),
            "goal_right": position(self.data.site_xpos[self._goals[1]]),
        }

    def _frame(self, player: Player) -> dict[str, FloatArray]:
        """The per-step quantities that observations stack over time."""
        sensors = self.data.sensordata
        imu_to_world = self.data.site_xmat[player.imu_site].reshape(3, 3)
        root_to_world = self.data.xmat[player.root_body].reshape(3, 3)
        return {
            "joint_positions": self.data.qpos[player.joint_qpos].copy(),
            "joint_velocities": self.data.qvel[player.joint_dofs].copy(),
            "orientation": self.data.xquat[player.root_body].copy(),
            "accelerometer": sensors[player.accelerometer : player.accelerometer + 3].copy(),
            "gyro": sensors[player.gyro : player.gyro + 3].copy(),
            "gravity": imu_to_world.T @ np.array([0.0, 0.0, -1.0]),
            "filter_state": self._filter_state[player.controls].copy(),
            "velocity": (root_to_world.T @ self._linear_velocity(player.root_body))[:2],
        }

    def _linear_velocity(self, body: int) -> FloatArray:
        """World-frame linear velocity of a body's frame origin."""
        velocity = np.zeros(6)
        # XBODY is the body frame; BODY would be its centre-of-mass frame.
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0
        )
        return velocity[3:]
