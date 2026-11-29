"""Turn saved policies into metrics and a video, without a display.

    uv run python -m simulation.evaluate commands --walk WALK_FOLDER
    uv run python -m simulation.evaluate square --walk WALK_FOLDER
    uv run python -m simulation.evaluate get_up --get-up GET_UP_FOLDER
    uv run python -m simulation.evaluate to_ball --walk WALK_FOLDER --get-up GET_UP_FOLDER

Each run writes ``<output>/<scenario>.json`` (the metrics) and
``<output>/<scenario>.mp4``. Nothing here is used during training: this loads
finished policies, runs them in ``SoccerEnv``, and renders offscreen.

On Linux without a display, set ``MUJOCO_GL=egl`` (or ``osmesa``).

Scenarios
    commands  The fixed set of walking commands used to compare simulators:
              speed achieved against speed commanded, and falls.
    square    Walk the sides of a square with 90 degree turns in between.
    get_up    Start lying in the get-up policy's start pose and stand up.
    to_ball   Stand up if a get-up policy is given, then walk to the ball.

The scripted steering in ``square`` and ``to_ball`` is a few lines of
bang-bang logic on top of the walking policy's velocity command. It stands in
for the soccer policy of the third iteration and is not meant to be good.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np

from .soccer_env import FloatArray, Placement, SoccerEnv
from .toddlerbot_policy import PolicyController, ToddlerBotPolicy, policy_config, yaw

FALLEN = 0.5  # upright() below this counts as a fall
STANDING = 0.95  # upright() above this, at standing height, counts as up
VIDEO_FPS = 25

# m/s. The pretrained walk takes this command at any moment; at 0.075 it
# falls when the command arrives at the wrong point of its gait cycle.
FORWARD_SPEED = 0.05
TURN_RATE = 0.5  # rad/s
AIM_TOLERANCE = 0.3  # rad; steer by turning on the spot beyond this bearing

# The commands of the stage 1 baseline (forward, lateral, turn).
COMMANDS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    (0.05, 0.0, 0.0),
    (0.075, 0.0, 0.0),
    (0.1, 0.0, 0.0),
    (-0.05, 0.0, 0.0),
    (0.0, 0.05, 0.0),
    (0.0, 0.0, 0.5),
)


class Episode:
    """One robot in one environment, with a video recorder and a fall check.

    Scenarios drive it with ``start`` (choose a policy) and ``step`` (advance
    one control step under a walking command).
    """

    def __init__(self, placement: Placement, video: Path | None, size: tuple[int, int]) -> None:
        self.env = SoccerEnv(policy_config([placement]))
        self.name = next(iter(self.env.players))
        self.player = self.env.players[self.name]
        # Time of the first fall: upright() dropping below FALLEN after the
        # robot has been up, so starting on the ground is not a fall.
        self.fell_at: float | None = None
        self._has_been_up = False
        self._controller: PolicyController | None = None
        self._rng = np.random.default_rng(0)
        self._standing_height = self.root()[2]
        self._renderer: Any = None
        self._writer: Any = None
        if video is not None:
            width, height = size
            self._renderer = mujoco.Renderer(self.env.model, height, width)
            self._writer = imageio.get_writer(video, fps=VIDEO_FPS, macro_block_size=1)
            self._camera = mujoco.MjvCamera()
            self._camera.distance = 3.5 * self._standing_height + 0.6
            self._camera.azimuth, self._camera.elevation = 140.0, -18.0
            self._camera.lookat[:] = self.root()[:3]
        self._frame_every = round(1 / (VIDEO_FPS * self.env.control_dt))
        self._steps = 0

    def root(self) -> FloatArray:
        """Root position and orientation: x y z, then w x y z."""
        start = self.player.root_qpos
        return np.array(self.env.data.qpos[start : start + 7])

    @property
    def time(self) -> float:
        return float(self.env.data.time)

    @property
    def heading(self) -> float:
        return yaw(self.root()[3:])

    @property
    def is_up(self) -> bool:
        tall_enough = self.root()[2] > 0.9 * self._standing_height
        return self.env.upright(self.name) > STANDING and bool(tall_enough)

    @property
    def policy(self) -> ToddlerBotPolicy:
        assert self._controller is not None and self._controller.policies is not None
        return self._controller.policies[self.name]

    def start(self, folder: Path) -> None:
        """Hand the robot to a policy; it takes over on the next ``step``."""
        self._controller = PolicyController(folder)

    def step(self, command: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        assert self._controller is not None, "call start() first"
        self._controller.command = tuple(command)
        before = self.time
        self._controller(self.env, self._rng)
        self._has_been_up = self._has_been_up or self.is_up
        if self._has_been_up and self.fell_at is None and self.env.upright(self.name) < FALLEN:
            self.fell_at = self.time
        # A controller's first call also runs its settling period; one frame
        # per elapsed frame time keeps the video in real time.
        elapsed = round((self.time - before) / self.env.control_dt)
        for _ in range(elapsed):
            self._steps += 1
            if self._renderer is not None and self._steps % self._frame_every == 0:
                self._capture()

    def _capture(self) -> None:
        # Follow the robot smoothly, and stay at torso height when it lies down.
        target = self.root()[:3]
        target[2] = 0.6 * self._standing_height
        self._camera.lookat[:] += 0.1 * (target - self._camera.lookat)
        self._renderer.update_scene(self.env.data, self._camera)
        self._writer.append_data(self._renderer.render())

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._renderer.close()


def wrap(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def turn_to(episode: Episode, heading: float, timeout: float = 20.0) -> None:
    """Turn on the spot until the robot faces a world heading."""
    deadline = episode.time + timeout
    while abs(error := wrap(heading - episode.heading)) > 0.1 and episode.time < deadline:
        if episode.fell_at is not None:
            return
        episode.step((0.0, 0.0, TURN_RATE if error > 0 else -TURN_RATE))
    episode.policy.hold_current_heading()


def commands(
    walk: Path, get_up: Path | None, make: Callable[[Placement], Episode]
) -> dict[str, Any]:
    """Speed achieved for each baseline command, over 15 s after a 2 s run-in."""
    rows = []
    for command in COMMANDS:
        episode = make(Placement("toddlerbot", -1.0, 0.0))
        episode.start(walk)
        track = []
        for _ in range(round(17.0 / episode.env.control_dt)):
            episode.step(command)
            track.append((episode.time, *episode.root()[:2], episode.heading))
            if episode.fell_at is not None:
                break
        episode.close()
        times, x, y, heading = np.array(track).T
        measured = times >= times[0] + 2.0
        row: dict[str, Any] = {"command": command, "fell_at_s": episode.fell_at}
        if episode.fell_at is None:
            span = times[measured][-1] - times[measured][0]
            # Robots start facing +x, so world x is forward and y is left.
            row["forward_m_s"] = float((x[measured][-1] - x[measured][0]) / span)
            row["lateral_m_s"] = float((y[measured][-1] - y[measured][0]) / span)
            turned = np.unwrap(heading)[measured]
            row["turn_rad_s"] = float((turned[-1] - turned[0]) / span)
            if command[2] == 0:
                row["speed_error_m_s"] = float(
                    np.hypot(row["forward_m_s"] - command[0], row["lateral_m_s"] - command[1])
                )
        rows.append(row)
    upright = [row for row in rows if row["fell_at_s"] is None]
    errors = [row["speed_error_m_s"] for row in upright if "speed_error_m_s" in row]
    return {
        "commands": rows,
        "fall_rate": 1 - len(upright) / len(rows),
        "mean_speed_error_m_s": float(np.mean(errors)),
    }


def square(walk: Path, get_up: Path | None, make: Callable[[Placement], Episode]) -> dict[str, Any]:
    """Four 0.4 m sides with left turns; reports how far from the start it ends."""
    side = 0.4
    episode = make(Placement("toddlerbot", -1.2, -0.6))
    episode.start(walk)
    episode.step()
    start, heading = episode.root()[:2], episode.heading
    corners = []
    for _ in range(4):
        corner = episode.root()[:2]
        deadline = episode.time + 4 * side / FORWARD_SPEED
        while np.linalg.norm(episode.root()[:2] - corner) < side and episode.time < deadline:
            if episode.fell_at is not None:
                break
            episode.step((FORWARD_SPEED, 0.0, 0.0))
        heading = wrap(heading + np.pi / 2)
        turn_to(episode, heading)
        corners.append(episode.root()[:2].tolist())
    episode.close()
    return {
        "side_m": side,
        "fell_at_s": episode.fell_at,
        "duration_s": episode.time,
        "closure_error_m": float(np.linalg.norm(episode.root()[:2] - start)),
        "corners": corners,
    }


def stand_up(episode: Episode, get_up: Path) -> float | None:
    """Run a get-up to its end; return the time at which the robot was up."""
    episode.start(get_up)
    episode.step()
    began, up_at = episode.time, None
    while not episode.policy.done:
        episode.step()
        if up_at is None and episode.is_up:
            up_at = episode.time - began
    return up_at if episode.is_up else None


def get_up_scenario(
    walk: Path | None, get_up: Path | None, make: Callable[[Placement], Episode]
) -> dict[str, Any]:
    """Get up from the policy's own start pose, then stand for 2 s."""
    assert get_up is not None
    episode = make(Placement("toddlerbot", -1.0, 0.0))
    up_at = stand_up(episode, get_up)
    for _ in range(round(2.0 / episode.env.control_dt)):
        episode.step()
    episode.close()
    return {"success": up_at is not None and episode.is_up, "time_to_stand_s": up_at}


def to_ball(
    walk: Path, get_up: Path | None, make: Callable[[Placement], Episode]
) -> dict[str, Any]:
    """Walk to the ball from 1.3 m away and 27 degrees off; get up first if asked."""
    episode = make(Placement("toddlerbot", -1.2, -0.6))
    result: dict[str, Any] = {}
    if get_up is not None:
        result["time_to_stand_s"] = stand_up(episode, get_up)
    episode.start(walk)
    episode.step()
    began = episode.time
    reach = episode.env.pitch.ball_radius + 0.12  # ball centre to torso, about a foot length
    ball = episode.env.model.body("ball").id
    turning = False
    while episode.fell_at is None and episode.time < began + 60.0:
        offset = episode.env.data.xpos[ball][:2] - episode.root()[:2]
        if np.linalg.norm(offset) < reach:
            result["time_to_ball_s"] = episode.time - began
            break
        bearing = wrap(float(np.arctan2(offset[1], offset[0])) - episode.heading)
        # Turn on the spot until roughly facing the ball, then walk straight.
        if abs(bearing) > (0.1 if turning else AIM_TOLERANCE):
            turning = True
            episode.step((0.0, 0.0, TURN_RATE if bearing > 0 else -TURN_RATE))
        else:
            if turning:
                episode.policy.hold_current_heading()
            turning = False
            episode.step((FORWARD_SPEED, 0.0, 0.0))
    for _ in range(round(1.0 / episode.env.control_dt)):
        episode.step()
    episode.close()
    return {**result, "reached_ball": "time_to_ball_s" in result, "fell_at_s": episode.fell_at}


SCENARIOS: dict[str, Callable[..., dict[str, Any]]] = {
    "commands": commands,
    "square": square,
    "get_up": get_up_scenario,
    "to_ball": to_ball,
}


def evaluate(
    scenario: str,
    walk: Path | None,
    get_up: Path | None,
    output: Path,
    video: bool = True,
    size: tuple[int, int] = (960, 540),
) -> dict[str, Any]:
    """Run one scenario and write its metrics and, unless disabled, its video."""
    if scenario != "get_up" and walk is None:
        raise ValueError(f"scenario {scenario!r} needs a walking policy")
    if scenario == "get_up" and get_up is None:
        raise ValueError("scenario 'get_up' needs a get-up policy")
    output.mkdir(parents=True, exist_ok=True)
    episodes: list[Episode] = []

    def make(placement: Placement) -> Episode:
        # A scenario with several episodes puts each in its own video file.
        suffix = f"_{len(episodes)}" if scenario == "commands" else ""
        path = output / f"{scenario}{suffix}.mp4" if video else None
        episodes.append(Episode(placement, path, size))
        return episodes[-1]

    metrics = {
        "scenario": scenario,
        "walk_policy": walk.name if walk else None,
        "get_up_policy": get_up.name if get_up else None,
        **SCENARIOS[scenario](walk, get_up, make),
    }
    (output / f"{scenario}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--walk", type=Path, metavar="FOLDER", help="walking policy folder")
    parser.add_argument("--get-up", type=Path, metavar="FOLDER", help="get-up policy folder")
    parser.add_argument("--output", type=Path, default=Path("results/eval"))
    parser.add_argument("--no-video", action="store_true", help="metrics only")
    args = parser.parse_args()
    try:
        metrics = evaluate(args.scenario, args.walk, args.get_up, args.output, not args.no_video)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(metrics, indent=2))
    print(f"written to {args.output}/")


if __name__ == "__main__":
    main()
