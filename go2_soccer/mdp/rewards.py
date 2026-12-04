"""Rewards of the Go2 soccer task.

Isaac Lab multiplies every reward term by the step duration. The dense terms below are rates
(metres per second), so their sum over an episode is a distance in metres times the weight. The
one-off terms divide by the step duration, so they pay exactly their weight once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase

from .. import field

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def ball_velocity_to_goal(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    goal: tuple[float, float] = field.GOAL_CENTER,
) -> torch.Tensor:
    """Speed of the ball towards the centre of the goal [m/s] (negative when it moves away).

    Summed over an episode this is how much closer to the goal the ball got, so it cannot be
    collected twice by moving the ball back and forth. ``goal`` is the centre of the goal mouth in the
    field frame (default: v0's and v1's goal).
    """
    ball: RigidObject = env.scene[ball_cfg.name]
    ball_pos = ball.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    goal = torch.tensor(goal, device=env.device)
    to_goal = goal - ball_pos
    to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (ball.data.root_lin_vel_w.torch[:, :2] * to_goal).sum(dim=-1)


def robot_approach_ball(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """Rate at which the gap between robot and ball closes [m/s] (negative when it opens).

    Summed over an episode this is the starting gap minus the final gap. Kicking the ball ahead
    opens the gap and costs a little here, which the ball-to-goal term more than pays back.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    to_ball = ball.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
    to_ball = to_ball / to_ball.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    closing_velocity = robot.data.root_lin_vel_w.torch[:, :2] - ball.data.root_lin_vel_w.torch[:, :2]
    return (closing_velocity * to_ball).sum(dim=-1)


class approach_kick_spot(ManagerTermBase):
    """Rate at which the robot closes on the spot behind the ball, as seen from the goal [m/s].

    The spot lies ``behind`` metres from the ball on the line from the goal centre through the ball
    (and ``left`` metres to the left of that line): where the robot has to be to push, or kick, the
    ball at the goal. Paid as the per-step decrease of the
    distance, so summed over an episode it is the starting distance minus the final one: walking
    around the ball costs nothing in the end, and it cannot be farmed.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = torch.zeros(env.num_envs, device=env.device)

    def _distance(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        params = self.cfg.params
        robot: Articulation = env.scene[params.get("robot_name", "robot")]
        ball: RigidObject = env.scene[params.get("ball_name", "ball")]
        origins = env.scene.env_origins[:, :2]
        ball_xy = ball.data.root_pos_w.torch[:, :2] - origins
        goal = torch.tensor(params.get("goal", field.GOAL_CENTER), device=env.device)
        to_goal = goal - ball_xy
        to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        left = torch.stack([-to_goal[:, 1], to_goal[:, 0]], dim=-1)
        spot = ball_xy - params.get("behind", 0.45) * to_goal + params.get("left", 0.0) * left
        return (robot.data.root_pos_w.torch[:, :2] - origins - spot).norm(dim=-1)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._prev[env_ids] = self._distance(self._env)[env_ids]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        goal: tuple[float, float] = field.GOAL_CENTER,
        behind: float = 0.45,
        left: float = 0.0,
        max_rate: float = 3.0,
        robot_name: str = "robot",
        ball_name: str = "ball",
    ) -> torch.Tensor:
        distance = self._distance(env)
        rate = ((self._prev - distance) / env.step_dt).clamp(-max_rate, max_rate)
        self._prev = distance
        return rate


def termination_bonus(env: ManagerBasedRLEnv, term_name: str) -> torch.Tensor:
    """One-off reward on the step the named termination fires. Pays exactly the term's weight."""
    return env.termination_manager.get_term(term_name).float() / env.step_dt


def walk_command_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Squared change of the raw action since the previous step (keeps the commands smooth)."""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)


class goal_rate_metric(ManagerTermBase):
    """Log the share of finished episodes that ended with a goal as ``Metrics/goal_rate``.

    Pays no reward; it only reads the ``goal_scored`` termination when episodes are reset.
    """

    def reset(self, env_ids: torch.Tensor) -> None:
        scored = self._env.termination_manager.get_term("goal_scored")[env_ids]
        self._env.extras.setdefault("log", {})["Metrics/goal_rate"] = scored.float().mean()

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return torch.zeros(env.num_envs, device=env.device)
