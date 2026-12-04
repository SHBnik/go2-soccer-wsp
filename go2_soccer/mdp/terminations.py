"""Rules of the game: when is it a goal, when is the ball out."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .. import field

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def _pos_in_field_frame(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Root position of an asset in the environment (field) frame [m]."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_pos_w.torch - env.scene.env_origins


def goal_scored(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg = SceneEntityCfg("ball")) -> torch.Tensor:
    """True once the centre of the ball has crossed the goal line between the posts, under the bar."""
    pos = _pos_in_field_frame(env, ball_cfg)
    over_line = pos[:, 0] > field.HALF_LENGTH
    between_posts = pos[:, 1].abs() < field.HALF_GOAL
    under_bar = pos[:, 2] < field.GOAL_HEIGHT
    return over_line & between_posts & under_bar


def ball_out_of_field(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg = SceneEntityCfg("ball")) -> torch.Tensor:
    """True once the centre of the ball has left the field anywhere other than through the goal."""
    pos = _pos_in_field_frame(env, ball_cfg)
    outside = (pos[:, 0].abs() > field.HALF_LENGTH) | (pos[:, 1].abs() > field.HALF_WIDTH)
    return outside & ~goal_scored(env, ball_cfg)


def ball_in_goal(
    env: ManagerBasedRLEnv,
    goal_x: float,
    half_width: float,
    height: float = field.GOAL_HEIGHT,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """True once the centre of the ball has crossed the goal line at ``x = goal_x`` between the posts.

    ``goal_x`` is +3 for the goal at the far end and -3 for the goal at the near end.
    """
    pos = _pos_in_field_frame(env, ball_cfg)
    side = 1.0 if goal_x > 0.0 else -1.0
    over_line = side * pos[:, 0] > side * goal_x
    between_posts = pos[:, 1].abs() < half_width
    under_bar = pos[:, 2] < height
    return over_line & between_posts & under_bar


def ball_out_of_play(
    env: ManagerBasedRLEnv,
    goal_half_width: float,
    height: float = field.GOAL_HEIGHT,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    half_length: float = field.HALF_LENGTH,
    half_width: float = field.HALF_WIDTH,
) -> torch.Tensor:
    """True once the centre of the ball has left the field other than through one of the two goals.

    ``half_length`` and ``half_width`` are the field's (default: v0's and v1's 6 m x 4 m).
    """
    pos = _pos_in_field_frame(env, ball_cfg)
    outside = (pos[:, 0].abs() > half_length) | (pos[:, 1].abs() > half_width)
    through_a_goal = (pos[:, 0].abs() > half_length) & (pos[:, 1].abs() < goal_half_width) & (pos[:, 2] < height)
    return outside & ~through_a_goal


def robot_over_line(
    env: ManagerBasedRLEnv, line_x: float, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """True once the robot's base (the centre of its trunk) is past the line ``x = line_x``."""
    robot: Articulation = env.scene[robot_cfg.name]
    return robot.data.root_pos_w.torch[:, 0] - env.scene.env_origins[:, 0] > line_x


def ball_short(
    env: ManagerBasedRLEnv, line_x: float, reach: float, ball_cfg: SceneEntityCfg = SceneEntityCfg("ball")
) -> torch.Tensor:
    """True once the ball is out of the robot's reach past the line and will stop before the goal line.

    A free ball slows as ``v0 * exp(-ball_drag * t)`` and so still travels ``v / ball_drag`` metres.
    If that does not take it to the goal line, nothing more can happen in the episode. Never true when
    the rolling resistance is switched off (``ball_drag = 0``).
    """
    drag = float(env.cfg.ball_drag)
    if drag <= 0.0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    ball: RigidObject = env.scene[ball_cfg.name]
    pos = _pos_in_field_frame(env, ball_cfg)
    vx = ball.data.root_lin_vel_w.torch[:, 0]
    out_of_reach = pos[:, 0] > line_x + reach
    stops_at_x = pos[:, 0] + vx.clamp_min(0.0) / drag
    return out_of_reach & (stops_at_x < field.HALF_LENGTH)


def robot_out_of_bounds(
    env: ManagerBasedRLEnv,
    margin: float = 1.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    half_length: float = field.HALF_LENGTH,
    half_width: float = field.HALF_WIDTH,
) -> torch.Tensor:
    """True once the robot is more than ``margin`` [m] outside the field.

    The robot may step over the lines (it has to, to get behind a ball near a line), but not wander off.
    ``half_length`` and ``half_width`` are the field's (default: v0's and v1's 6 m x 4 m).
    """
    robot: Articulation = env.scene[robot_cfg.name]
    pos = robot.data.root_pos_w.torch - env.scene.env_origins
    return (pos[:, 0].abs() > half_length + margin) | (pos[:, 1].abs() > half_width + margin)
