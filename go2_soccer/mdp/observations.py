"""Observations of the decision network.

Everything is expressed in the robot's heading frame: x forward, y left, rotated about the vertical
only (roll and pitch of the trunk are ignored), with the origin at the robot's base.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .. import field

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def _to_heading_frame(robot: Articulation, vec_w: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vectors into the robot's heading frame and keep (x, y)."""
    return math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_quat_w.torch), vec_w)[:, :2]


def _field_point_w(env: ManagerBasedRLEnv, xy: tuple[float, float]) -> torch.Tensor:
    """World position of a point given in the environment (field) frame, at ground height."""
    point = env.scene.env_origins.clone()
    point[:, 0] += xy[0]
    point[:, 1] += xy[1]
    return point


def ball_pos_b(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """Ball position relative to the robot, heading frame, (x, y) [m]."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    return _to_heading_frame(robot, ball.data.root_pos_w.torch - robot.data.root_pos_w.torch)


def ball_vel_b(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """Ball velocity over the ground, expressed in the robot's heading frame, (x, y) [m/s]."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    return _to_heading_frame(robot, ball.data.root_lin_vel_w.torch)


def goal_posts_b(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Positions of the two goal posts relative to the robot, heading frame [m].

    Returns (left x, left y, right x, right y). Two posts rather than the goal centre, so the
    network can tell which way the goal faces and not only how far away it is.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    robot_pos_w = robot.data.root_pos_w.torch
    left = _to_heading_frame(robot, _field_point_w(env, field.GOAL_POST_LEFT) - robot_pos_w)
    right = _to_heading_frame(robot, _field_point_w(env, field.GOAL_POST_RIGHT) - robot_pos_w)
    return torch.cat([left, right], dim=-1)


def field_points_b(
    env: ManagerBasedRLEnv,
    points: tuple[tuple[float, float], ...],
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positions of fixed field points (given in the field frame) relative to the robot, heading frame [m].

    Returns (x0, y0, x1, y1, ...) in the order of ``points``.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    robot_pos_w = robot.data.root_pos_w.torch
    return torch.cat([_to_heading_frame(robot, _field_point_w(env, p) - robot_pos_w) for p in points], dim=-1)


def objects_pos_b(
    env: ManagerBasedRLEnv,
    asset_names: tuple[str, ...],
    sort_by_distance: bool = True,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positions of scene objects relative to the robot, heading frame, (x0, y0, x1, y1, ...) [m].

    With ``sort_by_distance`` the nearest object comes first, so the first slots always hold the
    objects most likely to be in the way, whichever of them that is.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    robot_pos_w = robot.data.root_pos_w.torch
    rel = torch.stack(
        [_to_heading_frame(robot, env.scene[name].data.root_pos_w.torch - robot_pos_w) for name in asset_names], dim=1
    )
    if sort_by_distance:
        order = rel.norm(dim=-1).argsort(dim=1)
        rel = torch.gather(rel, 1, order.unsqueeze(-1).expand(-1, -1, 2))
    return rel.reshape(rel.shape[0], -1)


def distance_behind_line(
    env: ManagerBasedRLEnv, line_x: float, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """How far the robot's base is behind the line ``x = line_x``, along the field's x axis [m].

    Positive while the robot is on its own side, zero on the line.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    x = robot.data.root_pos_w.torch[:, 0] - env.scene.env_origins[:, 0]
    return (line_x - x).unsqueeze(-1)


def base_lin_vel_xy(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Robot base velocity in its own frame, (forward, sideways) [m/s]."""
    robot: Articulation = env.scene[robot_cfg.name]
    return robot.data.root_lin_vel_b.torch[:, :2]


def base_ang_vel_z(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Robot turning rate about the vertical [rad/s]."""
    robot: Articulation = env.scene[robot_cfg.name]
    return robot.data.root_ang_vel_b.torch[:, 2:3]


def last_walk_command(env: ManagerBasedRLEnv, action_name: str = "walk_command") -> torch.Tensor:
    """The walking command of the previous step, after clamping (forward, sideways, turning)."""
    return env.action_manager.get_term(action_name).processed_actions
