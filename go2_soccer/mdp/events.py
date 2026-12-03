"""Start-of-episode placement for the v1 game: robot, ball and cones placed together without overlap."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv


def _uniform(n: int, k: int, area: tuple[tuple[float, float], tuple[float, float]], device) -> torch.Tensor:
    """``k`` uniform candidate points per environment in a rectangle ((x_min, x_max), (y_min, y_max))."""
    low = torch.tensor([area[0][0], area[1][0]], device=device)
    high = torch.tensor([area[0][1], area[1][1]], device=device)
    return low + (high - low) * torch.rand(n, k, 2, device=device)


def _pick(candidates: torch.Tensor, placed: list[tuple[torch.Tensor, float]]) -> torch.Tensor:
    """Per environment, the first candidate that keeps its minimum distance to everything placed.

    ``candidates`` is (n, k, 2); ``placed`` lists (positions (n, 2), minimum distance). Taking the first
    valid of independent uniform candidates is rejection sampling, so the result is uniform over the
    free area. If no candidate is valid (rare), the one with the most room is taken.
    """
    n, k, _ = candidates.shape
    margin = torch.full((n, k), float("inf"), device=candidates.device)
    for pos, min_dist in placed:
        margin = torch.minimum(margin, (candidates - pos.unsqueeze(1)).norm(dim=-1) - min_dist)
    valid = margin >= 0.0
    index = torch.where(valid.any(dim=1), valid.float().argmax(dim=1), margin.argmax(dim=1))
    return candidates[torch.arange(n, device=candidates.device), index]


def reset_soccer_layout(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    robot_area: tuple[tuple[float, float], tuple[float, float]],
    ball_area: tuple[tuple[float, float], tuple[float, float]],
    cone_area: tuple[tuple[float, float], tuple[float, float]],
    cone_names: tuple[str, ...],
    min_robot_ball: float,
    min_robot_cone: float,
    min_ball_cone: float,
    min_cone_cone: float,
    num_candidates: int = 32,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
):
    """Place the robot (any heading), the ball and the cones at random, at rest, in the field frame.

    The robot is placed first, then the ball, then the cones one by one, each uniformly over the part of
    its area that keeps the minimum distances to what is already placed.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    n, device = len(env_ids), env.device
    origins = env.scene.env_origins[env_ids]

    robot_xy = _uniform(n, 1, robot_area, device)[:, 0]
    ball_xy = _pick(_uniform(n, num_candidates, ball_area, device), [(robot_xy, min_robot_ball)])
    placed = [(robot_xy, min_robot_cone), (ball_xy, min_ball_cone)]
    cones_xy = []
    for _ in cone_names:
        xy = _pick(_uniform(n, num_candidates, cone_area, device), placed)
        cones_xy.append(xy)
        placed.append((xy, min_cone_cone))

    # robot: default height and posture, random heading, at rest
    pose = robot.data.default_root_pose.torch[env_ids].clone()
    pose[:, 0:2] = origins[:, 0:2] + robot_xy
    pose[:, 2] += origins[:, 2]
    yaw = (2.0 * torch.rand(n, device=device) - 1.0) * torch.pi
    zeros = torch.zeros_like(yaw)
    pose[:, 3:7] = math_utils.quat_mul(pose[:, 3:7], math_utils.quat_from_euler_xyz(zeros, zeros, yaw))
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch[env_ids], env_ids=env_ids)

    # ball: on the ground, at rest
    pose = ball.data.default_root_pose.torch[env_ids].clone()
    pose[:, 0:2] = origins[:, 0:2] + ball_xy
    pose[:, 2] += origins[:, 2]
    ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    ball.write_root_velocity_to_sim_index(root_velocity=ball.data.default_root_vel.torch[env_ids], env_ids=env_ids)

    # cones: fixed bodies, only moved here
    for name, xy in zip(cone_names, cones_xy):
        cone: RigidObject = env.scene[name]
        pose = cone.data.default_root_pose.torch[env_ids].clone()
        pose[:, 0:2] = origins[:, 0:2] + xy
        pose[:, 2] += origins[:, 2]
        cone.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
