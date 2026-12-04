"""Kicking with the right front leg: who touches the ball, the kick schedule of the low-level task, and its rewards.

Used by the two stages of the kicking experiment:

* Stage 1 (``Go2-Kick-Walk-v0``): the walking policy learns, on top of walking, to kick the ball with its
  right front leg when its "kick" input is on. :class:`KickCommand` schedules the kicks and places the ball.
* Stage 2 (``Go2-Soccer-Kick-v0``): the decision network decides when to kick. The touch detector is shared.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from .. import field

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

##
# Touch detection
##

LEGS = ("FL", "FR", "RL", "RR")
SEGMENT_NAMES = ("FL_upper", "FL_lower", "FR_upper", "FR_lower", "RL_upper", "RL_lower", "RR_upper", "RR_lower", "trunk")
"""The robot parts the detector tells apart: each leg's upper and lower half, and the trunk."""
KICK_SEGMENTS = (2, 3)
"""Indices of the right front leg in :data:`SEGMENT_NAMES`."""
OTHER_SEGMENTS = tuple(i for i in range(len(SEGMENT_NAMES)) if i not in KICK_SEGMENTS)
SEGMENT_RADII = (0.035, 0.025) * 4 + (0.065,)
"""Radius of the capsule around each part [m]."""
CALF_LENGTH = 0.213
"""Knee to foot centre of the Go2 [m], used if the foot is not a separate body."""
TRUNK_BACK, TRUNK_FRONT = 0.19, 0.26
"""Extent of the trunk capsule behind and in front of the base origin [m] (the front includes the head)."""


def _point_segment_distance(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance from points ``p`` (..., 3) to segments ``a``-``b`` (..., 3)."""
    ab = b - a
    t = ((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)
    closest = a + t.clamp(0.0, 1.0).unsqueeze(-1) * ab
    return (p - closest).norm(dim=-1)


class BallTouchDetector:
    """Tells which part of the robot touches the ball, from geometry alone (works on any physics backend).

    Each leg half and the trunk are capsules. A part touches the ball when its surface is within
    ``near_tolerance`` of the ball's. Contacts shorter than the update interval are caught by the ball's
    velocity: a sudden change of its horizontal velocity is put down to the nearest part, if that part
    is within ``jump_reach``.
    """

    def __init__(
        self,
        robot: Articulation,
        ball_radius: float,
        near_tolerance: float = 0.02,
        jump_speed: float = 0.3,
        jump_reach: float = 0.08,
    ):
        names = list(robot.body_names)
        self._thigh = [names.index(f"{leg}_thigh") for leg in LEGS]
        self._calf = [names.index(f"{leg}_calf") for leg in LEGS]
        has_feet = all(f"{leg}_foot" in names for leg in LEGS)
        self._foot = [names.index(f"{leg}_foot") for leg in LEGS] if has_feet else None
        self._base = names.index("base")
        self.device = robot.device
        self._radii = torch.tensor(SEGMENT_RADII, device=self.device)
        self.ball_radius = ball_radius
        self.near_tolerance = near_tolerance
        self.jump_speed = jump_speed
        self.jump_reach = jump_reach

    def gaps(self, robot: Articulation, ball_pos_w: torch.Tensor) -> torch.Tensor:
        """Surface distance between the ball and each part [m], shape (num_envs, 9). Negative = overlap."""
        a, b = self.segments(robot)
        dist = _point_segment_distance(ball_pos_w.unsqueeze(1), a, b)
        return dist - self.ball_radius - self._radii

    @property
    def radii(self) -> torch.Tensor:
        """Capsule radius of each part [m], shape (9,)."""
        return self._radii

    def segments(self, robot: Articulation) -> tuple[torch.Tensor, torch.Tensor]:
        """End points of the axis of each part's capsule, world frame, each of shape (num_envs, 9, 3)."""
        pos = robot.data.body_pos_w.torch
        quat = robot.data.body_quat_w.torch
        n = pos.shape[0]
        thigh = pos[:, self._thigh]
        calf = pos[:, self._calf]
        if self._foot is not None:
            foot = pos[:, self._foot]
        else:
            down = torch.tensor([0.0, 0.0, -CALF_LENGTH], device=self.device).expand(n * len(LEGS), 3)
            foot = calf + math_utils.quat_apply(quat[:, self._calf].reshape(-1, 4), down).reshape(n, len(LEGS), 3)
        base_pos = pos[:, self._base]
        forward = math_utils.quat_apply(
            quat[:, self._base], torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(n, 3)
        )
        starts, ends = [], []
        for leg in range(len(LEGS)):
            starts += [thigh[:, leg], calf[:, leg]]
            ends += [calf[:, leg], foot[:, leg]]
        starts.append(base_pos - TRUNK_BACK * forward)
        ends.append(base_pos + TRUNK_FRONT * forward)
        return torch.stack(starts, dim=1), torch.stack(ends, dim=1)

    def touches(self, gaps: torch.Tensor, ball_vel_xy: torch.Tensor, prev_ball_vel_xy: torch.Tensor) -> torch.Tensor:
        """Which parts touch the ball now, shape (num_envs, 9), bool."""
        touched = gaps < self.near_tolerance
        jump = (ball_vel_xy - prev_ball_vel_xy).norm(dim=-1) > self.jump_speed
        min_gap, nearest = gaps.min(dim=1)
        attributed = jump & (min_gap < self.jump_reach)
        rows = torch.arange(gaps.shape[0], device=gaps.device)
        touched[rows, nearest] |= attributed
        return touched


##
# Stage 1: kick schedule of the low-level task
##

IDLE, APPROACH, KICK, FOLLOW = 0, 1, 2, 3
"""Phases of a kick cycle."""


class KickCommand(CommandTerm):
    """Schedules kicks for the low-level task and keeps track of what touches the ball.

    Each environment repeats a cycle:

    1. **idle**: ordinary walking commands; the ball is parked far away.
    2. **approach**: a slow straight walk (``approach_speed``), as when walking up to a ball.
    3. **kick**: the walking command is zero, the kick input is on, and the ball is put down at rest in
       front of the right front foot. The phase input goes from 0 to 1 over ``kick_time``.
    4. **follow**: the walking command stays zero, the kick input is off, the ball rolls.

    The command is ``(kick_on, kick_phase)``. During the kick and follow phases the walking command of
    ``velocity_command_name`` is overridden.
    """

    cfg: KickCommandCfg

    def __init__(self, cfg: KickCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.ball: RigidObject = env.scene[cfg.ball_name]
        n, dev = self.num_envs, self.device
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.phase_time = torch.zeros(n, device=dev)
        self.idle_duration = torch.zeros(n, device=dev)
        self.approach_speed = torch.zeros(n, device=dev)
        self.kick_dir = torch.zeros(n, 2, device=dev)
        # per kick: decided by a hit of the right front leg, or by a foul
        self.hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fouled = torch.zeros(n, dtype=torch.bool, device=dev)
        # events of the current step, read by the rewards
        self.hit_now = torch.zeros(n, dtype=torch.bool, device=dev)
        self.foul_now = torch.zeros(n, dtype=torch.bool, device=dev)
        self.whiff_now = torch.zeros(n, dtype=torch.bool, device=dev)
        self.rf_gap = torch.zeros(n, device=dev)
        self.rf_gap_closing = torch.zeros(n, device=dev)
        # totals since the start, for evaluation
        self.total_kicks = torch.zeros(n, dtype=torch.long, device=dev)
        self.total_hits = torch.zeros(n, dtype=torch.long, device=dev)
        self.total_fouls = torch.zeros(n, dtype=torch.long, device=dev)
        self.total_whiffs = torch.zeros(n, dtype=torch.long, device=dev)
        self.hit_ball_speed = torch.zeros(n, device=dev)
        """Best ball speed along the kick direction during the current kick's window [m/s]."""
        self.kick_speeds: list[torch.Tensor] = []
        """Per finished kick with a hit: (forward speed, sideways speed) of the ball, for evaluation."""
        self.hit_ball_lateral = torch.zeros(n, device=dev)
        self._command = torch.zeros(n, 2, device=dev)
        self._prev_ball_vel = torch.zeros(n, 2, device=dev)
        self._touch_step = -1
        self.detector: BallTouchDetector | None = None

    def __str__(self) -> str:
        return "KickCommand: (kick_on, kick_phase), kicks with the right front leg"

    @property
    def command(self) -> torch.Tensor:
        return self._command

    # -- helpers

    def _heading_dir(self, env_ids: torch.Tensor) -> torch.Tensor:
        forward = math_utils.quat_apply(
            self.robot.data.root_quat_w.torch[env_ids],
            torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(len(env_ids), 3),
        )[:, :2]
        return forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _write_ball(self, env_ids: torch.Tensor, xy_w: torch.Tensor) -> None:
        pose = self.ball.data.default_root_pose.torch[env_ids].clone()
        pose[:, 0:2] = xy_w
        pose[:, 2] = self._env.scene.env_origins[env_ids, 2] + field.BALL_RADIUS
        self.ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.ball.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids
        )
        self._prev_ball_vel[env_ids] = 0.0

    def _park_ball(self, env_ids: torch.Tensor) -> None:
        """Put the ball far from the robot, out of its way."""
        angle = 2.0 * torch.pi * torch.rand(len(env_ids), device=self.device)
        offset = self.cfg.park_distance * torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
        self._write_ball(env_ids, self.robot.data.root_pos_w.torch[env_ids, :2] + offset)

    def _place_ball_for_kick(self, env_ids: torch.Tensor) -> None:
        """Put the ball at rest in the kick zone, in the robot's heading frame, clear of the legs."""
        n = len(env_ids)
        fwd = self._heading_dir(env_ids)
        left = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=-1)
        x = torch.empty(n, device=self.device).uniform_(*self.cfg.zone_x)
        y = torch.empty(n, device=self.device).uniform_(*self.cfg.zone_y)
        base = self.robot.data.root_pos_w.torch[env_ids, :2]
        xy = base + x.unsqueeze(-1) * fwd + y.unsqueeze(-1) * left
        # nudge forward if a leg is in the way
        if self.detector is not None:
            ball_pos = torch.cat([xy, self._env.scene.env_origins[env_ids, 2:3] + field.BALL_RADIUS], dim=-1)
            all_gaps = self.detector.gaps(self.robot, self._full_ball_pos(env_ids, ball_pos))[env_ids]
            push = (0.02 - all_gaps.min(dim=1).values).clamp_min(0.0)
            xy = xy + push.unsqueeze(-1) * fwd
        self._write_ball(env_ids, xy)
        self.kick_dir[env_ids] = fwd

    def _full_ball_pos(self, env_ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        full = self.ball.data.root_pos_w.torch.clone()
        full[env_ids] = pos
        return full

    # -- touches (called by the rewards, once per step, after physics)

    def update_touches(self) -> None:
        """Detect touches of this step and update hit/foul. Runs once per environment step."""
        if self._touch_step == self._env.common_step_counter:
            return
        self._touch_step = self._env.common_step_counter
        if self.detector is None:
            self.detector = BallTouchDetector(self.robot, field.BALL_RADIUS)
        gaps = self.detector.gaps(self.robot, self.ball.data.root_pos_w.torch)
        vel = self.ball.data.root_lin_vel_w.torch[:, :2]
        touched = self.detector.touches(gaps, vel, self._prev_ball_vel)
        self._prev_ball_vel = vel.clone()

        rf = touched[:, list(KICK_SEGMENTS)].any(dim=1)
        other = touched[:, list(OTHER_SEGMENTS)].any(dim=1)
        in_kick = self.phase == KICK
        in_window = in_kick | (self.phase == FOLLOW)
        undecided = ~self.hit & ~self.fouled
        self.hit_now = in_kick & undecided & rf & ~other
        self.foul_now = in_window & undecided & (other | (rf & ~in_kick))
        self.hit |= self.hit_now
        self.fouled |= self.foul_now

        rf_gap = gaps[:, KICK_SEGMENTS[1]]
        self.rf_gap_closing = torch.where(in_kick & undecided, self.rf_gap - rf_gap, torch.zeros_like(rf_gap))
        self.rf_gap = rf_gap

        # ball speed after a clean hit, along and across the kick direction
        clean = self.hit & ~self.fouled & in_window
        along = (vel * self.kick_dir).sum(-1)
        across = (vel[:, 0] * self.kick_dir[:, 1] - vel[:, 1] * self.kick_dir[:, 0]).abs()
        better = clean & (along > self.hit_ball_speed)
        self.hit_ball_speed = torch.where(better, along, self.hit_ball_speed)
        self.hit_ball_lateral = torch.where(better, across, self.hit_ball_lateral)

    # -- command term interface

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        # called on reset only (the resampling time is effectively infinite)
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env_ids = torch.as_tensor(env_ids, device=self.device)
        self.phase[env_ids] = IDLE
        self.phase_time[env_ids] = 0.0
        self.idle_duration[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.idle_time)
        for flag in (self.hit, self.fouled, self.hit_now, self.foul_now, self.whiff_now):
            flag[env_ids] = False
        self.hit_ball_speed[env_ids] = 0.0
        self.hit_ball_lateral[env_ids] = 0.0
        self.rf_gap_closing[env_ids] = 0.0
        self._command[env_ids] = 0.0
        self._park_ball(env_ids)

    def _update_command(self) -> None:
        dt = self._env.step_dt
        self.phase_time += dt
        self.whiff_now[:] = False

        idle_done = (self.phase == IDLE) & (self.phase_time >= self.idle_duration)
        approach_done = (self.phase == APPROACH) & (self.phase_time >= self.cfg.approach_time)
        kick_done = (self.phase == KICK) & (self.phase_time >= self.cfg.kick_time)
        follow_done = (self.phase == FOLLOW) & (self.phase_time >= self.cfg.follow_time)

        ids = follow_done.nonzero().flatten()
        if len(ids) > 0:
            # a finished kick: book its outcome
            clean = self.hit[ids] & ~self.fouled[ids]
            if bool(clean.any()):
                done = ids[clean]
                self.kick_speeds.append(torch.stack([self.hit_ball_speed[done], self.hit_ball_lateral[done]], dim=-1))
            self.phase[ids] = IDLE
            self.phase_time[ids] = 0.0
            self.idle_duration[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.idle_time)
            self._park_ball(ids)

        ids = kick_done.nonzero().flatten()
        if len(ids) > 0:
            self.whiff_now[ids] = ~self.hit[ids] & ~self.fouled[ids]
            self.total_whiffs[ids] += self.whiff_now[ids].long()
            self.phase[ids] = FOLLOW
            self.phase_time[ids] = 0.0

        ids = approach_done.nonzero().flatten()
        if len(ids) > 0:
            self.phase[ids] = KICK
            self.phase_time[ids] = 0.0
            self.hit[ids] = False
            self.fouled[ids] = False
            self.hit_ball_speed[ids] = 0.0
            self.hit_ball_lateral[ids] = 0.0
            self.total_kicks[ids] += 1
            self._place_ball_for_kick(ids)
            if self.detector is not None:
                self.rf_gap[ids] = self.detector.gaps(self.robot, self.ball.data.root_pos_w.torch)[ids, KICK_SEGMENTS[1]]

        ids = idle_done.nonzero().flatten()
        if len(ids) > 0:
            self.phase[ids] = APPROACH
            self.phase_time[ids] = 0.0
            self.approach_speed[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.approach_speed)

        self.total_hits += self.hit_now.long()
        self.total_fouls += self.foul_now.long()
        self.hit_now[:] = False
        self.foul_now[:] = False

        kicking = self.phase == KICK
        self._command[:, 0] = kicking.float()
        self._command[:, 1] = torch.where(
            kicking, (self.phase_time / self.cfg.kick_time).clamp(0.0, 1.0), torch.zeros_like(self.phase_time)
        )

        # walking command: slow straight walk while approaching, standing while kicking and following
        vel = self._env.command_manager.get_term(self.cfg.velocity_command_name).vel_command_b
        approaching = self.phase == APPROACH
        vel[approaching] = 0.0
        vel[approaching, 0] = self.approach_speed[approaching]
        vel[kicking | (self.phase == FOLLOW)] = 0.0


@configclass
class KickCommandCfg(CommandTermCfg):
    """Configuration of :class:`KickCommand`."""

    class_type: type | str = "go2_soccer.mdp.kick:KickCommand"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    asset_name: str = MISSING
    ball_name: str = MISSING
    velocity_command_name: str = "base_velocity"
    idle_time: tuple[float, float] = (1.0, 3.0)
    """Walking time between kicks [s]."""
    approach_time: float = 1.0
    """Slow straight walk before a kick [s]."""
    approach_speed: tuple[float, float] = (0.0, 0.4)
    """Forward speed of that walk [m/s]."""
    kick_time: float = 0.6
    """How long the kick input stays on [s]."""
    follow_time: float = 0.6
    """Standing time after the kick while the ball rolls [s]."""
    zone_x: tuple[float, float] = (0.36, 0.50)
    """Where the ball is put for a kick, ahead of the base, heading frame [m]."""
    zone_y: tuple[float, float] = (-0.25, 0.0)
    """... and sideways (negative = right) [m]."""
    park_distance: float = 6.0
    """Distance from the robot at which the ball waits between kicks [m]."""


##
# Observations and rewards of the low-level task
##


def ball_pos_when_kicking(
    env: ManagerBasedRLEnv, command_name: str = "kick", ball_cfg: SceneEntityCfg = SceneEntityCfg("ball")
) -> torch.Tensor:
    """Ball position relative to the robot, heading frame (x, y) [m], while the kick input is on; else zero."""
    robot: Articulation = env.scene["robot"]
    ball: RigidObject = env.scene[ball_cfg.name]
    rel = ball.data.root_pos_w.torch - robot.data.root_pos_w.torch
    rel_b = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_quat_w.torch), rel)[:, :2]
    on = env.command_manager.get_command(command_name)[:, 0:1]
    return rel_b * on


def _kick_term(env: ManagerBasedRLEnv, command_name: str) -> KickCommand:
    term: KickCommand = env.command_manager.get_term(command_name)
    term.update_touches()
    return term


def kick_hit(env: ManagerBasedRLEnv, command_name: str = "kick") -> torch.Tensor:
    """One-off: the right front leg touched the ball first during the kick window."""
    return _kick_term(env, command_name).hit_now.float() / env.step_dt


def kick_foul(env: ManagerBasedRLEnv, command_name: str = "kick") -> torch.Tensor:
    """One-off: another part touched the ball, or the right front leg touched it with the kick input off."""
    return _kick_term(env, command_name).foul_now.float() / env.step_dt


def kick_whiff(env: ManagerBasedRLEnv, command_name: str = "kick") -> torch.Tensor:
    """One-off: the kick window ended without the ball being touched."""
    return _kick_term(env, command_name).whiff_now.float() / env.step_dt


def kick_foot_to_ball(env: ManagerBasedRLEnv, command_name: str = "kick") -> torch.Tensor:
    """Rate at which the right front foot closes on the ball during the kick, before the hit [m/s]."""
    return _kick_term(env, command_name).rf_gap_closing / env.step_dt


def kick_ball_velocity(env: ManagerBasedRLEnv, command_name: str = "kick", lateral: bool = False) -> torch.Tensor:
    """After a clean hit, the ball's speed along the kick direction (or across it, if ``lateral``) [m/s]."""
    term = _kick_term(env, command_name)
    vel = term.ball.data.root_lin_vel_w.torch[:, :2]
    clean = term.hit & ~term.fouled & ((term.phase == KICK) | (term.phase == FOLLOW))
    if lateral:
        value = (vel[:, 0] * term.kick_dir[:, 1] - vel[:, 1] * term.kick_dir[:, 0]).abs()
    else:
        value = (vel * term.kick_dir).sum(-1).clamp_min(0.0)
    return value * clean.float()
