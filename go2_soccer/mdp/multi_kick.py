"""The second kick game (``Go2-Soccer-Kick-v1``): a few kicks per episode, and the body may move the ball.

What changes from the first kick game (``kick_action.py``):

* up to ``max_kicks`` kicks per episode instead of one; after each kick the robot walks on;
* a kick starts only with the ball behind the shooting line (kicks count only from behind it);
* the robot may move the ball with any part of its body; that is no longer a foul. But only a ball
  whose last touch was a kick scores: a ball pushed into the goal ends the episode without a goal;
* the term tracks whether the ball is "kicked" (its last touch was a kick), for the goal rule and for
  the reward on how far each kick carries the ball towards the goal;
* it can tell whether the robot touches a cone, and whether a cone blocks the line from the ball to
  the goal when a kick starts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers.manager_base import ManagerTermBase

from .. import field
from .actions import WalkCommandAction
from .kick import KICK_SEGMENTS, OTHER_SEGMENTS, SEGMENT_NAMES, BallTouchDetector, _point_segment_distance
from .rewards import ball_velocity_to_goal
from .terminations import ball_in_goal

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions_cfg import MultiKickActionCfg


class MultiKickAction(WalkCommandAction):
    """A 4-D action: ``(forward, sideways, turning, kick)``, executed by the frozen kicking walker.

    The first three are the walking command, clamped as before. The fourth asks for a kick: when it
    exceeds ``cfg.kick_threshold`` while the ball lies in the kick zone in front of the right front leg
    and behind the shooting line, and kicks are left, a kick starts. During the kick (``cfg.kick_time``)
    the robot stands and the kicking walker kicks with its right front leg; then it walks on command
    again. Requests that cannot start a kick are ignored.
    """

    cfg: MultiKickActionCfg

    def __init__(self, cfg: MultiKickActionCfg, env: ManagerBasedRLEnv) -> None:
        n, dev = env.num_envs, env.device
        self.ball: RigidObject = env.scene[cfg.ball_name]
        self._kick_obs = torch.zeros(n, 2, device=dev)
        # the kicking walker also observes the kick state and the ball while kicking; both live here
        obs_cfg = cfg.low_level_observations
        obs_cfg.kick_state.func = lambda dummy_env: self._kick_obs
        obs_cfg.kick_state.params = dict()
        obs_cfg.ball_pos.func = lambda dummy_env: self._ball_obs()
        obs_cfg.ball_pos.params = dict()
        self.kick_active = torch.zeros(n, dtype=torch.bool, device=dev)
        """A kick is under way."""
        self.kick_time = torch.zeros(n, device=dev)
        """Time since the current (or last) kick started [s]."""
        super().__init__(cfg, env)

        self._raw_actions = torch.zeros(n, 4, device=dev)
        self.kicks_used = torch.zeros(n, dtype=torch.long, device=dev)
        self.kick_started = torch.zeros(n, dtype=torch.bool, device=dev)
        """A kick started at the last decision step."""
        self.kick_dir = torch.zeros(n, 2, device=dev)
        """Heading of the robot when the last kick started (unit vector, world frame)."""
        self.kick_ball_xy = torch.zeros(n, 2, device=dev)
        """Ball position when the last kick started (field frame) [m]."""
        self.kick_clear = torch.zeros(n, dtype=torch.bool, device=dev)
        """No cone was on the line from the ball to the goal when the last kick started."""
        self.kick_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        """The current (or last) kick has hit the ball."""
        self.hit_event = torch.zeros(n, dtype=torch.bool, device=dev)
        """A kick hit the ball during the last decision step."""
        self.miss_event = torch.zeros(n, dtype=torch.bool, device=dev)
        """A kick ended without touching the ball during the last decision step."""
        self.kicked_ball = torch.zeros(n, dtype=torch.bool, device=dev)
        """The ball's last touch was a kick (it is in flight from a kick, or lies where a kick left it)."""
        # per-episode counts, and their values for the episode that ended last (kept across the reset)
        self.hits = torch.zeros(n, dtype=torch.long, device=dev)
        self.misses = torch.zeros(n, dtype=torch.long, device=dev)
        self.kick_progress = torch.zeros(n, device=dev)
        """Metres the ball travelled towards the goal centre while kicked, this episode."""
        self.ended_kicks = torch.zeros(n, dtype=torch.long, device=dev)
        self.ended_hits = torch.zeros(n, dtype=torch.long, device=dev)
        self.ended_misses = torch.zeros(n, dtype=torch.long, device=dev)
        self.ended_kick_progress = torch.zeros(n, device=dev)
        self.touch_counts = torch.zeros(n, len(SEGMENT_NAMES), dtype=torch.long, device=dev)
        self._prev_ball_vel = torch.zeros(n, 2, device=dev)
        self._detector = BallTouchDetector(self.robot, field.BALL_RADIUS)
        self._physics_dt = env.physics_dt
        self._goal = torch.tensor(cfg.goal_center, device=dev)

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def kicks_left(self) -> torch.Tensor:
        return self.cfg.max_kicks - self.kicks_used

    def _ball_xy(self) -> torch.Tensor:
        """Ball position in the field frame (x, y) [m]."""
        return self.ball.data.root_pos_w.torch[:, :2] - self._env.scene.env_origins[:, :2]

    def _ball_rel_b(self) -> torch.Tensor:
        rel = self.ball.data.root_pos_w.torch - self.robot.data.root_pos_w.torch
        return math_utils.quat_apply_inverse(math_utils.yaw_quat(self.robot.data.root_quat_w.torch), rel)[:, :2]

    def _ball_obs(self) -> torch.Tensor:
        return self._ball_rel_b() * self.kick_active.unsqueeze(-1).float()

    def _cones_xy(self) -> torch.Tensor:
        """Cone positions in the field frame, shape (num_envs, num_cones, 2)."""
        origins = self._env.scene.env_origins[:, :2]
        return torch.stack([self._env.scene[c].data.root_pos_w.torch[:, :2] - origins for c in self.cfg.cone_names], 1)

    def shot_is_clear(self) -> torch.Tensor:
        """No cone within reach of the straight line from the ball to the goal centre, per environment."""
        ball = self._ball_xy()
        cones = self._cones_xy()
        a = ball.unsqueeze(1).expand_as(cones)
        b = self._goal.expand_as(cones)
        dist = _point_segment_distance(cones, a, b)
        return (dist > self.cfg.cone_radius + field.BALL_RADIUS + self.cfg.clear_margin).all(dim=1)

    def touching_cones(self) -> torch.Tensor:
        """The robot (any leg part or the trunk) touches a cone, per environment (horizontal distance only)."""
        a, b = self._detector.segments(self.robot)  # (n, 9, 3)
        origins = self._env.scene.env_origins[:, None, :2]
        a2, b2 = (a[..., :2] - origins).unsqueeze(1), (b[..., :2] - origins).unsqueeze(1)  # (n, 1, 9, 2)
        cones = self._cones_xy().unsqueeze(2)  # (n, k, 1, 2)
        gap = _point_segment_distance(cones, a2, b2) - self._detector.radii - self.cfg.cone_radius
        return (gap < self.cfg.cone_touch_tolerance).flatten(1).any(dim=1)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        walk = torch.clamp(actions[:, :3], -self._limits, self._limits)
        rel = self._ball_rel_b()
        (x_lo, x_hi), (y_lo, y_hi) = self.cfg.kick_zone_x, self.cfg.kick_zone_y
        in_zone = (rel[:, 0] >= x_lo) & (rel[:, 0] <= x_hi) & (rel[:, 1] >= y_lo) & (rel[:, 1] <= y_hi)
        behind_line = self._ball_xy()[:, 0] < self.cfg.line_x
        start = (
            (actions[:, 3] > self.cfg.kick_threshold)
            & ~self.kick_active
            & (self.kicks_used < self.cfg.max_kicks)
            & in_zone
            & behind_line
        )
        if bool(start.any()):
            forward = math_utils.quat_apply(
                self.robot.data.root_quat_w.torch[start],
                torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(int(start.sum()), 3),
            )[:, :2]
            self.kick_dir[start] = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self.kick_ball_xy[start] = self._ball_xy()[start]
            self.kick_clear[start] = self.shot_is_clear()[start]
            self.kick_time[start] = 0.0
            self.kick_hit[start] = False
            self.kick_active |= start
            self.kicks_used += start.long()
        self.kick_started = start
        self.hit_event[:] = False
        self.miss_event[:] = False
        walk[self.kick_active] = 0.0
        self._commands[:] = walk

    def apply_actions(self):
        self._update_touches()
        if self._counter % self.cfg.low_level_decimation == 0:
            self._kick_obs[:, 0] = self.kick_active.float()
            self._kick_obs[:, 1] = torch.where(
                self.kick_active, (self.kick_time / self.cfg.kick_time).clamp(0.0, 1.0), torch.zeros_like(self.kick_time)
            )
        super().apply_actions()
        self.kick_time += self.kick_active.float() * self._physics_dt
        over = self.kick_active & (self.kick_time >= self.cfg.kick_time)
        if bool(over.any()):
            missed = over & ~self.kick_hit
            self.miss_event |= missed
            self.misses += missed.long()
            self.kick_active &= ~over
        # how far a kicked ball travels towards the goal (for evaluation; the reward has its own term)
        ball = self._ball_xy()
        to_goal = self._goal - ball
        to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        speed_to_goal = (self.ball.data.root_lin_vel_w.torch[:, :2] * to_goal).sum(dim=-1)
        self.kick_progress += speed_to_goal * self._physics_dt * self.kicked_ball.float()

    def _update_touches(self) -> None:
        gaps = self._detector.gaps(self.robot, self.ball.data.root_pos_w.torch)
        vel = self.ball.data.root_lin_vel_w.torch[:, :2]
        touched = self._detector.touches(gaps, vel, self._prev_ball_vel)
        self._prev_ball_vel = vel.clone()
        self.touch_counts += touched.long()
        rf = touched[:, list(KICK_SEGMENTS)].any(dim=1)
        other = touched[:, list(OTHER_SEGMENTS)].any(dim=1)
        hit_now = self.kick_active & ~self.kick_hit & rf
        self.kick_hit |= hit_now
        self.hit_event |= hit_now
        self.hits += hit_now.long()
        # the kicking leg can stay on the ball for a few milliseconds after the hit: still the kick
        follow_through = self.kick_active & self.kick_hit & rf & ~other
        body_touch = touched.any(dim=1) & ~hit_now & ~follow_through
        self.kicked_ball = (self.kicked_ball | hit_now) & ~body_touch

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.ended_kicks[ids] = self.kicks_used[ids]
        self.ended_hits[ids] = self.hits[ids]
        self.ended_misses[ids] = self.misses[ids]
        self.ended_kick_progress[ids] = self.kick_progress[ids]
        for buf in (self._raw_actions, self._kick_obs, self.kick_dir, self.kick_ball_xy, self.kick_time,
                    self.kick_progress, self._prev_ball_vel):
            buf[ids] = 0.0
        for buf in (self.kick_active, self.kick_started, self.kick_clear, self.kick_hit, self.hit_event,
                    self.miss_event, self.kicked_ball):
            buf[ids] = False
        for buf in (self.kicks_used, self.hits, self.misses, self.touch_counts):
            buf[ids] = 0


##
# Observations, rewards and endings that read the kick state
##


def _term(env: ManagerBasedRLEnv, action_name: str) -> MultiKickAction:
    return env.action_manager.get_term(action_name)


def kicks_left_fraction(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """Observation: kicks left this episode, as a fraction of the allowed number (1 at the start). ``(N, 1)``."""
    term = _term(env, action_name)
    return (term.kicks_left.float() / term.cfg.max_kicks).unsqueeze(-1)


def kicking_flag(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """Observation: 1 while a kick is under way (the walking command is ignored then), else 0. ``(N, 1)``."""
    return _term(env, action_name).kick_active.float().unsqueeze(-1)


def multi_kick_hit_bonus(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """One-off, per kick: the right front leg hit the ball during the kick."""
    return _term(env, action_name).hit_event.float() / env.step_dt


def multi_kick_miss(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """One-off, per kick: the kick ended without touching the ball (use a negative weight)."""
    return _term(env, action_name).miss_event.float() / env.step_dt


def multi_kick_aim_bonus(
    env: ManagerBasedRLEnv, goal: tuple[float, float], action_name: str = "walk_kick"
) -> torch.Tensor:
    """One-off, per kick, when it starts: cosine of the angle between the heading and the ball-to-goal line."""
    term = _term(env, action_name)
    to_goal = torch.tensor(goal, device=env.device) - term.kick_ball_xy
    to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cos = (term.kick_dir * to_goal).sum(dim=-1)
    return term.kick_started.float() * cos / env.step_dt


def multi_kick_clear_shot(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """One-off, per kick, when it starts: no cone blocks the line from the ball to the goal."""
    term = _term(env, action_name)
    return (term.kick_started & term.kick_clear).float() / env.step_dt


def kicked_ball_to_goal(
    env: ManagerBasedRLEnv, goal: tuple[float, float], action_name: str = "walk_kick"
) -> torch.Tensor:
    """Speed of a kicked ball towards the goal centre [m/s]; zero once anything else has touched it.

    Summed over a kick, this is how many metres the kick carried the ball towards the goal: the
    further the kick, the more it pays (on top of the goal reward and of ``ball_velocity_to_goal``).
    """
    return ball_velocity_to_goal(env, goal=goal) * _term(env, action_name).kicked_ball.float()


def robot_touches_cone(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """1 while the robot touches a cone, else 0 (use a negative weight: a cost per second of contact)."""
    return _term(env, action_name).touching_cones().float()


def goal_by_kick(
    env: ManagerBasedRLEnv, goal_x: float, half_width: float, action_name: str = "walk_kick"
) -> torch.Tensor:
    """Ending: the ball crossed the goal line between the posts, and its last touch was a kick."""
    return ball_in_goal(env, goal_x=goal_x, half_width=half_width) & _term(env, action_name).kicked_ball


def goal_not_by_kick(
    env: ManagerBasedRLEnv, goal_x: float, half_width: float, action_name: str = "walk_kick"
) -> torch.Tensor:
    """Ending: the ball went into the goal, but it was pushed, not kicked: no goal."""
    return ball_in_goal(env, goal_x=goal_x, half_width=half_width) & ~_term(env, action_name).kicked_ball


def ball_dead(
    env: ManagerBasedRLEnv, line_x: float, reach: float, goal_x: float, action_name: str = "walk_kick"
) -> torch.Tensor:
    """Ending: nothing more can score. Either the ball is past the line out of the robot's reach and will
    stop before the goal line, or no kick is left and the ball will stop before the goal line.

    A free ball slows as ``v0 * exp(-ball_drag * t)`` and so still travels ``v / ball_drag`` metres.
    Only the travel along x is predicted: a ball rolling towards a side line counts here before it can
    leave the field.
    """
    drag = float(env.cfg.ball_drag)
    if drag <= 0.0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    term = _term(env, action_name)
    x = term._ball_xy()[:, 0]
    vx = term.ball.data.root_lin_vel_w.torch[:, 0]
    stops_short = x + vx.clamp_min(0.0) / drag < goal_x
    out_of_reach = x > line_x + reach
    no_kick_left = (term.kicks_used >= term.cfg.max_kicks) & ~term.kick_active
    return stops_short & (out_of_reach | no_kick_left)


def robot_in_goal(
    env: ManagerBasedRLEnv, half_length: float, half_goal: float, margin: float = 0.15
) -> torch.Tensor:
    """Ending: the robot's base is inside either goal (past a goal line, between the posts plus ``margin``)."""
    robot = env.scene["robot"]
    pos = robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return (pos[:, 0].abs() > half_length) & (pos[:, 1].abs() < half_goal + margin)


class robot_stalled(ManagerTermBase):
    """Ending: the robot has barely moved for ``window`` seconds, while the ball is still and no kick is on.

    "Barely moved" is less than ``min_move`` metres of the base and less than ``min_turn`` radians of
    heading since the last time it did move. This catches a robot stuck on a cone, in a goal, or just
    standing, without waiting for the time-out.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n = env.num_envs
        self._anchor_xy = torch.zeros(n, 2, device=env.device)
        self._anchor_yaw = torch.zeros(n, device=env.device)
        self._anchor_t = torch.zeros(n, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        # the robot is placed after this runs, so the anchor is renewed on the first steps instead
        ids = slice(None) if env_ids is None else env_ids
        self._anchor_t[ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        window: float = 2.0,
        min_move: float = 0.15,
        min_turn: float = 0.5,
        ball_speed: float = 0.1,
        action_name: str = "walk_kick",
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        term = _term(env, action_name)
        xy = robot.data.root_pos_w.torch[:, :2]
        forward = math_utils.quat_apply(
            robot.data.root_quat_w.torch, torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(env.num_envs, 3)
        )
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        t = env.episode_length_buf.float() * env.step_dt
        turned = torch.atan2(torch.sin(yaw - self._anchor_yaw), torch.cos(yaw - self._anchor_yaw)).abs()
        renew = (
            (env.episode_length_buf <= 1)
            | ((xy - self._anchor_xy).norm(dim=-1) > min_move)
            | (turned > min_turn)
            | (term.ball.data.root_lin_vel_w.torch[:, :2].norm(dim=-1) > ball_speed)
            | term.kick_active
        )
        self._anchor_xy[renew] = xy[renew]
        self._anchor_yaw[renew] = yaw[renew]
        self._anchor_t[renew] = t[renew]
        return (t - self._anchor_t) > window
