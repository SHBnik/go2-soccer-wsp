"""Walk-and-kick action (stage 2 of the kicking experiment): walking command plus a one-shot "kick now"."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from .. import field
from .actions import WalkCommandAction
from .kick import KICK_SEGMENTS, OTHER_SEGMENTS, BallTouchDetector
from .rewards import approach_kick_spot

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions_cfg import WalkKickActionCfg


class WalkKickAction(WalkCommandAction):
    """A 4-D action: ``(forward, sideways, turning, kick)``, executed by the frozen kicking walker.

    The first three are the walking command, clamped as in v0/v1. The fourth asks for the kick: when
    it exceeds ``cfg.kick_threshold`` while the ball lies in the kick zone (in front of the right front
    leg, ``cfg.kick_zone_x`` / ``cfg.kick_zone_y`` in the robot's heading frame), the kick starts. There
    is one kick per episode. From the kick on, the walking command is zero: the robot stands, kicks
    with its right front leg during ``cfg.kick_time``, and then keeps standing while the ball rolls.
    Requests while the ball is elsewhere are ignored: the kicking walker can only kick a ball in reach.

    The term also keeps track, at the physics rate, of what touches the ball:

    * ``hit``: the right front leg touched it first, during the kick;
    * ``illegal``: anything else touched it first, or the right front leg touched it outside the kick.
    """

    cfg: WalkKickActionCfg

    def __init__(self, cfg: WalkKickActionCfg, env: ManagerBasedRLEnv) -> None:
        n, dev = env.num_envs, env.device
        self.ball: RigidObject = env.scene[cfg.ball_name]
        self._kick_obs = torch.zeros(n, 2, device=dev)
        # the kicking walker also observes the kick state and the ball while kicking; both live here
        obs_cfg = cfg.low_level_observations
        obs_cfg.kick_state.func = lambda dummy_env: self._kick_obs
        obs_cfg.kick_state.params = dict()
        obs_cfg.ball_pos.func = lambda dummy_env: self._ball_obs()
        obs_cfg.ball_pos.params = dict()
        self.kick_used = torch.zeros(n, dtype=torch.bool, device=dev)
        self.kick_time = torch.zeros(n, device=dev)
        super().__init__(cfg, env)

        self._raw_actions = torch.zeros(n, 4, device=dev)
        self.kick_dir = torch.zeros(n, 2, device=dev)
        """Heading of the robot when the kick started (unit vector, world frame)."""
        self.kick_ball_xy = torch.zeros(n, 2, device=dev)
        """Ball position when the kick started (field frame) [m]."""
        self.kick_started = torch.zeros(n, dtype=torch.bool, device=dev)
        """The kick started at the last decision step."""
        self.hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.illegal = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hit_event = torch.zeros(n, dtype=torch.bool, device=dev)
        """A hit happened during the last decision step."""
        self.touch_counts = torch.zeros(n, len(OTHER_SEGMENTS) + len(KICK_SEGMENTS), dtype=torch.long, device=dev)
        self.first_touch = torch.full((n,), -1, dtype=torch.long, device=dev)
        """Index (in ``SEGMENT_NAMES``) of the part that touched the ball first this episode; -1 if none."""
        # the same, for the episode that ended last in each environment (kept across the reset, for evaluation)
        self.ended_kick_used = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ended_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ended_illegal = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ended_first_touch = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._prev_ball_vel = torch.zeros(n, 2, device=dev)
        self._detector = BallTouchDetector(self.robot, field.BALL_RADIUS)
        self._physics_dt = env.physics_dt

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def kicking(self) -> torch.Tensor:
        """The kick is under way (its window has not ended)."""
        return self.kick_used & (self.kick_time < self.cfg.kick_time)

    @property
    def kick_over(self) -> torch.Tensor:
        """The kick was used and its window has ended."""
        return self.kick_used & (self.kick_time >= self.cfg.kick_time)

    def _ball_rel_b(self) -> torch.Tensor:
        rel = self.ball.data.root_pos_w.torch - self.robot.data.root_pos_w.torch
        return math_utils.quat_apply_inverse(math_utils.yaw_quat(self.robot.data.root_quat_w.torch), rel)[:, :2]

    def _ball_obs(self) -> torch.Tensor:
        return self._ball_rel_b() * self.kicking.unsqueeze(-1).float()

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        walk = torch.clamp(actions[:, :3], -self._limits, self._limits)
        rel = self._ball_rel_b()
        (x_lo, x_hi), (y_lo, y_hi) = self.cfg.kick_zone_x, self.cfg.kick_zone_y
        in_zone = (rel[:, 0] >= x_lo) & (rel[:, 0] <= x_hi) & (rel[:, 1] >= y_lo) & (rel[:, 1] <= y_hi)
        start = (actions[:, 3] > self.cfg.kick_threshold) & ~self.kick_used & in_zone
        if bool(start.any()):
            forward = math_utils.quat_apply(
                self.robot.data.root_quat_w.torch[start],
                torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(int(start.sum()), 3),
            )[:, :2]
            self.kick_dir[start] = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self.kick_ball_xy[start] = (
                self.ball.data.root_pos_w.torch[start, :2] - self._env.scene.env_origins[start, :2]
            )
            self.kick_time[start] = 0.0
            self.kick_used |= start
        self.kick_started = start
        self.hit_event[:] = False
        walk[self.kick_used] = 0.0
        self._commands[:] = walk

    def apply_actions(self):
        self._update_touches()
        if self._counter % self.cfg.low_level_decimation == 0:
            kicking = self.kicking
            self._kick_obs[:, 0] = kicking.float()
            self._kick_obs[:, 1] = torch.where(
                kicking, (self.kick_time / self.cfg.kick_time).clamp(0.0, 1.0), torch.zeros_like(self.kick_time)
            )
        super().apply_actions()
        self.kick_time += self.kick_used.float() * self._physics_dt

    def _update_touches(self) -> None:
        gaps = self._detector.gaps(self.robot, self.ball.data.root_pos_w.torch)
        vel = self.ball.data.root_lin_vel_w.torch[:, :2]
        touched = self._detector.touches(gaps, vel, self._prev_ball_vel)
        self._prev_ball_vel = vel.clone()
        self.touch_counts += touched.long()
        rf = touched[:, list(KICK_SEGMENTS)].any(dim=1)
        other = touched[:, list(OTHER_SEGMENTS)].any(dim=1)
        undecided = ~self.hit & ~self.illegal
        first = undecided & touched.any(dim=1) & (self.first_touch < 0)
        if bool(first.any()):
            # the kicking leg if it is among the parts touching, else the first part touching
            part = torch.where(rf, torch.full_like(self.first_touch, KICK_SEGMENTS[1]), touched.float().argmax(dim=1))
            self.first_touch = torch.where(first, part, self.first_touch)
        kicking = self.kicking
        hit_now = undecided & kicking & rf & ~other
        illegal_now = undecided & (other | (rf & ~kicking))
        self.hit |= hit_now
        self.hit_event |= hit_now
        self.illegal |= illegal_now

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.ended_kick_used[ids] = self.kick_used[ids]
        self.ended_hit[ids] = self.hit[ids]
        self.ended_illegal[ids] = self.illegal[ids]
        self.ended_first_touch[ids] = self.first_touch[ids]
        self.first_touch[ids] = -1
        self._raw_actions[ids] = 0.0
        self._kick_obs[ids] = 0.0
        self.kick_dir[ids] = 0.0
        self.kick_ball_xy[ids] = 0.0
        self.kick_used[ids] = False
        self.kick_time[ids] = 0.0
        self.kick_started[ids] = False
        self.hit[ids] = False
        self.illegal[ids] = False
        self.hit_event[ids] = False
        self.touch_counts[ids] = 0
        self._prev_ball_vel[ids] = 0.0


##
# Rules and rewards that read the kick state
##


def _kick_action(env: ManagerBasedRLEnv, action_name: str) -> WalkKickAction:
    return env.action_manager.get_term(action_name)


def kick_illegal_touch(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """Ending: something other than the kicking leg touched the ball first, or it was touched outside the kick."""
    return _kick_action(env, action_name).illegal


def kick_missed(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """Ending: the kick is over and the right front leg never touched the ball."""
    term = _kick_action(env, action_name)
    return term.kick_over & ~term.hit & ~term.illegal


def kick_short(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """Ending: after the kick, the ball will stop inside the field without crossing either goal line.

    A free ball slows as ``v0 * exp(-ball_drag * t)`` and so still travels ``v / ball_drag`` metres.
    """
    term = _kick_action(env, action_name)
    drag = float(env.cfg.ball_drag)
    ball = term.ball
    x = ball.data.root_pos_w.torch[:, 0] - env.scene.env_origins[:, 0]
    vx = ball.data.root_lin_vel_w.torch[:, 0]
    stop_x = x + vx / drag if drag > 0.0 else torch.where(vx.abs() < 0.05, x, torch.sign(vx) * 1e6)
    inside = (stop_x > -field.HALF_LENGTH) & (stop_x < field.HALF_LENGTH)
    return term.kick_over & term.hit & inside


def kick_hit_bonus(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """One-off: the right front leg hit the ball during the kick."""
    return _kick_action(env, action_name).hit_event.float() / env.step_dt


def kick_aim(env: ManagerBasedRLEnv, goal: tuple[float, float], action_name: str = "walk_kick") -> torch.Tensor:
    """Cosine of the angle between the robot's heading and the ball-to-goal line, both taken when the kick started."""
    term = _kick_action(env, action_name)
    to_goal = torch.tensor(goal, device=env.device) - term.kick_ball_xy
    to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (term.kick_dir * to_goal).sum(dim=-1)


def kick_aim_bonus(
    env: ManagerBasedRLEnv, goal: tuple[float, float] = field.GOAL_CENTER, action_name: str = "walk_kick"
) -> torch.Tensor:
    """One-off, on the step the kick starts: how well the robot was aimed at the goal (cosine, -1 to 1).

    Paid once per episode, so it cannot be collected by standing around; it only says "turn before you kick".
    """
    term = _kick_action(env, action_name)
    return term.kick_started.float() * kick_aim(env, goal, action_name) / env.step_dt


def kick_used_flag(env: ManagerBasedRLEnv, action_name: str = "walk_kick") -> torch.Tensor:
    """Observation: 1 once this episode's kick has been used, else 0. Shape ``(N, 1)``."""
    return _kick_action(env, action_name).kick_used.float().unsqueeze(-1)


class approach_kick_spot_before_kick(approach_kick_spot):
    """:class:`approach_kick_spot`, paid only until the kick is used.

    After the kick the robot stands still while the ball, and with it the spot, rolls away; that is
    the kick working, not the robot walking away, so it is not charged.
    """

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        goal: tuple[float, float] = field.GOAL_CENTER,
        behind: float = 0.45,
        left: float = 0.0,
        max_rate: float = 3.0,
        robot_name: str = "robot",
        ball_name: str = "ball",
        action_name: str = "walk_kick",
    ) -> torch.Tensor:
        rate = super().__call__(env, goal, behind, left, max_rate, robot_name, ball_name)
        return rate * (~_kick_action(env, action_name).kick_used).float()
