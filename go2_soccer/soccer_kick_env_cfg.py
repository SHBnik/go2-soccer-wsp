"""Stage 2 of the kicking experiment (``Go2-Soccer-Kick-v0``): the v1 game, played with one kick.

The field, the cones, the goals, the shooting line and the start of every episode are v1's
(``soccer_env_v1_cfg.py``). What changes is how the robot moves the ball:

* **Legs (frozen):** the kicking walker of stage 1 (``assets/go2_kick_walk_policy.pt``), not v0/v1's
  walking policy. It walks on command like the walking policy, and kicks with its right front leg
  when its kick input is on.
* **Decisions (trained):** a 4th output, "kick now". When it is positive and the ball lies in front
  of the right front leg (the kick zone, where stage 1 learned to kick), the kick starts: the robot
  stops and the kicking walker gets its kick input for 0.6 s. A request with the ball elsewhere is
  ignored. See :class:`go2_soccer.mdp.kick_action.WalkKickAction`.

  (A first trial let the kick start whenever the output exceeded 1.0 with the ball within 0.7 m.
  Most such kicks missed a ball the leg could not reach, and the network learned never to kick.)

Rules (as agreed on 3 December 2026):

* exactly one kick per episode, from behind the shooting line (crossing it ends the episode, as in v1);
* after the kick the robot stands; the episode ends when the ball scores, goes out, or is sure to stop
  short of both goal lines;
* any touch of the ball by anything other than the right front leg, or by the right front leg outside
  the kick, is a foul and ends the episode; so does a kick that misses the ball.

The decision network sees v1's 29 inputs plus one: whether the kick has been used.
"""

import os

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import field_v1 as fv1
from . import mdp
from .kick_walk_env_cfg import Go2KickWalkEnvCfg
from .soccer_env_v1_cfg import CONE_NAMES, Go2SoccerV1EnvCfg

KICK_WALK_ENV_CFG = Go2KickWalkEnvCfg()
"""Stage 1's task: the kicking walker's time step, joint action and 52 inputs are reused unchanged."""

KICK_WALK_POLICY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "go2_kick_walk_policy.pt")
"""Frozen kicking walker (TorchScript, 52 inputs -> 12 joint targets), exported from stage 1."""

ACTION_NAME = "walk_kick"


@configclass
class ActionsKickCfg:
    """Walking command plus "kick now"; the frozen kicking walker turns them into joint targets."""

    walk_kick = mdp.WalkKickActionCfg(
        asset_name="robot",
        policy_path=KICK_WALK_POLICY_PATH,
        low_level_decimation=KICK_WALK_ENV_CFG.decimation,
        low_level_actions=KICK_WALK_ENV_CFG.actions.joint_pos,
        low_level_observations=KICK_WALK_ENV_CFG.observations.policy,
        command_limits=(1.0, 1.0, 1.0),
        ball_name="ball",
        kick_threshold=0.0,
        kick_zone_x=KICK_WALK_ENV_CFG.commands.kick.zone_x,
        kick_zone_y=KICK_WALK_ENV_CFG.commands.kick.zone_y,
        kick_time=KICK_WALK_ENV_CFG.commands.kick.kick_time,
    )


@configclass
class ObservationsKickCfg:
    """What the decision network sees: v1's 29 numbers, then whether the kick is used (30)."""

    @configclass
    class PolicyCfg(ObsGroup):
        # order is the input layout of the network; do not reorder without a new task version
        ball_pos = ObsTerm(func=mdp.ball_pos_b, scale=0.25)  # 2
        ball_vel = ObsTerm(func=mdp.ball_vel_b, scale=0.5)  # 2
        goal_posts = ObsTerm(
            func=mdp.field_points_b, scale=0.25, params={"points": (fv1.GOAL_POST_LEFT, fv1.GOAL_POST_RIGHT)}
        )  # 4
        own_goal_posts = ObsTerm(
            func=mdp.field_points_b,
            scale=0.25,
            params={"points": (fv1.OWN_GOAL_POST_LEFT, fv1.OWN_GOAL_POST_RIGHT)},
        )  # 4
        cones = ObsTerm(
            func=mdp.objects_pos_b, scale=0.25, params={"asset_names": CONE_NAMES, "sort_by_distance": True}
        )  # 10
        line = ObsTerm(func=mdp.distance_behind_line, scale=0.25, params={"line_x": fv1.SHOOTING_LINE_X})  # 1
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel_xy)  # 2
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel_z)  # 1
        last_command = ObsTerm(func=mdp.last_walk_command, params={"action_name": ACTION_NAME})  # 3
        kick_used = ObsTerm(func=mdp.kick_used_flag, params={"action_name": ACTION_NAME})  # 1

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsKickCfg:
    """Rewards. Dense terms are in metres gained times weight; one-off terms pay their weight once."""

    goal = RewTerm(func=mdp.termination_bonus, weight=50.0, params={"term_name": "goal_scored"})
    own_goal = RewTerm(func=mdp.termination_bonus, weight=-50.0, params={"term_name": "own_goal"})
    ball_to_goal = RewTerm(func=mdp.ball_velocity_to_goal, weight=4.0)
    # guidance: walk to where the kicking walker kicks from. Stage 1 kicked balls lying 0.36-0.50 m
    # ahead of the base and 0-0.25 m to its right, so the spot is 0.43 m behind the ball and 0.12 m
    # to the left of the goal-to-ball line
    approach_spot = RewTerm(
        func=mdp.approach_kick_spot_before_kick,
        weight=2.0,
        params={"goal": fv1.GOAL_CENTER, "behind": 0.43, "left": 0.12, "action_name": ACTION_NAME},
    )
    kick_hit = RewTerm(func=mdp.kick_hit_bonus, weight=5.0, params={"action_name": ACTION_NAME})
    kick_aim = RewTerm(
        func=mdp.kick_aim_bonus, weight=3.0, params={"goal": fv1.GOAL_CENTER, "action_name": ACTION_NAME}
    )
    ball_out = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "ball_out"})
    kick_short = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "kick_short"})
    kick_missed = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "kick_missed"})
    illegal_touch = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "illegal_touch"})
    line_crossed = RewTerm(func=mdp.termination_bonus, weight=-20.0, params={"term_name": "line_crossed"})
    robot_fell = RewTerm(func=mdp.termination_bonus, weight=-20.0, params={"term_name": "robot_fell"})
    robot_out = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "robot_out"})
    time = RewTerm(func=mdp.is_alive, weight=-0.2)
    command_rate = RewTerm(func=mdp.walk_command_rate_l2, weight=-0.02)
    goal_rate = RewTerm(func=mdp.goal_rate_metric, weight=1.0e-6)


@configclass
class TerminationsKickCfg:
    """How an episode ends: v1's endings (``ball_short`` is replaced by ``kick_short``), plus the kick rules."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    goal_scored = DoneTerm(func=mdp.ball_in_goal, params={"goal_x": fv1.HALF_LENGTH, "half_width": fv1.HALF_GOAL})
    own_goal = DoneTerm(func=mdp.ball_in_goal, params={"goal_x": -fv1.HALF_LENGTH, "half_width": fv1.HALF_GOAL})
    ball_out = DoneTerm(func=mdp.ball_out_of_play, params={"goal_half_width": fv1.HALF_GOAL})
    kick_short = DoneTerm(func=mdp.kick_short, params={"action_name": ACTION_NAME})
    illegal_touch = DoneTerm(func=mdp.kick_illegal_touch, params={"action_name": ACTION_NAME})
    kick_missed = DoneTerm(func=mdp.kick_missed, params={"action_name": ACTION_NAME})
    line_crossed = DoneTerm(func=mdp.robot_over_line, params={"line_x": fv1.SHOOTING_LINE_X})
    robot_fell = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
    robot_out = DoneTerm(func=mdp.robot_out_of_bounds, params={"margin": 1.0})


@configclass
class Go2SoccerKickEnvCfg(Go2SoccerV1EnvCfg):
    """The v1 game with one right-front-leg kick, chosen by the decision network."""

    actions: ActionsKickCfg = ActionsKickCfg()
    observations: ObservationsKickCfg = ObservationsKickCfg()
    rewards: RewardsKickCfg = RewardsKickCfg()
    terminations: TerminationsKickCfg = TerminationsKickCfg()
