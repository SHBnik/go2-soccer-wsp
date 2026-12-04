"""The second kick game (``Go2-Soccer-Kick-v1``): a bigger field, a few kicks, and the body may move the ball.

Agreed on 3 December 2026 after watching the first kick game (``Go2-Soccer-Kick-v0``), where the robot
got stuck on cones and inside its own goal:

1. The field is twice the size: 12 m x 8 m (geometry in ``field_kick_v1.py``). The goals are twice as
   wide (1.2 m) and get a net (back and sides).
2. The shooting line is at the start of the third nearest the goal (x = +2), painted red. A kick starts
   only with the ball behind it, and the robot's base crossing it ends the episode (-20).
3. A few kicks per episode (3), all with the right front leg (the frozen kicking walker of stage 1).
4. The robot may move the ball with its body (dribble) before kicking. Only a ball whose last touch
   was a kick scores; a ball pushed into the goal ends the episode without a goal (-10).
5. Rewards: the goal (+50); every metre the ball gets closer to the goal (+4), and every metre a kick
   carries it closer (+6 more), so the further a kick sends the ball towards the goal, the more it
   pays; a bonus for kicking with no cone between the ball and the goal (+2); a small cost for
   touching a cone (-2 per second of contact).
6. A robot entering either goal ends the episode (-10), and so does a robot that barely moves for 2 s
   while the ball is still (-10).

The decision network sees v1's 29 inputs (for this field) plus two: the kicks left (as a fraction) and
whether a kick is under way. 31 inputs, 4 outputs, as before.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from . import field_kick_v1 as fk
from . import mdp
from .kick_walk_env_cfg import Go2KickWalkEnvCfg
from .soccer_env_cfg import _WHITE, LOW_LEVEL_ENV_CFG, _line
from .soccer_env_v1_cfg import CONE_NAMES, Go2SoccerV1EnvCfg, SoccerSceneV1Cfg, _RED
from .soccer_kick_env_cfg import KICK_WALK_POLICY_PATH

_KICK_WALK_ENV_CFG = Go2KickWalkEnvCfg()
"""Stage 1's task (own instance): the kicking walker's time step, joint action and 52 inputs."""

ACTION_NAME = "walk_kick"
_NET = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.80, 0.82, 0.85))


def _post(xy: tuple[float, float], name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CylinderCfg(
            radius=fk.GOAL_POST_RADIUS,
            height=fk.GOAL_HEIGHT,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=_WHITE,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], fk.GOAL_HEIGHT / 2.0)),
    )


def _crossbar(x: float, name: str) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CuboidCfg(size=(0.06, fk.GOAL_WIDTH + 4 * fk.GOAL_POST_RADIUS, 0.06), visual_material=_WHITE),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, 0.0, fk.GOAL_HEIGHT + 0.03)),
    )


def _net_panel(size: tuple[float, float, float], xy: tuple[float, float], name: str) -> RigidObjectCfg:
    """One panel of a goal net: a fixed thin box the ball and the robot collide with."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=_NET,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], size[2] / 2.0)),
    )


def _net(side: float, name: str) -> tuple[RigidObjectCfg, RigidObjectCfg, RigidObjectCfg]:
    """Back and side panels of the net of the goal at ``x = side * HALF_LENGTH``."""
    t, d, h = fk.NET_THICKNESS, fk.GOAL_DEPTH, fk.GOAL_HEIGHT
    outer = fk.HALF_GOAL + 2 * fk.GOAL_POST_RADIUS
    back = _net_panel((t, 2 * outer + 2 * t, h), (side * (fk.HALF_LENGTH + d + t / 2), 0.0), f"{name}Back")
    left = _net_panel((d, t, h), (side * (fk.HALF_LENGTH + d / 2), outer + t / 2), f"{name}Left")
    right = _net_panel((d, t, h), (side * (fk.HALF_LENGTH + d / 2), -(outer + t / 2)), f"{name}Right")
    return back, left, right


_NET_BACK, _NET_LEFT, _NET_RIGHT = _net(1.0, "GoalNet")
_OWN_NET_BACK, _OWN_NET_LEFT, _OWN_NET_RIGHT = _net(-1.0, "OwnGoalNet")


##
# Scene
##


@configclass
class SoccerSceneKickV1Cfg(SoccerSceneV1Cfg):
    """v1's scene (ball, cones, the robot) on a field twice the size, with goal nets."""

    # lines of the 12 m x 8 m field
    line_left = _line(fk.FIELD_LENGTH, fk.LINE_WIDTH, 0.0, fk.HALF_WIDTH, "LineLeft")
    line_right = _line(fk.FIELD_LENGTH, fk.LINE_WIDTH, 0.0, -fk.HALF_WIDTH, "LineRight")
    line_goal = _line(fk.LINE_WIDTH, fk.FIELD_WIDTH, fk.HALF_LENGTH, 0.0, "LineGoal")
    line_back = _line(fk.LINE_WIDTH, fk.FIELD_WIDTH, -fk.HALF_LENGTH, 0.0, "LineBack")
    line_halfway = _line(fk.LINE_WIDTH, fk.FIELD_WIDTH, 0.0, 0.0, "LineHalfway")
    line_third = _line(fk.LINE_WIDTH, fk.FIELD_WIDTH, -fk.SHOOTING_LINE_X, 0.0, "LineThird")
    # the shooting line, red and wider
    line_shooting = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LineShooting",
        spawn=sim_utils.CuboidCfg(size=(fk.SHOOTING_LINE_WIDTH, fk.FIELD_WIDTH, 0.008), visual_material=_RED),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(fk.SHOOTING_LINE_X, 0.0, 0.004)),
    )

    # the goal the robot attacks (+x) and its own goal (-x), 1.2 m wide, with nets
    goal_post_left: RigidObjectCfg = _post(fk.GOAL_POST_LEFT, "GoalPostLeft")
    goal_post_right: RigidObjectCfg = _post(fk.GOAL_POST_RIGHT, "GoalPostRight")
    goal_crossbar = _crossbar(fk.HALF_LENGTH, "GoalCrossbar")
    goal_net_back: RigidObjectCfg = _NET_BACK
    goal_net_left: RigidObjectCfg = _NET_LEFT
    goal_net_right: RigidObjectCfg = _NET_RIGHT
    own_goal_post_left: RigidObjectCfg = _post(fk.OWN_GOAL_POST_LEFT, "OwnGoalPostLeft")
    own_goal_post_right: RigidObjectCfg = _post(fk.OWN_GOAL_POST_RIGHT, "OwnGoalPostRight")
    own_goal_crossbar = _crossbar(-fk.HALF_LENGTH, "OwnGoalCrossbar")
    own_goal_net_back: RigidObjectCfg = _OWN_NET_BACK
    own_goal_net_left: RigidObjectCfg = _OWN_NET_LEFT
    own_goal_net_right: RigidObjectCfg = _OWN_NET_RIGHT


##
# MDP
##


@configclass
class ActionsKickV1Cfg:
    """Walking command plus "kick now" (up to 3 kicks); the frozen kicking walker turns them into joint targets."""

    walk_kick = mdp.MultiKickActionCfg(
        asset_name="robot",
        policy_path=KICK_WALK_POLICY_PATH,
        low_level_decimation=_KICK_WALK_ENV_CFG.decimation,
        low_level_actions=_KICK_WALK_ENV_CFG.actions.joint_pos,
        low_level_observations=_KICK_WALK_ENV_CFG.observations.policy,
        command_limits=(1.0, 1.0, 1.0),
        ball_name="ball",
        kick_threshold=0.0,
        kick_zone_x=_KICK_WALK_ENV_CFG.commands.kick.zone_x,
        kick_zone_y=_KICK_WALK_ENV_CFG.commands.kick.zone_y,
        kick_time=_KICK_WALK_ENV_CFG.commands.kick.kick_time,
        max_kicks=3,
        line_x=fk.SHOOTING_LINE_X,
        goal_center=fk.GOAL_CENTER,
        cone_names=CONE_NAMES,
        cone_radius=fk.CONE_COLLIDER_RADIUS,
    )


@configclass
class ObservationsKickV1Cfg:
    """What the decision network sees: 31 numbers, all relative to the robot."""

    @configclass
    class PolicyCfg(ObsGroup):
        # order is the input layout of the network; do not reorder without a new task version
        ball_pos = ObsTerm(func=mdp.ball_pos_b, scale=0.25)  # 2
        ball_vel = ObsTerm(func=mdp.ball_vel_b, scale=0.5)  # 2
        goal_posts = ObsTerm(
            func=mdp.field_points_b, scale=0.25, params={"points": (fk.GOAL_POST_LEFT, fk.GOAL_POST_RIGHT)}
        )  # 4
        own_goal_posts = ObsTerm(
            func=mdp.field_points_b, scale=0.25, params={"points": (fk.OWN_GOAL_POST_LEFT, fk.OWN_GOAL_POST_RIGHT)}
        )  # 4
        cones = ObsTerm(
            func=mdp.objects_pos_b, scale=0.25, params={"asset_names": CONE_NAMES, "sort_by_distance": True}
        )  # 10
        line = ObsTerm(func=mdp.distance_behind_line, scale=0.25, params={"line_x": fk.SHOOTING_LINE_X})  # 1
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel_xy)  # 2
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel_z)  # 1
        last_command = ObsTerm(func=mdp.last_walk_command, params={"action_name": ACTION_NAME})  # 3
        kicks_left = ObsTerm(func=mdp.kicks_left_fraction, params={"action_name": ACTION_NAME})  # 1
        kicking = ObsTerm(func=mdp.kicking_flag, params={"action_name": ACTION_NAME})  # 1

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsKickV1Cfg:
    """Start of an episode: robot, ball and cones anywhere on the first two thirds, not overlapping."""

    physics_material = LOW_LEVEL_ENV_CFG.events.physics_material
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )
    reset_layout = EventTerm(
        func=mdp.reset_soccer_layout,
        mode="reset",
        params={
            "robot_area": (fk.ROBOT_START_X, fk.ROBOT_START_Y),
            "ball_area": (fk.BALL_START_X, fk.BALL_START_Y),
            "cone_area": (fk.CONE_AREA_X, fk.CONE_AREA_Y),
            "cone_names": CONE_NAMES,
            "min_robot_ball": fk.MIN_ROBOT_BALL,
            "min_robot_cone": fk.MIN_ROBOT_CONE,
            "min_ball_cone": fk.MIN_BALL_CONE,
            "min_cone_cone": fk.MIN_CONE_CONE,
        },
    )


@configclass
class RewardsKickV1Cfg:
    """Rewards. Dense terms are in metres gained times weight; one-off terms pay their weight once."""

    goal = RewTerm(func=mdp.termination_bonus, weight=50.0, params={"term_name": "goal_scored"})
    goal_pushed = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "goal_pushed"})
    own_goal = RewTerm(func=mdp.termination_bonus, weight=-50.0, params={"term_name": "own_goal"})
    # every metre the ball gets closer to the goal, however it moves (dribbling included)
    ball_to_goal = RewTerm(func=mdp.ball_velocity_to_goal, weight=4.0, params={"goal": fk.GOAL_CENTER})
    # and every metre a kick carries it closer, once more: long kicks towards the goal pay most
    kick_distance = RewTerm(
        func=mdp.kicked_ball_to_goal, weight=6.0, params={"goal": fk.GOAL_CENTER, "action_name": ACTION_NAME}
    )
    # guidance: walk to where the kicking walker kicks from (0.43 m behind the ball, 0.12 m to the left of
    # the goal-to-ball line). Paid as the change of the distance, so it sums to zero over any round trip
    approach_spot = RewTerm(
        func=mdp.approach_kick_spot, weight=2.0, params={"goal": fk.GOAL_CENTER, "behind": 0.43, "left": 0.12}
    )
    kick_hit = RewTerm(func=mdp.multi_kick_hit_bonus, weight=3.0, params={"action_name": ACTION_NAME})
    kick_aim = RewTerm(
        func=mdp.multi_kick_aim_bonus, weight=2.0, params={"goal": fk.GOAL_CENTER, "action_name": ACTION_NAME}
    )
    kick_clear_shot = RewTerm(func=mdp.multi_kick_clear_shot, weight=2.0, params={"action_name": ACTION_NAME})
    kick_missed = RewTerm(func=mdp.multi_kick_miss, weight=-3.0, params={"action_name": ACTION_NAME})
    cone_touch = RewTerm(func=mdp.robot_touches_cone, weight=-2.0, params={"action_name": ACTION_NAME})
    ball_out = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "ball_out"})
    ball_short = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "ball_short"})
    line_crossed = RewTerm(func=mdp.termination_bonus, weight=-20.0, params={"term_name": "line_crossed"})
    robot_in_goal = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "robot_in_goal"})
    stalled = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "stalled"})
    robot_fell = RewTerm(func=mdp.termination_bonus, weight=-20.0, params={"term_name": "robot_fell"})
    robot_out = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "robot_out"})
    time = RewTerm(func=mdp.is_alive, weight=-0.2)
    command_rate = RewTerm(func=mdp.walk_command_rate_l2, weight=-0.02)
    goal_rate = RewTerm(func=mdp.goal_rate_metric, weight=1.0e-6)


@configclass
class TerminationsKickV1Cfg:
    """How an episode ends."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    goal_scored = DoneTerm(
        func=mdp.goal_by_kick, params={"goal_x": fk.HALF_LENGTH, "half_width": fk.HALF_GOAL, "action_name": ACTION_NAME}
    )
    goal_pushed = DoneTerm(
        func=mdp.goal_not_by_kick,
        params={"goal_x": fk.HALF_LENGTH, "half_width": fk.HALF_GOAL, "action_name": ACTION_NAME},
    )
    own_goal = DoneTerm(func=mdp.ball_in_goal, params={"goal_x": -fk.HALF_LENGTH, "half_width": fk.HALF_GOAL})
    ball_out = DoneTerm(
        func=mdp.ball_out_of_play,
        params={"goal_half_width": fk.HALF_GOAL, "half_length": fk.HALF_LENGTH, "half_width": fk.HALF_WIDTH},
    )
    ball_short = DoneTerm(
        func=mdp.ball_dead,
        params={
            "line_x": fk.SHOOTING_LINE_X,
            "reach": fk.BALL_REACH,
            "goal_x": fk.HALF_LENGTH,
            "action_name": ACTION_NAME,
        },
    )
    line_crossed = DoneTerm(func=mdp.robot_over_line, params={"line_x": fk.SHOOTING_LINE_X})
    robot_in_goal = DoneTerm(func=mdp.robot_in_goal, params={"half_length": fk.HALF_LENGTH, "half_goal": fk.HALF_GOAL})
    stalled = DoneTerm(func=mdp.robot_stalled, params={"window": 2.0, "action_name": ACTION_NAME})
    robot_fell = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
    robot_out = DoneTerm(
        func=mdp.robot_out_of_bounds,
        params={"margin": 1.0, "half_length": fk.HALF_LENGTH, "half_width": fk.HALF_WIDTH},
    )


##
# Environment
##


@configclass
class Go2SoccerKickV1EnvCfg(Go2SoccerV1EnvCfg):
    """Go2 dribbles and kicks (up to 3 times, right front leg) at a goal 4 m or more beyond a shooting line."""

    scene: SoccerSceneKickV1Cfg = SoccerSceneKickV1Cfg(num_envs=2048, env_spacing=16.0)
    actions: ActionsKickV1Cfg = ActionsKickV1Cfg()
    observations: ObservationsKickV1Cfg = ObservationsKickV1Cfg()
    events: EventsKickV1Cfg = EventsKickV1Cfg()
    rewards: RewardsKickV1Cfg = RewardsKickV1Cfg()
    terminations: TerminationsKickV1Cfg = TerminationsKickV1Cfg()

    def __post_init__(self):
        super().__post_init__()
        # a bigger field takes longer to cross: 30 s per episode (300 decisions)
        self.episode_length_s = 30.0
        # room for the contacts of the nets, posts and cones
        newton_mjwarp = self.sim.physics.newton_mjwarp
        newton_mjwarp.solver_cfg.njmax = 260
        newton_mjwarp.solver_cfg.nconmax = 120
        # camera for clips: above the right touchline, far enough back to see the whole field
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-0.5, -11.5, 9.0), lookat=(0.5, 0.0, 0.0))
