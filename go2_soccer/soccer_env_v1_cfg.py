"""Configuration of the v1 game (``Go2-Soccer-Goal-v1``): the v0 game made harder.

Changes from v0 (``soccer_env_cfg.py``), as agreed on 3 December 2026:

1. A goal at each end, both half as wide as v0's. The far one (+x) is the target.
2. Own goal: the ball into the near goal (-x) costs 50 and ends the episode.
3. Five solid traffic cones, at random places each episode, on the robot's half only. The decision
   network sees where they are.
4. A shooting line on the halfway line, painted red. The robot's base crossing it ends the episode
   with a penalty, so the robot has to shoot from its own half.
5. The robot and the ball each start anywhere on the robot's half.

Unchanged: the field size, the ball, the frozen walking policy, the 10 Hz decisions and the output
(a walking command). The environment class is the same as v0's.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import field_v1 as fv1
from . import mdp
from .soccer_env_cfg import _WHITE, LOW_LEVEL_ENV_CFG, Go2SoccerEnvCfg, SoccerSceneCfg, _goal_post, _line

CONE_NAMES = tuple(f"cone_{i}" for i in range(fv1.NUM_CONES))
"""Scene names of the cones."""

_ORANGE = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.28, 0.0))
_RED = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.05, 0.05))
_YELLOW = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.85, 0.05))


def _crossbar(x: float, name: str) -> AssetBaseCfg:
    """The drawn crossbar of a goal at ``x`` (no collision; the ball stays under it)."""
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CuboidCfg(
            size=(0.06, fv1.GOAL_WIDTH + 4 * fv1.GOAL_POST_RADIUS, 0.06), visual_material=_WHITE
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, 0.0, fv1.GOAL_HEIGHT + 0.03)),
    )


def _cone(index: int) -> RigidObjectCfg:
    """A traffic cone: a fixed body that is drawn as a cone. Its collider is added by ``_cone_collider``."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + f"Cone{index}",
        spawn=sim_utils.ConeCfg(
            radius=fv1.CONE_RADIUS,
            height=fv1.CONE_HEIGHT,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            visual_material=_ORANGE,
        ),
        # parked in a row; the reset event places the cones at the start of every episode
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-1.5, -1.6 + 0.8 * index, fv1.CONE_HEIGHT / 2.0)),
    )


def _cone_collider(index: int) -> AssetBaseCfg:
    """The cone's collision shape: a hidden cylinder inside the drawn cone, moving with it."""
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + f"Cone{index}/Collider",
        spawn=sim_utils.CylinderCfg(
            radius=fv1.CONE_COLLIDER_RADIUS,
            height=fv1.CONE_HEIGHT,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visible=False,
        ),
    )


##
# Scene
##


@configclass
class SoccerSceneV1Cfg(SoccerSceneCfg):
    """The v0 field with two narrow goals, a red shooting line and five cones."""

    # the ball is yellow here so it cannot be mistaken for an orange cone; physics as in v0
    ball: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=fv1.BALL_RADIUS,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=0.3),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
            visual_material=_YELLOW,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-1.0, 0.0, fv1.BALL_RADIUS)),
    )

    # the goal the robot attacks (+x), now half as wide
    goal_post_left: RigidObjectCfg = _goal_post(fv1.GOAL_POST_LEFT, "GoalPostLeft")
    goal_post_right: RigidObjectCfg = _goal_post(fv1.GOAL_POST_RIGHT, "GoalPostRight")
    goal_crossbar = _crossbar(fv1.HALF_LENGTH, "GoalCrossbar")

    # the shooting line: the halfway line, painted red and wider
    line_halfway = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LineHalfway",
        spawn=sim_utils.CuboidCfg(size=(fv1.SHOOTING_LINE_WIDTH, fv1.FIELD_WIDTH, 0.008), visual_material=_RED),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(fv1.SHOOTING_LINE_X, 0.0, 0.004)),
    )

    # the robot's own goal (-x)
    own_goal_post_left: RigidObjectCfg = _goal_post(fv1.OWN_GOAL_POST_LEFT, "OwnGoalPostLeft")
    own_goal_post_right: RigidObjectCfg = _goal_post(fv1.OWN_GOAL_POST_RIGHT, "OwnGoalPostRight")
    own_goal_crossbar = _crossbar(-fv1.HALF_LENGTH, "OwnGoalCrossbar")

    # traffic cones (bodies first, then their colliders, which are spawned under them)
    cone_0: RigidObjectCfg = _cone(0)
    cone_1: RigidObjectCfg = _cone(1)
    cone_2: RigidObjectCfg = _cone(2)
    cone_3: RigidObjectCfg = _cone(3)
    cone_4: RigidObjectCfg = _cone(4)
    cone_0_collider = _cone_collider(0)
    cone_1_collider = _cone_collider(1)
    cone_2_collider = _cone_collider(2)
    cone_3_collider = _cone_collider(3)
    cone_4_collider = _cone_collider(4)


##
# MDP
##


@configclass
class ObservationsV1Cfg:
    """What the decision network sees: 29 numbers, all relative to the robot."""

    @configclass
    class PolicyCfg(ObsGroup):
        # order is the input layout of the network; do not reorder without a new task version
        ball_pos = ObsTerm(func=mdp.ball_pos_b, scale=0.25)  # 2: ball position [m] x 0.25
        ball_vel = ObsTerm(func=mdp.ball_vel_b, scale=0.5)  # 2: ball velocity [m/s] x 0.5
        goal_posts = ObsTerm(  # 4: target goal, left post, right post [m] x 0.25
            func=mdp.field_points_b, scale=0.25, params={"points": (fv1.GOAL_POST_LEFT, fv1.GOAL_POST_RIGHT)}
        )
        own_goal_posts = ObsTerm(  # 4: own goal, left post, right post [m] x 0.25
            func=mdp.field_points_b,
            scale=0.25,
            params={"points": (fv1.OWN_GOAL_POST_LEFT, fv1.OWN_GOAL_POST_RIGHT)},
        )
        cones = ObsTerm(  # 10: the five cones, nearest first [m] x 0.25
            func=mdp.objects_pos_b, scale=0.25, params={"asset_names": CONE_NAMES, "sort_by_distance": True}
        )
        line = ObsTerm(  # 1: distance of the robot's base behind the shooting line [m] x 0.25
            func=mdp.distance_behind_line, scale=0.25, params={"line_x": fv1.SHOOTING_LINE_X}
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel_xy)  # 2: robot velocity [m/s]
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel_z)  # 1: robot turning rate [rad/s]
        last_command = ObsTerm(func=mdp.last_walk_command)  # 3: previous walking command

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsV1Cfg:
    """Start-of-episode placement: robot, ball and cones anywhere on the robot's half, not overlapping."""

    # same robot foot friction as in the walking policy's training task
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
            "robot_area": (fv1.ROBOT_START_X, fv1.ROBOT_START_Y),
            "ball_area": (fv1.BALL_START_X, fv1.BALL_START_Y),
            "cone_area": (fv1.CONE_AREA_X, fv1.CONE_AREA_Y),
            "cone_names": CONE_NAMES,
            "min_robot_ball": fv1.MIN_ROBOT_BALL,
            "min_robot_cone": fv1.MIN_ROBOT_CONE,
            "min_ball_cone": fv1.MIN_BALL_CONE,
            "min_cone_cone": fv1.MIN_CONE_CONE,
        },
    )


@configclass
class RewardsV1Cfg:
    """Rewards. Dense terms are in metres gained times weight; one-off terms pay their weight once."""

    goal = RewTerm(func=mdp.termination_bonus, weight=50.0, params={"term_name": "goal_scored"})
    own_goal = RewTerm(func=mdp.termination_bonus, weight=-50.0, params={"term_name": "own_goal"})
    ball_to_goal = RewTerm(func=mdp.ball_velocity_to_goal, weight=4.0)
    # guidance: get behind the ball, on the line from the goal through the ball (v0 paid closing on the
    # ball itself, which was enough when the ball always lay between the robot and the goal)
    approach_spot = RewTerm(
        func=mdp.approach_kick_spot, weight=2.0, params={"goal": fv1.GOAL_CENTER, "behind": 0.45}
    )
    ball_out = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "ball_out"})
    ball_short = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "ball_short"})
    line_crossed = RewTerm(func=mdp.termination_bonus, weight=-20.0, params={"term_name": "line_crossed"})
    robot_fell = RewTerm(func=mdp.termination_bonus, weight=-20.0, params={"term_name": "robot_fell"})
    robot_out = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "robot_out"})
    time = RewTerm(func=mdp.is_alive, weight=-0.2)
    command_rate = RewTerm(func=mdp.walk_command_rate_l2, weight=-0.02)
    # logs Metrics/goal_rate; the tiny weight only keeps the term active, it always returns zero
    goal_rate = RewTerm(func=mdp.goal_rate_metric, weight=1.0e-6)


@configclass
class TerminationsV1Cfg:
    """How an episode ends."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    goal_scored = DoneTerm(func=mdp.ball_in_goal, params={"goal_x": fv1.HALF_LENGTH, "half_width": fv1.HALF_GOAL})
    own_goal = DoneTerm(func=mdp.ball_in_goal, params={"goal_x": -fv1.HALF_LENGTH, "half_width": fv1.HALF_GOAL})
    ball_out = DoneTerm(func=mdp.ball_out_of_play, params={"goal_half_width": fv1.HALF_GOAL})
    ball_short = DoneTerm(func=mdp.ball_short, params={"line_x": fv1.SHOOTING_LINE_X, "reach": fv1.BALL_REACH})
    line_crossed = DoneTerm(func=mdp.robot_over_line, params={"line_x": fv1.SHOOTING_LINE_X})
    robot_fell = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
    robot_out = DoneTerm(func=mdp.robot_out_of_bounds, params={"margin": 1.0})


##
# Environment
##


@configclass
class Go2SoccerV1EnvCfg(Go2SoccerEnvCfg):
    """Go2 shoots a ball from its own half into a narrow goal, past cones, without scoring an own goal."""

    scene: SoccerSceneV1Cfg = SoccerSceneV1Cfg(num_envs=2048, env_spacing=9.0)
    observations: ObservationsV1Cfg = ObservationsV1Cfg()
    rewards: RewardsV1Cfg = RewardsV1Cfg()
    terminations: TerminationsV1Cfg = TerminationsV1Cfg()
    events: EventsV1Cfg = EventsV1Cfg()

    ball_drag: float = 0.2
    """Rolling resistance of the ball as a velocity decay rate [1/s] (see v0); a quarter of v0's.

    The robot pushes the ball at 1.0 to 1.4 m/s at most (measured). With v0's 0.8 such a ball stops
    after about 1.5 m, so a shot from behind the halfway line could never reach the goal 3 m away.
    At 0.2 it rolls ``v0 / 0.2`` = 5 to 7 m, and a 1 m/s shot from the line arrives at 0.4 m/s."""

    def __post_init__(self):
        super().__post_init__()
        # room for the contacts of the extra goal posts and the cones
        newton_mjwarp = self.sim.physics.newton_mjwarp
        newton_mjwarp.solver_cfg.njmax = 200
        newton_mjwarp.solver_cfg.nconmax = 90
