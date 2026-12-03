"""Configuration of the Go2 soccer task: scene, observations, actions, rewards, rules.

Control is split in two levels:

* **Legs (frozen).** Isaac Lab's stock Go2 flat-terrain walking policy, trained on
  ``Isaac-Velocity-Flat-UnitreeGo2`` and shipped in ``assets/go2_walk_policy.pt``. It runs at 50 Hz
  and turns a velocity command into joint targets. It is never trained here.
* **Decisions (trained).** A small network that runs at 10 Hz, sees the ball and the goal, and
  outputs the velocity command. This is the network to quantize, test out of distribution, or edit.
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

from . import field, mdp

LOW_LEVEL_ENV_CFG = UnitreeGo2FlatEnvCfg()
"""The task the frozen walking policy was trained on. Its time step, joint action and observation
layout are reused here unchanged, so the walking policy sees exactly what it was trained on."""

WALK_POLICY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "go2_walk_policy.pt")
"""Frozen walking policy (TorchScript)."""

DECISION_PERIOD = 5
"""Walking-policy steps per decision step: the walking policy runs at 50 Hz, decisions at 10 Hz."""

_WHITE = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.92))
_LINE_Z = 0.003
"""Height of the centre of the painted lines above the ground [m] (thin slabs, no collision)."""


def _line(size_x: float, size_y: float, x: float, y: float, name: str) -> AssetBaseCfg:
    """A painted line: a thin white slab without collision."""
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CuboidCfg(size=(size_x, size_y, 0.006), visual_material=_WHITE),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, _LINE_Z)),
    )


def _goal_post(xy: tuple[float, float], name: str) -> RigidObjectCfg:
    """A goal post: a fixed cylinder the ball and the robot collide with."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CylinderCfg(
            radius=field.GOAL_POST_RADIUS,
            height=field.GOAL_HEIGHT,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=_WHITE,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], field.GOAL_HEIGHT / 2.0)),
    )


##
# Scene
##


@configclass
class SoccerSceneCfg(InteractiveSceneCfg):
    """One small soccer field per environment: green ground, lines, one goal, a ball and a Go2."""

    # ground: same contact material as the walking policy was trained on, painted green
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.10, 0.36, 0.13)),
        debug_vis=False,
    )

    # robot
    robot: ArticulationCfg = replace(UNITREE_GO2_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    # ball
    ball: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=field.BALL_RADIUS,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=0.3),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.45, 0.05)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, field.BALL_RADIUS)),
    )

    # goal: two fixed posts with collision, and a crossbar that is only drawn
    goal_post_left: RigidObjectCfg = _goal_post(field.GOAL_POST_LEFT, "GoalPostLeft")
    goal_post_right: RigidObjectCfg = _goal_post(field.GOAL_POST_RIGHT, "GoalPostRight")
    goal_crossbar = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/GoalCrossbar",
        spawn=sim_utils.CuboidCfg(
            size=(0.06, field.GOAL_WIDTH + 4 * field.GOAL_POST_RADIUS, 0.06), visual_material=_WHITE
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(field.HALF_LENGTH, 0.0, field.GOAL_HEIGHT + 0.03)),
    )

    # painted lines (drawn only)
    line_left = _line(field.FIELD_LENGTH, field.LINE_WIDTH, 0.0, field.HALF_WIDTH, "LineLeft")
    line_right = _line(field.FIELD_LENGTH, field.LINE_WIDTH, 0.0, -field.HALF_WIDTH, "LineRight")
    line_goal = _line(field.LINE_WIDTH, field.FIELD_WIDTH, field.HALF_LENGTH, 0.0, "LineGoal")
    line_back = _line(field.LINE_WIDTH, field.FIELD_WIDTH, -field.HALF_LENGTH, 0.0, "LineBack")
    line_halfway = _line(field.LINE_WIDTH, field.FIELD_WIDTH, 0.0, 0.0, "LineHalfway")

    # light
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP
##


@configclass
class ActionsCfg:
    """The action is a walking command; the frozen walking policy turns it into joint targets."""

    walk_command = mdp.WalkCommandActionCfg(
        asset_name="robot",
        policy_path=WALK_POLICY_PATH,
        low_level_decimation=LOW_LEVEL_ENV_CFG.decimation,
        low_level_actions=LOW_LEVEL_ENV_CFG.actions.joint_pos,
        low_level_observations=LOW_LEVEL_ENV_CFG.observations.policy,
        command_limits=(1.0, 1.0, 1.0),
    )


@configclass
class ObservationsCfg:
    """What the decision network sees: 14 numbers, all relative to the robot."""

    @configclass
    class PolicyCfg(ObsGroup):
        # order is the input layout of the network; do not reorder without a new task version
        ball_pos = ObsTerm(func=mdp.ball_pos_b, scale=0.25)  # 2: ball position [m] x 0.25
        ball_vel = ObsTerm(func=mdp.ball_vel_b, scale=0.5)  # 2: ball velocity [m/s] x 0.5
        goal_posts = ObsTerm(func=mdp.goal_posts_b, scale=0.25)  # 4: left post, right post [m] x 0.25
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel_xy)  # 2: robot velocity [m/s]
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel_z)  # 1: robot turning rate [rad/s]
        last_command = ObsTerm(func=mdp.last_walk_command)  # 3: previous walking command

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Start-of-episode placement. Ranges are in the field frame."""

    # same robot foot friction as in the walking policy's training task
    physics_material = LOW_LEVEL_ENV_CFG.events.physics_material

    reset_robot = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-2.5, -0.8), "y": (-1.5, 1.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )
    reset_ball = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.2, 1.5), "y": (-1.2, 1.2)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("ball"),
        },
    )


@configclass
class RewardsCfg:
    """Rewards. Dense terms are in metres gained times weight; one-off terms pay their weight once."""

    goal = RewTerm(func=mdp.termination_bonus, weight=50.0, params={"term_name": "goal_scored"})
    ball_to_goal = RewTerm(func=mdp.ball_velocity_to_goal, weight=4.0)
    approach_ball = RewTerm(func=mdp.robot_approach_ball, weight=1.0)
    ball_out = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "ball_out"})
    robot_fell = RewTerm(func=mdp.termination_bonus, weight=-20.0, params={"term_name": "robot_fell"})
    robot_out = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "robot_out"})
    time = RewTerm(func=mdp.is_alive, weight=-0.2)
    command_rate = RewTerm(func=mdp.walk_command_rate_l2, weight=-0.02)
    # logs Metrics/goal_rate; the tiny weight only keeps the term active, it always returns zero
    goal_rate = RewTerm(func=mdp.goal_rate_metric, weight=1.0e-6)


@configclass
class TerminationsCfg:
    """The episode ends on a goal, on the ball leaving the field, on a fall, or after 20 s."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    goal_scored = DoneTerm(func=mdp.goal_scored)
    ball_out = DoneTerm(func=mdp.ball_out_of_field)
    robot_fell = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
    robot_out = DoneTerm(func=mdp.robot_out_of_bounds, params={"margin": 1.0})


##
# Environment
##


@configclass
class Go2SoccerEnvCfg(ManagerBasedRLEnvCfg):
    """Go2 pushes a ball into a goal."""

    sim: SimulationCfg = SimulationCfg(physics=RoughPhysicsCfg())
    scene: SoccerSceneCfg = SoccerSceneCfg(num_envs=2048, env_spacing=9.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    ball_drag: float = 0.8
    """Rolling resistance of the ball as a velocity decay rate [1/s]: a free ball slows as
    ``v(t) = v0 * exp(-ball_drag * t)`` and rolls ``v0 / ball_drag`` metres. 0 disables it."""

    def __post_init__(self):
        # timing: physics 200 Hz, walking policy 50 Hz, decisions 10 Hz
        self.sim.dt = LOW_LEVEL_ENV_CFG.sim.dt
        self.sim.render_interval = LOW_LEVEL_ENV_CFG.decimation
        self.decimation = LOW_LEVEL_ENV_CFG.decimation * DECISION_PERIOD
        self.episode_length_s = 20.0

        # physics: same settings as the walking policy's training task, with room for the extra
        # contacts of the ball and the goal posts
        self.sim.use_newton_actuators = LOW_LEVEL_ENV_CFG.sim.use_newton_actuators
        self.sim.physics_material = self.scene.terrain.physics_material
        newton_mjwarp = self.sim.physics.newton_mjwarp
        newton_mjwarp.solver_cfg.njmax = 150
        newton_mjwarp.solver_cfg.nconmax = 70
        self.sim.physics.default = newton_mjwarp

        # the walking policy runs on clean observations (it was trained with noise, so this is in range)
        for term in vars(self.actions).values():
            if hasattr(term, "low_level_observations"):
                term.low_level_observations.enable_corruption = False

        # camera for viewers and recorded clips: above the right touchline, looking at the field at the
        # world origin. With --num_envs 1 that is the only field (the grid of fields is centred on the origin).
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-1.0, -6.4, 4.8), lookat=(0.2, 0.0, 0.0))
