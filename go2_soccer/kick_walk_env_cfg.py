"""Stage 1 of the kicking experiment (``Go2-Kick-Walk-v0``): a walking policy that can also kick.

Starts from the frozen walking policy of v0/v1 (``assets/go2_walk_policy.pt``'s training task,
``Isaac-Velocity-Flat-UnitreeGo2``) and fine-tunes it. Everything of that task is kept: the robot, the
48 inputs, the 12 joint-target outputs, the walking rewards. Added:

* a ball, put in front of the robot for each kick and parked far away between kicks;
* four inputs after the 48 walking inputs: kick on (0/1), kick phase (0 -> 1 over the 0.6 s kick), and
  the ball position relative to the robot (heading frame, x and y, zero while the kick is off);
* rewards for kicking the ball with the right front leg, straight ahead and hard, and penalties for
  touching it with anything else, for touching it without being told to, and for missing it.

The kick schedule lives in :class:`go2_soccer.mdp.kick.KickCommand`.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg
from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2Rewards
from isaaclab_tasks.core.velocity.velocity_env_cfg import CommandsCfg, MySceneCfg, ObservationsCfg

from . import field, mdp
from .mdp.kick import KickCommandCfg

NUM_KICK_INPUTS = 4
"""Inputs added after the 48 walking inputs: kick on, kick phase, ball x, ball y."""


@configclass
class KickWalkSceneCfg(MySceneCfg):
    """The walking task's scene with a ball."""

    ball: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=field.BALL_RADIUS,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=0.3),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.85, 0.05)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, field.BALL_RADIUS)),
    )


@configclass
class KickWalkCommandsCfg(CommandsCfg):
    """Walking commands as before, then the kick schedule (which overrides them around kicks)."""

    kick = KickCommandCfg(asset_name="robot", ball_name="ball", velocity_command_name="base_velocity")


@configclass
class KickWalkObservationsCfg(ObservationsCfg):
    """The 48 walking inputs unchanged and in the same order, then the 4 kick inputs."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        kick_state = ObsTerm(func=mdp.generated_commands, params={"command_name": "kick"})  # 2: on, phase
        ball_pos = ObsTerm(func=mdp.ball_pos_when_kicking, params={"command_name": "kick"})  # 2: [m]

    policy: PolicyCfg = PolicyCfg()


@configclass
class KickWalkRewardsCfg(UnitreeGo2Rewards):
    """The walking rewards, plus the kick."""

    kick_hit = RewTerm(func=mdp.kick_hit, weight=10.0)
    kick_ball_forward = RewTerm(func=mdp.kick_ball_velocity, weight=4.0)
    kick_ball_sideways = RewTerm(func=mdp.kick_ball_velocity, weight=-2.0, params={"lateral": True})
    kick_foot_to_ball = RewTerm(func=mdp.kick_foot_to_ball, weight=2.0)
    kick_foul = RewTerm(func=mdp.kick_foul, weight=-10.0)
    kick_whiff = RewTerm(func=mdp.kick_whiff, weight=-3.0)
    fell = RewTerm(func=mdp.termination_bonus, weight=-10.0, params={"term_name": "base_contact"})


@configclass
class Go2KickWalkEnvCfg(UnitreeGo2FlatEnvCfg):
    """Walk on command, and kick the ball with the right front leg when the kick input is on."""

    scene: KickWalkSceneCfg = KickWalkSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: KickWalkCommandsCfg = KickWalkCommandsCfg()
    observations: KickWalkObservationsCfg = KickWalkObservationsCfg()
    rewards: KickWalkRewardsCfg = KickWalkRewardsCfg()

    ball_drag: float = 0.2
    """Rolling resistance of the ball [1/s], as in the v1 soccer game."""

    def __post_init__(self):
        super().__post_init__()
        # room for the ball's contacts
        newton_mjwarp = self.sim.physics.newton_mjwarp
        newton_mjwarp.solver_cfg.njmax = 90
        newton_mjwarp.solver_cfg.nconmax = 45
        self.commands.base_velocity.debug_vis = False


@configclass
class Go2KickWalkEnvCfg_PLAY(Go2KickWalkEnvCfg):
    """Fewer robots, for watching and evaluating."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.events.push_robot = None
