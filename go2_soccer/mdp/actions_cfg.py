"""Configuration of the walk-command action (decision network on top of a frozen walking policy)."""

from dataclasses import MISSING

from isaaclab.managers import ActionTermCfg, ObservationGroupCfg
from isaaclab.utils import configclass


@configclass
class WalkCommandActionCfg(ActionTermCfg):
    """Action term whose action is a walking command, executed by a frozen locomotion policy.

    See :class:`go2_soccer.mdp.actions.WalkCommandAction`.
    """

    class_type: type | str = "go2_soccer.mdp.actions:WalkCommandAction"

    asset_name: str = MISSING
    """Name of the robot in the scene."""

    policy_path: str = MISSING
    """Path of the frozen walking policy (TorchScript ``.pt``, observation tensor in, joint actions out)."""

    low_level_decimation: int = 4
    """Physics steps per walking-policy step. Must match the task the walking policy was trained on."""

    low_level_actions: ActionTermCfg = MISSING
    """Action term the walking policy drives (joint position targets)."""

    low_level_observations: ObservationGroupCfg = MISSING
    """Observation group the walking policy was trained on."""

    command_limits: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Largest forward [m/s], sideways [m/s] and turning [rad/s] command passed to the walking policy.

    The action is clamped to plus/minus these values, so no decision network (trained, quantized or
    edited by hand) can ask the walking policy for a command it was never trained on.
    """

    debug_vis: bool = False


@configclass
class WalkKickActionCfg(WalkCommandActionCfg):
    """Walking command plus a one-shot kick, executed by the frozen kicking walker.

    See :class:`go2_soccer.mdp.kick_action.WalkKickAction`. ``low_level_observations`` must be the
    kicking walker's group (with ``kick_state`` and ``ball_pos`` terms).
    """

    class_type: type | str = "go2_soccer.mdp.kick_action:WalkKickAction"

    ball_name: str = "ball"
    kick_threshold: float = 0.0
    """The kick starts when the fourth action exceeds this ..."""
    kick_zone_x: tuple[float, float] = (0.36, 0.50)
    """... and the ball's centre lies this far ahead of the robot's base (heading frame) [m] ..."""
    kick_zone_y: tuple[float, float] = (-0.25, 0.0)
    """... and this far to its left (negative: right) [m]. Together: in front of the right front leg,
    exactly where stage 1 put the ball for its kicks. (The kicking walker hit 98% of balls placed
    there, but only 79% of balls placed up to 3 cm outside it.)"""
    kick_time: float = 0.6
    """How long the kick input stays on [s]; must match the kicking walker's training (stage 1)."""


@configclass
class MultiKickActionCfg(WalkKickActionCfg):
    """Walking command plus up to ``max_kicks`` kicks per episode (the second kick game).

    See :class:`go2_soccer.mdp.multi_kick.MultiKickAction`.
    """

    class_type: type | str = "go2_soccer.mdp.multi_kick:MultiKickAction"

    max_kicks: int = 3
    """Kicks allowed per episode."""
    line_x: float = MISSING
    """Shooting line (field frame, x) [m]: a kick starts only with the ball behind it."""
    goal_center: tuple[float, float] = MISSING
    """Centre of the goal mouth the robot attacks (field frame) [m]."""
    cone_names: tuple[str, ...] = ()
    """Scene names of the cones (for cone contact and for the clear-shot check)."""
    cone_radius: float = 0.10
    """Radius of a cone's collider [m]."""
    cone_touch_tolerance: float = 0.02
    """A robot part closer than this to a cone's surface [m] counts as touching it."""
    clear_margin: float = 0.05
    """A cone closer than its radius plus the ball's plus this [m] to the ball-to-goal line blocks the shot."""
