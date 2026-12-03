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
