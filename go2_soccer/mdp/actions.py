"""Walk-command action: the decision network says where to walk, a frozen policy moves the legs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ObservationManager
from isaaclab.utils import instantiate
from isaaclab.utils.assets import check_file_path, read_file

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions_cfg import WalkCommandActionCfg


class WalkCommandAction(ActionTerm):
    """Turn a 3-D action into a walking command and let a frozen locomotion policy execute it.

    The action is ``(forward velocity [m/s], sideways velocity [m/s], turning rate [rad/s])`` in the
    robot's base frame. It is clamped to ``cfg.command_limits`` and fed, as the velocity command, to the
    frozen walking policy, which runs every ``cfg.low_level_decimation`` physics steps and outputs joint
    position targets. The walking policy's weights are never trained or changed here.

    Adapted from Isaac Lab's ``PreTrainedPolicyAction`` (navigation task), with command clamping and
    a per-environment reset of the walking policy's action memory. Isaac Lab is Copyright (c) 2022-2026,
    the Isaac Lab Project Developers, BSD-3-Clause (https://github.com/isaac-sim/IsaacLab).
    """

    cfg: WalkCommandActionCfg

    def __init__(self, cfg: WalkCommandActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]

        # frozen walking policy
        if not check_file_path(cfg.policy_path):
            raise FileNotFoundError(f"Walking policy file '{cfg.policy_path}' does not exist.")
        self.policy = torch.jit.load(read_file(cfg.policy_path)).to(env.device).eval()
        for param in self.policy.parameters():
            param.requires_grad_(False)

        self._raw_actions = torch.zeros(self.num_envs, 3, device=self.device)
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        self._limits = torch.tensor(cfg.command_limits, device=self.device)

        # joint-level action term the walking policy drives
        self._low_level_action_term: ActionTerm = instantiate(cfg.low_level_actions, env)
        self.low_level_actions = torch.zeros(self.num_envs, self._low_level_action_term.action_dim, device=self.device)

        # the walking policy observes its own last action and the velocity command; both live here
        low_level_obs_cfg = cfg.low_level_observations
        low_level_obs_cfg.actions.func = lambda dummy_env: self.low_level_actions
        low_level_obs_cfg.actions.params = dict()
        low_level_obs_cfg.velocity_commands.func = lambda dummy_env: self._commands
        low_level_obs_cfg.velocity_commands.params = dict()
        self._low_level_obs_manager = ObservationManager({"ll_policy": low_level_obs_cfg}, env)

        self._counter = 0

    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """The clamped walking command (forward [m/s], sideways [m/s], turning [rad/s])."""
        return self._commands

    """
    Operations.
    """

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._commands[:] = torch.clamp(actions, -self._limits, self._limits)

    def apply_actions(self):
        if self._counter % self.cfg.low_level_decimation == 0:
            low_level_obs = self._low_level_obs_manager.compute_group("ll_policy")
            self.low_level_actions[:] = self.policy(low_level_obs)
            self._low_level_action_term.process_actions(self.low_level_actions)
            self._counter = 0
        self._low_level_action_term.apply_actions()
        self._counter += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._low_level_action_term.reset(env_ids=env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0.0
        self._commands[ids] = 0.0
        self.low_level_actions[ids] = 0.0
