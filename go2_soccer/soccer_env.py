"""Environment classes of the Go2 soccer tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import ManagerBasedRLEnv

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject

    from .soccer_env_cfg import Go2SoccerEnvCfg


class BallDragEnv(ManagerBasedRLEnv):
    """Manager-based RL environment plus the one piece of ball physics the managers do not cover.

    A sphere on a plane keeps rolling for ever in both physics backends, so the ball gets a linear
    drag force here, ``F = -ball_drag * mass * v`` (horizontal only). It is applied by the environment
    rather than through a solver setting so that it behaves the same on Newton and on PhysX. The
    config must have a ``ball_drag`` field and the scene a ``ball``.
    """

    def step(self, action: torch.Tensor):
        self._apply_ball_drag()
        return super().step(action)

    def _apply_ball_drag(self) -> None:
        """Set the drag force on the ball for the coming environment step.

        The force is held constant over the step. With drag rates around 1 /s and steps of 0.1 s this
        is a 5-10 % error in the decay over one step, which is fine for rolling resistance.
        """
        if self.cfg.ball_drag <= 0.0:
            return
        ball: RigidObject = self.scene["ball"]
        if not hasattr(self, "_ball_drag_force"):
            self._ball_drag_force = torch.zeros(self.num_envs, 1, 3, device=self.device)
        mass = ball.data.body_mass.torch[:, 0]
        self._ball_drag_force[:, 0, :2] = -self.cfg.ball_drag * mass.unsqueeze(-1) * ball.data.root_lin_vel_w.torch[:, :2]
        ball.permanent_wrench_composer.set_forces_and_torques_index(forces=self._ball_drag_force, is_global=True)


class Go2SoccerEnv(BallDragEnv):
    """The soccer environment: ball drag, and the walking policy run between physics steps."""

    cfg: Go2SoccerEnvCfg

    def __init__(self, cfg: Go2SoccerEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        # The frozen walking policy has to run between the physics steps of one decision step (every
        # 4th of 20). On Newton, Isaac Lab would otherwise run all 20 physics steps in one call and
        # apply the action once, which leaves the legs without control for 0.1 s and the robot falls.
        # Ask for one physics step per call instead; the action term then runs the walking policy
        # at its own 50 Hz. PhysX already steps this way.
        if self._physics_handles_decimation:
            self.sim.physics_manager.set_decimation(1)
            self._physics_handles_decimation = False
