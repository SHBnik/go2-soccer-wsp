"""PPO (rsl_rl) configurations: the decision networks of v0, v1 and the kick game, and the kicking walker."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg


@configclass
class Go2SoccerPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Baseline: a 14 -> 64 -> 64 -> 3 ReLU network without input normalization.

    The actor is kept small and plain on purpose (no normalizer, no recurrent state, piecewise-linear
    activations), so that it is easy to quantize to int8 and small enough to read and edit by hand.
    """

    num_steps_per_env = 32
    max_iterations = 1000
    save_interval = 100
    experiment_name = "go2_soccer"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[64, 64],
        activation="relu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128],
        activation="relu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go2SoccerV1PPORunnerCfg(Go2SoccerPPORunnerCfg):
    """v1 baseline: a 29 -> 128 -> 128 -> 3 ReLU network without input normalization.

    Wider than v0's network because it has twice the inputs (cones, both goals, the line) and a
    harder job; still plain enough to quantize and edit.
    """

    max_iterations = 3000
    experiment_name = "go2_soccer_v1"
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128],
        activation="relu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 256],
        activation="relu",
        obs_normalization=False,
    )

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        # weaker entropy bonus than v0: with v0's 0.005 the action noise grew from 0.5 to 0.8 in the
        # first 200 iterations of v1, before the policy had found anything to do with the ball.
        # But at 0.002 the noise collapses to ~0.05 by iteration 500 and learning stalls: the kept v1
        # and kick-game networks were resumed from iteration 500 with
        # agent.algorithm.entropy_coef=0.005 (see the README)
        self.algorithm.entropy_coef = 0.002


@configclass
class Go2SoccerKickPPORunnerCfg(Go2SoccerV1PPORunnerCfg):
    """Stage 2 of the kicking experiment: a 30 -> 128 -> 128 -> 4 ReLU network (v1's, one more input and output)."""

    experiment_name = "go2_soccer_kick"


@configclass
class Go2SoccerKickV1PPORunnerCfg(Go2SoccerV1PPORunnerCfg):
    """The second kick game: a 31 -> 128 -> 128 -> 4 ReLU network, entropy bonus 0.005 from the start.

    (v1 and the first kick game stalled at 0.002 and had to be resumed with 0.005; see the README.)
    """

    max_iterations = 2000
    experiment_name = "go2_soccer_kick_v1"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.005


@configclass
class Go2KickWalkPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """Stage 1 of the kicking experiment: fine-tune the walking policy (52 -> 128 -> 128 -> 128 -> 12, ELU).

    Same network and PPO settings as the walking policy's training, so its weights load unchanged (the
    first layer gets zero weights for the 4 new inputs, see ``scripts/expand_walk_policy.py``). Start
    it with ``--checkpoint <expanded checkpoint> --no-resume_optimizer_state``. Lower learning rate and
    entropy bonus, so fine-tuning does not wash out the walking it starts from.
    """

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 1500
        self.save_interval = 100
        self.experiment_name = "go2_kick_walk"
        self.algorithm.learning_rate = 3.0e-4
        self.algorithm.entropy_coef = 0.003
