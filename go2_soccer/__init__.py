"""Go2 soccer: a Unitree Go2 pushes a ball into a goal (Isaac Lab 3).

Importing this package registers the Gymnasium task. Isaac Lab imports it automatically through
the ``isaaclab.tasks`` entry point declared in ``pyproject.toml``.

This package is the part both experiments share. Change it only together, and bump the task
version (``-v0`` -> ``-v1``) when a change alters the game, so results stay comparable.
"""

import gymnasium as gym

from . import agents

TASK_ID = "Go2-Soccer-Goal-v0"
"""Gymnasium id of the shared task, first version: one wide goal, ball in front of the robot."""

TASK_ID_V1 = "Go2-Soccer-Goal-v1"
"""Second version: two narrow goals, own-goal penalty, five cones, shooting line, wider starts."""

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.soccer_env:Go2SoccerEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.soccer_env_cfg:Go2SoccerEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2SoccerPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

TASK_ID_KICK_WALK = "Go2-Kick-Walk-v0"
"""Kicking experiment, stage 1: the walking policy also learns a right-front-leg kick."""

gym.register(
    id=TASK_ID_KICK_WALK,
    entry_point=f"{__name__}.soccer_env:BallDragEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_walk_env_cfg:Go2KickWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2KickWalkPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id=TASK_ID_KICK_WALK.replace("-v0", "-Play-v0"),
    entry_point=f"{__name__}.soccer_env:BallDragEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_walk_env_cfg:Go2KickWalkEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2KickWalkPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id=TASK_ID_V1,
    entry_point=f"{__name__}.soccer_env:Go2SoccerEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.soccer_env_v1_cfg:Go2SoccerV1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2SoccerV1PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

TASK_ID_KICK = "Go2-Soccer-Kick-v0"
"""Kicking experiment, stage 2: the v1 game with one kick, chosen by the decision network's 4th output."""

gym.register(
    id=TASK_ID_KICK,
    entry_point=f"{__name__}.soccer_env:Go2SoccerEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.soccer_kick_env_cfg:Go2SoccerKickEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2SoccerKickPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

TASK_ID_KICK_V1 = "Go2-Soccer-Kick-v1"
"""Second kick game: 12 m x 8 m field with goal nets, shooting line at x = +2, up to 3 kicks, dribbling allowed."""

gym.register(
    id=TASK_ID_KICK_V1,
    entry_point=f"{__name__}.soccer_env:Go2SoccerEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.soccer_kick_v1_env_cfg:Go2SoccerKickV1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2SoccerKickV1PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
