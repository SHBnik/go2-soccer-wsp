"""Measure the kicking walker of stage 1 (``Go2-Kick-Walk-Play-v0``): its kicks and its walking.

Every environment runs the kick schedule of stage 1 for ``--seconds``: walk on random commands, walk
slowly ahead, kick the ball put in front of it, stand. Reported:

* kicks: how many ended, and how each ended: a **hit** (the right front leg touched the ball first,
  during the kick), a **foul** (another part touched it first, or the right front leg outside the
  kick), or a **whiff** (nothing touched it);
* kick success = hits / kicks; right-leg accuracy = hits / (hits + fouls), i.e. of the kicks that
  touched the ball, the share where the right front leg did;
* ball speed after clean hits, along and across the robot's heading;
* walking: mean error between the commanded and the actual velocity while walking on random commands
  (to compare with the walking policy it started from, run with ``--inputs 48`` and that policy);
* falls.

Run it with Isaac Lab's Python, for example::

    isaaclab.bat -p scripts/evaluate_kick_walk.py --policy go2_soccer/assets/go2_kick_walk_policy.pt
    isaaclab.bat -p scripts/evaluate_kick_walk.py --policy go2_soccer/assets/go2_walk_policy.pt --inputs 48
"""

import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_rl.entrypoints.common import apply_env_overrides  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import go2_soccer  # noqa: E402
from go2_soccer.mdp import kick as K  # noqa: E402

TASK = go2_soccer.TASK_ID_KICK_WALK.replace("-v0", "-Play-v0")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the kicking walker (stage 1).")
    parser.add_argument("--policy", required=True, help="TorchScript walking policy (observations -> 12 joint actions).")
    parser.add_argument("--inputs", type=int, default=52, help="Inputs the policy takes (48 = the plain walking policy).")
    parser.add_argument("--num_envs", type=int, default=1000)
    parser.add_argument("--seconds", type=float, default=20.0, help="Simulated time per environment.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None, help="Write the result as JSON to this file.")
    add_launcher_args(parser)
    args_cli, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    env_cfg, _ = resolve_task_config(TASK, "")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    with launch_simulation(env_cfg, args):
        apply_env_overrides(args, env_cfg)
        env = gym.make(TASK, cfg=env_cfg)
        base = env.unwrapped
        robot = base.scene["robot"]
        kick: K.KickCommand = base.command_manager.get_term("kick")
        policy = torch.jit.load(args.policy, map_location=base.device).eval()

        steps = int(round(args.seconds / base.step_dt))
        falls = 0
        lin_err_sum = ang_err_sum = 0.0
        walk_samples = 0
        obs, _ = env.reset()
        for _ in range(steps):
            with torch.inference_mode():
                obs, _, terminated, _, _ = env.step(policy(obs["policy"][:, : args.inputs]))
            falls += int(terminated.sum())
            # walking on random commands (not around a kick)
            walking = kick.phase == K.IDLE
            if bool(walking.any()):
                cmd = base.command_manager.get_command("base_velocity")[walking]
                lin = robot.data.root_lin_vel_b.torch[walking, :2]
                ang = robot.data.root_ang_vel_b.torch[walking, 2]
                lin_err_sum += float((cmd[:, :2] - lin).norm(dim=-1).sum())
                ang_err_sum += float((cmd[:, 2] - ang).abs().sum())
                walk_samples += int(walking.sum())

        hits, fouls, whiffs = (int(t.sum()) for t in (kick.total_hits, kick.total_fouls, kick.total_whiffs))
        kicks = hits + fouls + whiffs
        speeds = torch.cat(kick.kick_speeds) if kick.kick_speeds else torch.zeros(0, 2, device=base.device)
        result = {
            "task": TASK,
            "policy": args.policy,
            "inputs": args.inputs,
            "seed": args.seed,
            "environments": base.num_envs,
            "seconds_each": steps * base.step_dt,
            "kicks": kicks,
            "hits": hits,
            "fouls": fouls,
            "whiffs": whiffs,
            "kick_success_rate": hits / kicks if kicks else None,
            "right_leg_accuracy": hits / (hits + fouls) if hits + fouls else None,
            "clean_hits_with_speed": int(speeds.shape[0]),
            "ball_speed_forward_mean": float(speeds[:, 0].mean()) if len(speeds) else None,
            "ball_speed_forward_std": float(speeds[:, 0].std()) if len(speeds) > 1 else None,
            "ball_speed_sideways_mean": float(speeds[:, 1].mean()) if len(speeds) else None,
            "walk_lin_vel_error_mean": lin_err_sum / walk_samples if walk_samples else None,
            "walk_yaw_rate_error_mean": ang_err_sum / walk_samples if walk_samples else None,
            "falls": falls,
            "falls_per_robot_minute": falls / (base.num_envs * steps * base.step_dt / 60.0),
        }
        print("\n===== Kicking walker evaluation =====")
        for key, value in result.items():
            print(f"  {key:<26} {value}")
        if args.output:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2)
            print(f"wrote {os.path.abspath(args.output)}")
        env.close()


if __name__ == "__main__":
    main()
