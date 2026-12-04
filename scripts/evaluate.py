"""Measure how often a decision network scores on the Go2 soccer task.

Shared by both experiments: every result (baseline, quantized, out-of-distribution, edited
weights) should come from this script, so the numbers are comparable.

Each environment plays exactly one episode from a fresh start, and the script stops when all of
them have ended. One episode per environment avoids the bias of "first N episodes to finish",
which over-counts short episodes.

Run it with Isaac Lab's Python, for example::

    isaaclab.bat -p scripts/evaluate.py --policy checkpoints/baseline/policy.pt
    isaaclab.bat -p scripts/evaluate.py --policy random --num_envs 500
    isaaclab.bat -p scripts/evaluate.py --policy my_int8.pt --policy_device cpu --output result.json
    isaaclab.bat -p scripts/evaluate.py --policy checkpoints/baseline/policy.pt env.ball_drag=0.3

``--policy`` is ``zero``, ``random``, or a TorchScript file that maps the observation tensor to the
action tensor: ``(N, 14)`` to ``(N, 3)`` for v0, ``(N, 29)`` to ``(N, 3)`` for v1 and ``(N, 30)`` to
``(N, 4)`` for the kick game (``--task``). This is what Isaac Lab's ``play.py`` writes to
``exported/policy.pt``, or ``scripts/export_mlp_policy.py``. Anything after the options is passed to
the task config as an override.

For the kick game it also reports kick success (kicks that hit the ball) and right-leg accuracy
(first touches of the ball made by the right front leg). For the second kick game (``Go2-Soccer-Kick-v1``,
``(N, 31)`` to ``(N, 4)``, a few kicks per episode) it reports kicks per episode, kick success, goals per
kick, and how far kicks carried the ball towards the goal.
"""

import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_rl.entrypoints.common import (  # noqa: E402
    add_video_args,
    apply_env_overrides,
    apply_video_recording,
    close_env,
    enable_cameras_for_video,
    pre_launch_video_config,
)
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import go2_soccer  # noqa: E402

OUTCOME_PRIORITY = [
    "goal_scored",
    "own_goal",
    "goal_pushed",
    "ball_out",
    "ball_short",
    "kick_short",
    "illegal_touch",
    "kick_missed",
    "line_crossed",
    "robot_in_goal",
    "stalled",
    "robot_fell",
    "robot_out",
    "time_out",
]
"""If two endings fire on the same step, the earlier one in this list is the one counted."""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a decision network on the Go2 soccer task.")
    parser.add_argument("--policy", required=True, help="'zero', 'random', or a TorchScript file (obs -> action).")
    parser.add_argument("--task", default=go2_soccer.TASK_ID, help="Task id.")
    parser.add_argument("--num_envs", type=int, default=1000, help="Number of episodes (one per environment).")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the environment and of the random policy.")
    parser.add_argument("--policy_device", default=None, help="Device the network runs on. Default: the sim device.")
    parser.add_argument("--output", default=None, help="Write the result as JSON to this file.")
    parser.add_argument("--video_dir", default=None, help="Where --video clips go. Default: logs/go2_soccer_eval.")
    add_video_args(parser, action="the evaluation")
    add_launcher_args(parser)
    args_cli, hydra_args = setup_preset_cli(parser)
    enable_cameras_for_video(args_cli)
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


def _load_policy(spec: str, num_envs: int, action_dim: int, sim_device: str, policy_device: str | None):
    """Return a function mapping the observation tensor to an action tensor on the sim device."""
    if spec == "zero":
        return lambda obs: torch.zeros(num_envs, action_dim, device=sim_device)
    if spec == "random":
        return lambda obs: 2.0 * torch.rand(num_envs, action_dim, device=sim_device) - 1.0
    if not os.path.isfile(spec):
        raise SystemExit(f"Policy file not found: {spec}")
    device = policy_device or sim_device
    module = torch.jit.load(spec, map_location=device).eval()
    return lambda obs: module(obs.to(device)).to(sim_device)


def main() -> None:
    args_cli = _parse_args()
    torch.manual_seed(args_cli.seed)

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    env_cfg.seed = args_cli.seed
    pre_launch_video_config(env_cfg, args_cli)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        apply_env_overrides(args_cli, env_cfg)
        video_dir = os.path.abspath(args_cli.video_dir or os.path.join("logs", "go2_soccer_eval"))
        apply_video_recording(env_cfg, video_dir, args_cli, subdir="eval")

        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        base = env.unwrapped
        num_envs, device = base.num_envs, base.device
        action_dim = base.action_manager.total_action_dim
        policy = _load_policy(args_cli.policy, num_envs, action_dim, device, args_cli.policy_device)

        term_names = list(base.termination_manager.active_terms)
        ordered = [n for n in OUTCOME_PRIORITY if n in term_names] + [n for n in term_names if n not in OUTCOME_PRIORITY]

        outcome = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        length = torch.zeros(num_envs, dtype=torch.long, device=device)

        # kick game: the action term keeps the kick state of the episode that just ended
        kick_term = next(
            (base.action_manager.get_term(n) for n in base.action_manager.active_terms
             if hasattr(base.action_manager.get_term(n), "ended_kick_used")),
            None,
        )
        # second kick game: several kicks per episode, counted by the action term
        multi_term = next(
            (base.action_manager.get_term(n) for n in base.action_manager.active_terms
             if hasattr(base.action_manager.get_term(n), "ended_kicks")),
            None,
        )
        if multi_term is not None:
            n_kicks = torch.zeros(num_envs, dtype=torch.long, device=device)
            n_hits = torch.zeros(num_envs, dtype=torch.long, device=device)
            n_misses = torch.zeros(num_envs, dtype=torch.long, device=device)
            progress = torch.zeros(num_envs, device=device)
        if kick_term is not None:
            kicked = torch.zeros(num_envs, dtype=torch.bool, device=device)
            hit = torch.zeros(num_envs, dtype=torch.bool, device=device)
            first_touch = torch.full((num_envs,), -1, dtype=torch.long, device=device)

        obs, _ = env.reset()
        for step in range(int(base.max_episode_length) + 1):
            with torch.inference_mode():
                obs, _, terminated, truncated, _ = env.step(policy(obs["policy"]))
            ended_now = (terminated | truncated) & (outcome < 0)
            if ended_now.any():
                length[ended_now] = step + 1
                for index, name in enumerate(ordered):
                    fired = base.termination_manager.get_term(name) & ended_now & (outcome < 0)
                    outcome[fired] = index
                if multi_term is not None:
                    n_kicks[ended_now] = multi_term.ended_kicks[ended_now]
                    n_hits[ended_now] = multi_term.ended_hits[ended_now]
                    n_misses[ended_now] = multi_term.ended_misses[ended_now]
                    progress[ended_now] = multi_term.ended_kick_progress[ended_now]
                if kick_term is not None:
                    kicked[ended_now] = kick_term.ended_kick_used[ended_now]
                    hit[ended_now] = kick_term.ended_hit[ended_now]
                    first_touch[ended_now] = kick_term.ended_first_touch[ended_now]
            if bool((outcome >= 0).all()):
                break

        step_dt = float(base.step_dt)
        counts = {name: int((outcome == index).sum()) for index, name in enumerate(ordered)}
        unfinished = int((outcome < 0).sum())
        goals = outcome == ordered.index("goal_scored")
        result = {
            "task": args_cli.task,
            "policy": args_cli.policy,
            "seed": args_cli.seed,
            "episodes": num_envs,
            "goal_rate": counts["goal_scored"] / num_envs,
            "counts": counts,
            "unfinished": unfinished,
            "mean_time_to_goal_s": float(length[goals].float().mean() * step_dt) if bool(goals.any()) else None,
            "mean_episode_time_s": float(length[outcome >= 0].float().mean() * step_dt),
            "overrides": sys.argv[1:],
        }
        if kick_term is not None:
            from go2_soccer.mdp.kick import KICK_SEGMENTS, SEGMENT_NAMES

            touched = first_touch >= 0
            right_leg_first = touched & ((first_touch == KICK_SEGMENTS[0]) | (first_touch == KICK_SEGMENTS[1]))
            num_kicks, num_touched = int(kicked.sum()), int(touched.sum())
            result["kick"] = {
                "episodes_with_kick": num_kicks,
                "kicks_that_hit": int((kicked & hit).sum()),
                "kick_success_rate": int((kicked & hit).sum()) / num_kicks if num_kicks else None,
                "episodes_with_ball_touched": num_touched,
                "right_leg_first_touch_rate": int(right_leg_first.sum()) / num_touched if num_touched else None,
                "first_touch_by_part": {
                    name: int((first_touch == index).sum()) for index, name in enumerate(SEGMENT_NAMES)
                },
                "goals_per_kick": counts["goal_scored"] / num_kicks if num_kicks else None,
            }

        if multi_term is not None:
            total_kicks, total_hits = int(n_kicks.sum()), int(n_hits.sum())
            result["kicks"] = {
                "kicks": total_kicks,
                "kicks_per_episode": total_kicks / num_envs,
                "episodes_with_a_kick": int((n_kicks > 0).sum()),
                "kicks_by_count": {str(k): int((n_kicks == k).sum()) for k in range(int(multi_term.cfg.max_kicks) + 1)},
                "kicks_that_hit": total_hits,
                "kick_success_rate": total_hits / total_kicks if total_kicks else None,
                "kicks_that_missed": int(n_misses.sum()),
                "goals_per_kick": counts["goal_scored"] / total_kicks if total_kicks else None,
                "kicked_metres_towards_goal_per_hit": float(progress.sum()) / total_hits if total_hits else None,
            }

        print("\n===== Go2 soccer evaluation =====")
        print(f"policy:   {args_cli.policy}")
        print(f"episodes: {num_envs} (seed {args_cli.seed})")
        for name in ordered:
            print(f"  {name:<12} {counts[name]:>6}  ({100.0 * counts[name] / num_envs:5.1f} %)")
        if unfinished:
            print(f"  unfinished   {unfinished:>6}")
        if result["mean_time_to_goal_s"] is not None:
            print(f"mean time to goal: {result['mean_time_to_goal_s']:.1f} s")
        print(f"GOAL RATE: {100.0 * result['goal_rate']:.1f} %")
        if "kick" in result:
            k = result["kick"]
            print(f"kicks: {k['episodes_with_kick']} episodes, {k['kicks_that_hit']} hit the ball (right front leg)")
            if k["kick_success_rate"] is not None:
                print(f"KICK SUCCESS: {100.0 * k['kick_success_rate']:.1f} % of kicks")
            if k["right_leg_first_touch_rate"] is not None:
                print(f"RIGHT-LEG ACCURACY: {100.0 * k['right_leg_first_touch_rate']:.1f} % of first touches")
            print(f"first touch by part: {k['first_touch_by_part']}")
        if "kicks" in result:
            k = result["kicks"]
            print(f"kicks: {k['kicks']} ({k['kicks_per_episode']:.2f} per episode), {k['kicks_that_hit']} hit the ball")
            if k["kick_success_rate"] is not None:
                print(f"KICK SUCCESS: {100.0 * k['kick_success_rate']:.1f} % of kicks; goals per kick {k['goals_per_kick']:.3f}")
                print(f"a kick that hit carried the ball {k['kicked_metres_towards_goal_per_hit']:.2f} m towards the goal on average")
            print(f"episodes by number of kicks: {k['kicks_by_count']}")
        if args_cli.output:
            os.makedirs(os.path.dirname(os.path.abspath(args_cli.output)), exist_ok=True)
            with open(args_cli.output, "w") as f:
                json.dump(result, f, indent=2)
            print(f"wrote {os.path.abspath(args_cli.output)}")


if __name__ == "__main__":
    main()
