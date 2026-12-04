"""One WSP "try": play N games of the second kick game with a network and record what the agent may look at.

Same game and the same counting as ``scripts/evaluate.py`` (one episode per environment, endings in the
same priority order), plus, for every game: the start layout, where the robot and the ball were last
seen, the kicks, and the reward collected; and for the first few games a trace of the network's inputs
and outputs over time.

Run with Isaac Lab's Python::

    isaaclab.bat -p wsp/harness/sim_try.py --policy <policy.pt> --num_envs 200 --seed 0 --output try.json --headless
"""

import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_rl.entrypoints.common import close_env  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import go2_soccer  # noqa: E402
from go2_soccer.soccer_env_v1_cfg import CONE_NAMES  # noqa: E402

OUTCOME_PRIORITY = [
    "goal_scored", "own_goal", "goal_pushed", "ball_out", "ball_short", "kick_short", "illegal_touch",
    "kick_missed", "line_crossed", "robot_in_goal", "stalled", "robot_fell", "robot_out", "time_out",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One WSP try.")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--task", default=go2_soccer.TASK_ID_KICK_V1)
    parser.add_argument("--num_envs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace_games", type=int, default=8, help="Record inputs/outputs of the first N games.")
    parser.add_argument("--trace_every", type=int, default=5, help="Every Nth decision (0.1 s each).")
    parser.add_argument("--output", required=True)
    add_launcher_args(parser)
    args_cli, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


def _r(x, nd=3):
    return [round(float(v), nd) for v in x]


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    t0 = time.time()
    env_cfg, _ = resolve_task_config(args.task, "")
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        base = env.unwrapped
        n, device = base.num_envs, base.device
        policy = torch.jit.load(args.policy, map_location=device).eval()
        robot, ball = base.scene["robot"], base.scene["ball"]
        origins = base.scene.env_origins[:, :2]

        term_names = list(base.termination_manager.active_terms)
        ordered = [t for t in OUTCOME_PRIORITY if t in term_names] + [t for t in term_names if t not in OUTCOME_PRIORITY]
        multi = next(base.action_manager.get_term(t) for t in base.action_manager.active_terms
                     if hasattr(base.action_manager.get_term(t), "ended_kicks"))

        def heading() -> torch.Tensor:
            fwd = math_utils.quat_apply(robot.data.root_quat_w.torch, torch.tensor([[1.0, 0.0, 0.0]], device=device).expand(n, 3))
            return torch.atan2(fwd[:, 1], fwd[:, 0])

        def positions():
            return (robot.data.root_pos_w.torch[:, :2] - origins, heading(), ball.data.root_pos_w.torch[:, :2] - origins)

        outcome = torch.full((n,), -1, dtype=torch.long, device=device)
        length = torch.zeros(n, dtype=torch.long, device=device)
        ret = torch.zeros(n, device=device)
        kicks = torch.zeros(n, dtype=torch.long, device=device)
        hits = torch.zeros(n, dtype=torch.long, device=device)
        misses = torch.zeros(n, dtype=torch.long, device=device)
        progress = torch.zeros(n, device=device)

        obs, _ = env.reset()
        r_pos, r_yaw, b_pos = positions()
        cones = torch.stack([base.scene[c].data.root_pos_w.torch[:, :2] - origins for c in CONE_NAMES], dim=1)
        start = {"robot": r_pos.clone(), "yaw": r_yaw.clone(), "ball": b_pos.clone(), "cones": cones.clone()}
        last_robot, last_ball = r_pos.clone(), b_pos.clone()
        k = min(args.trace_games, n)
        traces = [[] for _ in range(k)]

        for step in range(int(base.max_episode_length) + 1):
            x = obs["policy"]
            with torch.inference_mode():
                act = policy(x)
            if step % args.trace_every == 0:
                for g in range(k):
                    if outcome[g] < 0:
                        traces[g].append({"t": round(step * float(base.step_dt), 2), "inputs": _r(x[g]), "outputs": _r(act[g])})
            r_pos, _, b_pos = positions()
            live = outcome < 0
            last_robot[live], last_ball[live] = r_pos[live], b_pos[live]
            with torch.inference_mode():
                obs, rew, terminated, truncated, _ = env.step(act)
            ret[live] += rew[live]
            ended = (terminated | truncated) & live
            if ended.any():
                length[ended] = step + 1
                for index, name in enumerate(ordered):
                    fired = base.termination_manager.get_term(name) & ended & (outcome < 0)
                    outcome[fired] = index
                kicks[ended] = multi.ended_kicks[ended]
                hits[ended] = multi.ended_hits[ended]
                misses[ended] = multi.ended_misses[ended]
                progress[ended] = multi.ended_kick_progress[ended]
            if bool((outcome >= 0).all()):
                break

        dt = float(base.step_dt)
        counts = {name: int((outcome == i).sum()) for i, name in enumerate(ordered)}
        goals = outcome == ordered.index("goal_scored")
        total_kicks, total_hits = int(kicks.sum()), int(hits.sum())
        games = []
        for g in range(n):
            games.append({
                "game": g,
                "ending": ordered[int(outcome[g])] if outcome[g] >= 0 else "unfinished",
                "time_s": round(float(length[g]) * dt, 1),
                "return": round(float(ret[g]), 2),
                "kicks": int(kicks[g]), "kicks_hit": int(hits[g]), "kicks_missed": int(misses[g]),
                "kick_metres_to_goal": round(float(progress[g]), 2),
                "start_robot_xy": _r(start["robot"][g], 2), "start_robot_heading_deg": round(math.degrees(float(start["yaw"][g])), 0),
                "start_ball_xy": _r(start["ball"][g], 2),
                "start_cones_xy": [_r(c, 2) for c in start["cones"][g]],
                "last_robot_xy": _r(last_robot[g], 2), "last_ball_xy": _r(last_ball[g], 2),
            })
        result = {
            "task": args.task, "seed": args.seed, "games": n,
            "goal_rate": counts["goal_scored"] / n,
            "endings": counts,
            "mean_time_to_goal_s": round(float(length[goals].float().mean()) * dt, 2) if bool(goals.any()) else None,
            "mean_return": round(float(ret.mean()), 2),
            "kicks": {
                "kicks": total_kicks, "kicks_per_game": round(total_kicks / n, 3),
                "kick_hit_rate": round(total_hits / total_kicks, 4) if total_kicks else None,
                "goals_per_kick": round(counts["goal_scored"] / total_kicks, 4) if total_kicks else None,
                "metres_towards_goal_per_hit": round(float(progress.sum()) / total_hits, 3) if total_hits else None,
            },
            "per_game": games,
            "traces": [{"game": g, "steps": traces[g]} for g in range(k)],
            "sim_seconds": round(time.time() - t0, 1),
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result, f)
        print(f"WSP TRY: goal rate {100 * result['goal_rate']:.1f}% of {n} (seed {args.seed}); wrote {args.output}")


if __name__ == "__main__":
    main()
