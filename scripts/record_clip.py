"""Record a clip of a TorchScript policy on any task of this project, optionally with a camera following the robot.

``play.py`` records from a fixed camera, which suits the soccer field. The kicking walker of stage 1
walks around a large open floor, so for it the camera follows the robot of environment 0, from its
right side, turning with it (smoothed), close enough to see which leg kicks.

Run it with Isaac Lab's Python, for example::

    isaaclab.bat -p scripts/record_clip.py --task Go2-Kick-Walk-Play-v0 --num_envs 1 --policy <kick walker .pt> --follow --seconds 30
    isaaclab.bat -p scripts/record_clip.py --task Go2-Soccer-Kick-v0 --num_envs 1 --policy <decision .pt> --seconds 30

Clips go to ``--video_dir`` (default ``logs/go2_soccer_clips``). Anything after the options overrides the task config.
It prints how each episode of environment 0 ended and when, so goals are easy to find in the clip.
"""

import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import contextlib  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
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

import go2_soccer  # noqa: F401, E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record a clip of a policy.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--policy", required=True, help="TorchScript file (observations -> actions).")
    parser.add_argument("--inputs", type=int, default=None, help="Feed only the first N observations (default: all).")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--follow", action="store_true", help="Camera follows the robot of environment 0.")
    parser.add_argument("--follow_eye", type=float, nargs=3, default=(0.4, -2.1, 0.5),
                        help="Camera position relative to the robot's base: x forward, y left (turning with "
                             "the robot), z up [m].")
    parser.add_argument("--follow_target", type=float, nargs=3, default=(0.7, 0.0, -0.2),
                        help="Point looked at, relative to the robot's base, same frame [m].")
    parser.add_argument("--video_dir", default=None)
    add_video_args(parser, action="the clip")
    add_launcher_args(parser)
    args_cli, hydra_args = setup_preset_cli(parser)
    args_cli.video = True
    enable_cameras_for_video(args_cli)
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    env_cfg, _ = resolve_task_config(args.task, "")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    steps = int(round(args.seconds / (env_cfg.sim.dt * env_cfg.decimation)))
    args.video_length = steps
    if args.follow:
        # Kit's own tracking camera: eye and look-at are offsets from the robot's base, re-applied every
        # frame (headless too); the loop below turns the offsets with the robot's heading
        from isaaclab_visualizers.kit import KitVisualizerCfg

        env_cfg.sim.visualizer_cfgs = [
            KitVisualizerCfg(
                headless=True,
                origin_type="asset",
                origin_track_path="robot",
                origin_env_index=0,
                eye=tuple(args.follow_eye),
                lookat=tuple(args.follow_target),
            )
        ]
    pre_launch_video_config(env_cfg, args)

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        apply_env_overrides(args, env_cfg)
        video_dir = os.path.abspath(args.video_dir or os.path.join("logs", "go2_soccer_clips"))
        apply_video_recording(env_cfg, video_dir, args, subdir=args.task)
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        base = env.unwrapped
        policy = torch.jit.load(args.policy, map_location=base.device).eval()
        robot = base.scene["robot"]
        cam_yaw = None

        def place_camera() -> None:
            nonlocal cam_yaw
            forward = math_utils.quat_apply(
                robot.data.root_quat_w.torch[:1], torch.tensor([[1.0, 0.0, 0.0]], device=base.device)
            )[0]
            yaw = math.atan2(float(forward[1]), float(forward[0]))
            if cam_yaw is None:
                cam_yaw = yaw
            # turn the camera with the robot, slowly, so the picture does not shake
            cam_yaw += 0.08 * math.atan2(math.sin(yaw - cam_yaw), math.cos(yaw - cam_yaw))
            c, s = math.cos(cam_yaw), math.sin(cam_yaw)

            def turned(p):
                return (c * p[0] - s * p[1], s * p[0] + c * p[1], p[2])

            for viz in base.sim.visualizers:
                if getattr(viz.cfg, "origin_type", None) == "asset":
                    viz.cfg.eye = turned(args.follow_eye)
                    viz.cfg.lookat = turned(args.follow_target)

        manager = getattr(base, "termination_manager", None)
        obs, _ = env.reset()
        for step in range(steps):
            if args.follow:
                place_camera()
            policy_obs = obs["policy"] if args.inputs is None else obs["policy"][:, : args.inputs]
            with torch.inference_mode():
                obs, _, terminated, truncated, _ = env.step(policy(policy_obs))
            # say how each episode of environment 0 ended, with the time in the clip
            if manager is not None and bool(terminated[0] | truncated[0]):
                ended = [n for n in manager.active_terms if bool(manager.get_term(n)[0])]
                print(f"episode end at {(step + 1) * base.step_dt:6.1f} s: {', '.join(ended)}")
        print(f"recorded {steps} steps ({args.seconds} s) to {video_dir}")


if __name__ == "__main__":
    main()
