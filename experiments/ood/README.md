# Experiment: out-of-distribution tests

Question: where does the baseline decision network stop working when the game differs from what
it was trained on, and can those cases be detected?

Everything specific to this experiment lives in this folder. The environment in `go2_soccer/` and
the evaluation script in `scripts/evaluate.py` are shared and stay unchanged.

## How to shift the game without touching the shared code

`scripts/evaluate.py` passes anything after its own options to the task config as an override, so
a shifted condition is one command. Examples, run from the Isaac Lab folder with `<repo>` being the
top folder of this project:

```powershell
# ball rolls much further (less rolling resistance)
isaaclab.bat -p <repo>\scripts\evaluate.py --policy <repo>\checkpoints\baseline\policy.pt env.ball_drag=0.2

# heavier ball
isaaclab.bat -p <repo>\scripts\evaluate.py --policy <repo>\checkpoints\baseline\policy.pt env.scene.ball.spawn.mass_props.mass=1.0

# ball starts in a part of the field it never started in during training
isaaclab.bat -p <repo>\scripts\evaluate.py --policy <repo>\checkpoints\baseline\policy.pt "env.events.reset_ball.params.pose_range.x=[-2.5,-1.5]"
```

The number to compare against is the baseline without any shift: 993 to 998 goals per 1,000
episodes over seven runs (see "Baseline" in the top README; the same command does not give the same
count twice). Add `--output <file>.json` to keep a result.

Training ranges, for reference (field frame, metres): robot starts at x in [-2.5, -0.8],
y in [-1.5, 1.5], any heading; ball starts at x in [-0.2, 1.5], y in [-1.2, 1.2], at rest;
ball mass 0.3 kg, ball drag 0.8 /s.

Shifts that need new code (a different field size, a moving goal, an opponent) should be added as a
new task id in this folder that builds on `go2_soccer.soccer_env_cfg.Go2SoccerEnvCfg`, not by
editing the shared task.

## The newer games (added 3 December 2026)

v1 (`Go2-Soccer-Goal-v1`) and the kick game (`Go2-Soccer-Kick-v0`) can be shifted the same way, with
`--task` and their networks in `archive/v1_push_game/checkpoints/` and `checkpoints/kick_game/`. Their
training ranges are in `go2_soccer/field_v1.py`; v1's ball drag is 0.2 /s, so `env.ball_drag=0.8`
there is a shift towards v0. Cones are a natural shift for them: other positions, sizes or numbers
(the network sees exactly five, nearest first).

## Related idea

Follow-up idea: once a case is known to be out of distribution, extend the network by
weight-space programming so that this case is handled. See `experiments/quantization/README.md`.

## The second kick game (added 3 December 2026)

`Go2-Soccer-Kick-v1` is the game the project continues with. **Baseline network:
`checkpoints/kick_game_v1_long/`** (31 inputs, 71.4% goals on its own training distribution, 4,000
held-out episodes; added 4 December 2026). The earlier `checkpoints/kick_game_v1/` (63.0%) is the same
network trained for less time. Its training ranges are in
`go2_soccer/field_kick_v1.py`: robot, ball and five cones anywhere on the first two thirds of a
12 m x 8 m field, ball drag 0.2 /s. Natural shifts: the ball or the robot starting in the last third,
more or bigger cones, a heavier or bouncier ball, a different ball drag, a wider or narrower goal.

```powershell
isaaclab.bat -p <repo>\scripts\evaluate.py --task Go2-Soccer-Kick-v1 --policy <repo>\checkpoints\kick_game_v1_long\policy.pt env.ball_drag=0.4
```
