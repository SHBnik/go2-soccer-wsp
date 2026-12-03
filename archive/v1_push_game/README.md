# Archived: v1, the push game (`Go2-Soccer-Goal-v1`)

The project went on with the kicking game; this folder keeps the push version of the harder game,
its trained network and its clip. The code stays in `go2_soccer/` (`soccer_env_v1_cfg.py`,
`field_v1.py`), because the kick game (`Go2-Soccer-Kick-v0`) builds on v1's field, and the task is
still registered, so the network here can still be evaluated:

```powershell
isaaclab.bat -p <repo>\scripts\evaluate.py --task Go2-Soccer-Goal-v1 --policy <repo>\archive\v1_push_game\checkpoints\policy.pt
```

## The game

`Go2-Soccer-Goal-v1` changes v0 (see the top README) as agreed on 3 December 2026. The field size,
the ball, the frozen walking policy, the 10 Hz decisions and the output (a walking command) are v0's.

| | v0 | v1 |
|---|---|---|
| Goals | one, at x = +3, 1.2 m wide | one at each end, 0.6 m wide; the one at x = -3 is the robot's own |
| Own goal | none | ball into the own goal: -50, the episode ends |
| Cones | none | 5 solid cones, 0.32 m high, at random places on the robot's half every episode |
| Shooting line | none | the halfway line (x = 0), painted red; the robot's base crossing it: -20, the episode ends |
| Robot start | x in [-2.5, -0.8], y in [-1.5, 1.5] | x in [-2.6, -0.4], y in [-1.6, 1.6]; any heading in both |
| Ball start | x in [-0.2, 1.5], y in [-1.2, 1.2] | x in [-2.7, -0.3], y in [-1.7, 1.7] |
| Ball rolling resistance | 0.8 per second | 0.2 per second |
| Decision network | 14 -> 64 -> 64 -> 3, ReLU (5,315 weights) | 29 -> 128 -> 128 -> 3, ReLU (20,739 weights) |

Nothing starts touching anything else: the robot starts at least 0.8 m from the ball and 0.7 m from
any cone, the ball at least 0.4 m from any cone, and the cones at least 0.6 m apart. The cones stand
in x [-2.6, -0.4], y [-1.7, 1.7]. The ball is yellow so it cannot be mistaken for a cone.

**Why the ball rolls further.** The robot pushes the ball at 1.0 to 1.4 m/s at most. With v0's
rolling resistance such a ball stops after about 1.5 m, so it could never reach a goal 3 m beyond the
shooting line. At 0.2 per second it rolls 5 to 7 m.

**Inputs (29).** v0's ball, ball velocity, goal posts, robot velocity, turning rate and previous
command, plus the own goal's two posts (4), the five cones nearest first (10), and how far the
robot's base is behind the shooting line (1). Positions are in the robot's heading frame and scaled
by 0.25, as in v0. The order is in `ObservationsV1Cfg`.

**Endings.** v0's (`goal_scored`, `ball_out`, `robot_fell`, `robot_out`, `time_out`), plus
`own_goal`, `line_crossed`, and `ball_short`: the ball is more than 0.6 m past the line (out of the
robot's reach) and will stop before the goal line, so nothing more can happen. `ball_short` predicts
only how far the ball travels along the field, so a ball rolling towards a side line is counted as
short as soon as it is out of reach, before it can leave the field as `ball_out`. Both cost the same
and neither is a goal, so the goal rate is not affected, only the split between the two. (The
prediction could cut a goal short only if a cone or post later turned the ball towards the goal;
friction only slows the ball more than the prediction assumes.)

**Rewards.** v0's, plus `own_goal` -50, `line_crossed` -20 and `ball_short` -10. v0's
`approach_ball` (closing on the ball) is replaced by `approach_spot` (+2 per metre): closing on a
spot 0.45 m behind the ball on the line from the goal through the ball, because in v1 the ball is
no longer always between the robot and the goal.

## Result

Trained on 3 December 2026 on one RTX 4090, 2,048 fields, seed 42, in two parts:

1. Iterations 0 to 500 with this repo's v1 settings (entropy bonus 0.002). The exploration noise of
   the network's outputs collapsed to a standard deviation of 0.05, and the goal rate in training
   stalled at about 24%.
2. Iterations 500 to 3,000, resumed from `model_500.pt` with the entropy bonus raised to 0.005. The
   noise came back to 0.07 to 0.12 and the goal rate rose again, then levelled off from about
   iteration 1,500.

```powershell
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Goal-v1 --max_iterations 500
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Goal-v1 --checkpoint <run>\model_500.pt --max_iterations 2500 agent.algorithm.entropy_coef=0.005
```

A single run with entropy 0.005 from the start has not been tried. The GPU was shared with the
kicking experiment's training the whole time, so the times below are longer than on a free GPU (v0's
1,000 iterations took 24.5 minutes alone; v1 ran at 4.5 s per iteration shared).

Checkpoints were compared with `evaluate.py`, without exploration noise:

| Iteration | Goals, 1,000 episodes, seed 0 | Goals, 4,000 episodes, seed 1 |
|---|---|---|
| 500 | 19.1% | |
| 900 | 28.2% | |
| 1,500 | 34.2% | 33.1% |
| **2,000** | **36.1%** | **33.3%** |
| 2,500 | 32.5% | 34.1% |
| 2,999 (last) | 33.5% | 32.6% |

From 1,500 on, the checkpoints are equal within the noise of the measurement (about ±0.75 points at
4,000 episodes). Iteration 2,000 has the best goal rate over both seeds together (33.9% of 5,000
episodes) and is the one kept. It was reached after 2 hours 11 minutes of training (29 minutes to
iteration 500, then 1 hour 42 minutes). Because both seeds were used to choose it, its result below
comes from a third seed:

| Network | Game | Goals | Own goal | Line crossed | Ball out | Ball short | Robot fell | Robot out | Time out | Mean time to goal |
|---|---|---|---|---|---|---|---|---|---|---|
| v0 baseline | v0 | 99.8% | | | 0% | | 0.1% | 0% | 0.1% | 4.2 s |
| **v1, iteration 2,000** | **v1** | **34.1%** | **0.2%** | **1.8%** | **25.7%** | **14.1%** | **5.4%** | **0.15%** | **18.6%** | **11.4 s** |

The v1 row is 4,000 episodes with seed 2 (`checkpoints/eval_4000_episodes_seed2.json`); the v0 row
is the top README's Baseline section. For reference, on v1 random commands (`--policy random`, 1,000
episodes) score no goal and 7 own goals, cross the line in 22% of episodes and fall in 12%; standing
still (`--policy zero`) times out every episode. Most failures are shots that miss the narrow goal
(ball out) or roll out of the robot's reach and stop short. The training goal rate, measured with
exploration noise, stayed at 25 to 30% throughout and understates the network.

`v1_game.mp4` is 150 s on one field, uncut: 13 episodes, 6 goals (at about 27, 45, 56, 68, 103 and
123 s), two balls short, one ball out, one line crossing (39 s: the robot follows its shot over the
line), one fall (73 s: with the ball against its front legs at the line, the robot rears up while
backing away) and two time-outs. This stretch is a little better than average (6 of 13 against 34%).

Files in `checkpoints/`:

| File | What it is |
|---|---|
| `policy.pt` | the decision network as TorchScript: `(N, 29)` in, `(N, 3)` out |
| `policy.onnx`, `policy.onnx.data` | the same network as ONNX: input `obs` `(1, 29)`, output `actions` `(1, 3)`; agrees with `policy.pt` to 2e-6 |
| `model.pt` | the rsl_rl checkpoint of iteration 2,000 (actor, critic, optimizer) |
| `train_agent.yaml`, `train_env.yaml` | the settings of iterations 500 to 2,000 |
| `train_agent_iterations_0-500.yaml` | the settings of iterations 0 to 500 (they differ only in the entropy bonus, the run length and the resume settings) |
| `eval_1000_episodes_seed0.json`, `eval_4000_episodes_seed1.json` | the selection runs of the kept network |
| `eval_4000_episodes_seed2.json` | the v1 row of the table above |
| `selection/` | the selection runs of the other checkpoints |
| `reference_random_commands.json`, `reference_standing_still.json` | random commands and standing still on v1 |

The `policy` field of the evaluation files names the file that was evaluated, on the training PC;
`v1_iter2000.pt` there is `checkpoints/policy.pt` here.
