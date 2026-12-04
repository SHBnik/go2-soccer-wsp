# Go2 soccer

A Unitree Go2 pushes a ball into a goal on a small soccer field, in Isaac Lab 3.0.0.

| Task id | What it is | Section |
|---|---|---|
| `Go2-Soccer-Goal-v0` | the first game: one wide goal, ball in front of the robot | below, then [Baseline](#baseline) |
| `Go2-Soccer-Goal-v1` | a harder game: two narrow goals, own goals, cones, a shooting line (archived) | [v1](#v1-the-harder-game-archived) |
| `Go2-Kick-Walk-v0` | kicking experiment, stage 1: a walking policy that can also kick | [Kicking experiment](#kicking-experiment) |
| `Go2-Soccer-Kick-v0` | kicking experiment, stage 2: the v1 game played with one kick | [Kicking experiment](#kicking-experiment) |
| `Go2-Soccer-Kick-v1` | the second kick game: a field twice the size, goal nets, up to 3 kicks, dribbling allowed | [Second kick game](#second-kick-game-go2-soccer-kick-v1) |

Everything up to the Baseline section describes v0; the later sections say what changes.

The project is a testbed for weight-space programming: the small decision network on top is the
object of study. `experiments/quantization/` quantizes it to int8, and `experiments/ood/` tests it
out of distribution.

## Quick start

You need a Linux or Windows PC with an NVIDIA RTX GPU, and Isaac Lab 3.0.0 (with Isaac Sim 6.2)
installed by its own instructions: <https://isaac-sim.github.io/IsaacLab>. Then:

```powershell
git clone https://github.com/SHBnik/go2-soccer-wsp.git
cd <IsaacLab>
# install this package into Isaac Lab's Python environment (editable)
uv pip install --python <IsaacLab>\.venv\Scripts\python.exe -e <path to go2-soccer-wsp>
# measure the trained network of the newest game, the baseline to use (1,000 episodes, a few minutes)
isaaclab.bat -p <repo>\scripts\evaluate.py --task Go2-Soccer-Kick-v1 --policy <repo>\checkpoints\kick_game_v1_long\policy.pt
```

On Linux use `./isaaclab.sh` for `isaaclab.bat`, `.venv/bin/python` for the Python path, and `/`
in paths. More commands are under [Commands](#commands).

Control has two levels:

- **Legs (frozen).** Isaac Lab's stock Go2 flat-terrain walking policy. It runs at 50 Hz and turns
  a walking command (forward speed, sideways speed, turning rate) into joint targets. It is never
  trained in this project.
- **Decisions (trained).** A small network, 14 inputs -> 64 -> 64 -> 3 outputs with ReLU, 5,315
  weights. It runs at 10 Hz, sees the ball and the goal relative to the robot, and outputs the
  walking command. This is the network to quantize, to test out of distribution, or to edit.

## Layout

```
go2_soccer/              the shared environment (field, ball, goals, rules, rewards, task registration)
  field.py, field_v1.py    field dimensions (v0; v1's goals, cones, line and start areas)
  soccer_env_cfg.py        v0: scene, observations, actions, rewards, endings
  soccer_env_v1_cfg.py     v1: what changes from v0
  kick_walk_env_cfg.py     kicking experiment, stage 1 (the kicking walker's training task)
  soccer_kick_env_cfg.py   kicking experiment, stage 2 (the v1 game with one kick)
  field_kick_v1.py, soccer_kick_v1_env_cfg.py   the second kick game (geometry; scene and rules)
  soccer_env.py            environment classes (ball rolling resistance, walking-policy rate)
  mdp/                     observation, reward, ending, action and reset terms
    kick.py                  stage 1: the kick coach (schedule, ball placement) and ball-touch detection
    kick_action.py           stage 2: the walk-and-kick action, the kick gate, the kick rules
    multi_kick.py            the second kick game: several kicks, the kicked-ball rule, cones, stalling
  agents/                  PPO settings of every task
  assets/go2_walk_policy.pt       the frozen walking policy (v0, v1)
  assets/go2_kick_walk_policy.pt  the frozen kicking walker (stage 2)
scripts/
  evaluate.py              shared evaluation: goal rate over one episode per field (any game)
  evaluate_kick_walk.py    stage 1: kick success, right-leg accuracy, ball speed, walking error, falls
  export_mlp_policy.py     export a checkpoint to TorchScript without starting the simulator
  expand_walk_policy.py    widen the walking policy's first layer for the kick inputs (start of stage 1)
  record_clip.py           record a clip, optionally with a camera following the robot
checkpoints/baseline/    the trained v0 decision network
checkpoints/kick_walk/   the kicking walker (stage 1) and the evaluations it was chosen by
checkpoints/kick_game/   the stage-2 decision network
checkpoints/kick_game_v1/  the second kick game's decision network (63% goals)
checkpoints/kick_game_v1_long/  the same network trained longer (71% goals): the baseline to use
experiments/quantization/  int8 quantization of the decision network
experiments/ood/           out-of-distribution tests
media/                   clips, and the kicking experiment's architecture drawing
archive/v1_push_game/    the v1 game played by pushing: write-up, network and clip
```

`go2_soccer/` and `scripts/evaluate.py` are common to both experiments. Change them only by
agreement, and give the task a new version (`-v1`) when a change alters the game, so earlier results
stay comparable. Work that belongs to one experiment goes in that experiment's folder.

## Setup

1. Install Isaac Lab 3.0.0 (with Isaac Sim 6.2) and check that it runs.
2. Install this package into the same Python environment, from this folder:

   ```powershell
   uv pip install --python <IsaacLab>\.venv\Scripts\python.exe -e .
   ```

   Isaac Lab then finds the task by itself. If you later run `uv sync` in Isaac Lab, it removes
   this package again; repeat the command above.

Training logs go to `<IsaacLab>\logs\rsl_rl\<experiment name>\`, for example `go2_soccer` for v0.

## Commands

Run these from the Isaac Lab folder, with `<repo>` being this folder.

```powershell
# train the decision network (about 25 minutes on an RTX 4090)
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Goal-v0

# watch a checkpoint in a window
isaaclab.bat -p scripts\reinforcement_learning\play.py --task Go2-Soccer-Goal-v0 --num_envs 1 --visualizer kit --checkpoint <run>\model_999.pt

# record a 30 s clip, and export the network to <run>\exported\policy.pt and policy.onnx
isaaclab.bat -p scripts\reinforcement_learning\play.py --task Go2-Soccer-Goal-v0 --num_envs 1 --video --video_length 300 --checkpoint <run>\model_999.pt

# measure the goal rate (1,000 episodes)
isaaclab.bat -p <repo>\scripts\evaluate.py --policy <repo>\checkpoints\baseline\policy.pt

# the other games: the same, with their task id
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Goal-v1
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Kick-v0
isaaclab.bat -p <repo>\scripts\evaluate.py --task Go2-Soccer-Kick-v0 --policy <repo>\checkpoints\kick_game\policy.pt

# export any checkpoint to TorchScript without the simulator (plain Python with torch)
python <repo>\scripts\export_mlp_policy.py <run>\model_999.pt policy.pt --activation relu

# record a 30 s clip of a TorchScript policy on any task (--follow: camera follows the robot)
isaaclab.bat -p <repo>\scripts\record_clip.py --task Go2-Soccer-Kick-v0 --policy <repo>\checkpoints\kick_game\policy.pt --seconds 30
```

The decision networks use ReLU (`--activation relu`); the walking policy and the kicking walker use
ELU (`--activation elu`). `record_clip.py` writes to `logs\go2_soccer_clips\videos\<task>\`.

`evaluate.py` takes `zero`, `random`, or any TorchScript file that maps the task's observations to
its actions: `(N, 14)` to `(N, 3)` for v0, `(N, 29)` to `(N, 3)` for v1, `(N, 30)` to `(N, 4)` for
the kick game. Pick the game with `--task` (default v0). Anything after its options overrides the
task config, for example `env.ball_drag=0.2`.

## The game

Field frame: origin at the centre of the field, +x towards the goal, +y to the left, metres.

| | |
|---|---|
| Field | 6 m long, 4 m wide |
| Goal | at x = +3, 1.2 m wide, 0.5 m high; the posts are solid |
| Ball | radius 0.10 m, 0.3 kg, slows down as `v0 * exp(-0.8 t)` (`ball_drag = 0.8` per second) |
| Robot start | x in [-2.5, -0.8], y in [-1.5, 1.5], any heading |
| Ball start | x in [-0.2, 1.5], y in [-1.2, 1.2], at rest |
| Episode | at most 20 s (200 decisions) |

An episode ends when the ball crosses the goal line between the posts (`goal_scored`), when the
ball leaves the field anywhere else (`ball_out`), when the robot tips over more than 1 rad
(`robot_fell`), when the robot is more than 1 m outside the field (`robot_out`), or after 20 s
(`time_out`).

### Inputs of the decision network

All positions and velocities are in the robot's heading frame: x forward, y left, origin at the robot.

| Index | Meaning | Scale applied |
|---|---|---|
| 0, 1 | ball position (x, y) [m] | x 0.25 |
| 2, 3 | ball velocity (x, y) [m/s] | x 0.5 |
| 4, 5 | left goal post position (x, y) [m] | x 0.25 |
| 6, 7 | right goal post position (x, y) [m] | x 0.25 |
| 8, 9 | robot velocity (forward, sideways) [m/s] | none |
| 10 | robot turning rate [rad/s] | none |
| 11, 12, 13 | previous walking command (forward, sideways, turning) | none |

There is no input normalizer and no noise on these inputs.

### Outputs

| Index | Meaning | Limit |
|---|---|---|
| 0 | forward speed command [m/s] | clamped to [-1, 1] |
| 1 | sideways speed command [m/s] | clamped to [-1, 1] |
| 2 | turning rate command [rad/s] | clamped to [-1, 1] |

The clamp is in the environment, so no network can send the walking policy a command outside the
range it was trained on.

### Rewards

| Term | Weight | What it pays |
|---|---|---|
| `goal` | +50 | once, when the ball goes in |
| `ball_to_goal` | +4 per metre | distance the ball gets closer to the goal centre |
| `approach_ball` | +1 per metre | distance the robot closes on the ball |
| `ball_out` | -10 | once, when the ball leaves the field |
| `robot_fell` | -20 | once, when the robot tips over |
| `robot_out` | -10 | once, when the robot wanders off |
| `time` | -0.2 per second | every second without a result |
| `command_rate` | -0.02 | squared change of the command between decisions |

## The frozen walking policy

`go2_soccer/assets/go2_walk_policy.pt` is the stock task `Isaac-Velocity-Flat-UnitreeGo2` of
Isaac Lab 3.0.0, trained with its default settings on the Newton (MuJoCo-Warp) physics backend for
1,000 iterations with 4,096 robots, then exported to TorchScript by `play.py`. To rebuild it:

```powershell
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Isaac-Velocity-Flat-UnitreeGo2 --num_envs 4096 --max_iterations 1000
isaaclab.bat -p scripts\reinforcement_learning\play.py --task Isaac-Velocity-Flat-UnitreeGo2 --num_envs 16 --video --video_length 200
```

and copy `<run>\exported\policy.pt` over the asset. A different walking policy changes the game for
the decision network, so treat a rebuild like a task version change.

## Baseline

Trained on 2 December 2026 on one RTX 4090 with the defaults of this repo: 2,048 fields,
1,000 iterations, seed 42. Training took 24.5 minutes.

Result of `scripts/evaluate.py` over 1,000 episodes with seed 0. The network's mean output is used,
without the exploration noise of training.

| Policy | Goals | Ball out | Robot fell | Robot out | Time out | Mean time to goal |
|---|---|---|---|---|---|---|
| Baseline network | 998 (99.8%) | 0 | 1 | 0 | 1 | 4.2 s |
| Random commands (`--policy random`) | 1 (0.1%) | 5 | 115 | 184 | 695 | 19.8 s (the one goal) |
| Standing still (`--policy zero`) | 0 | 0 | 0 | 0 | 1,000 | none |

```powershell
isaaclab.bat -p <repo>\scripts\evaluate.py --policy <repo>\checkpoints\baseline\policy.pt --output <repo>\checkpoints\baseline\eval_1000_episodes_seed0.json
```

**The same command does not give the same count twice.** The seed fixes the 1,000 starting
situations (checked: identical between runs), but the physics on the GPU is not reproducible bit for
bit, so the episodes drift apart from the first step. Seven evaluations of the baseline gave 998,
993, 995, 996 and 996 goals with seed 0 (the 995 with the network on the CPU), 997 with seed 1 and
994 with seed 2: 99.3% to 99.8%, mean 99.6%. The table shows the first of them. A difference of a few
goals per 1,000 between two networks is inside this noise; to resolve a small effect, use more
episodes (`--num_envs 4000`) or several runs.

In training, the goal rate passed 98% around iteration 200 and stayed there. Training episodes
include exploration noise, which is why that number is lower than the evaluation.

Files in `checkpoints/baseline/`:

| File | What it is |
|---|---|
| `policy.pt` | the decision network as TorchScript: `(N, 14)` in, `(N, 3)` out |
| `policy.onnx`, `policy.onnx.data` | the same network as ONNX, fixed to one row per call: input `obs` `(1, 14)`, output `actions` `(1, 3)` |
| `model.pt` | the rsl_rl checkpoint of the last iteration (actor, critic, optimizer) |
| `train_agent.yaml`, `train_env.yaml` | the full settings the training run used |
| `eval_1000_episodes_seed0.json` | the baseline row of the table |
| `eval_1000_episodes_seed0_repeat.json`, `..._seed1.json`, `..._seed2.json` | three of the repeat runs (993, 997, 994 goals) |
| `reference_random_commands.json`, `reference_standing_still.json` | the other two rows |

The three network files compute the same function: `policy.pt` equals a forward pass through the
weights in `model.pt` exactly, and `policy.onnx` agrees with it to 2e-6.

`media/baseline_goals.mp4` shows 30 seconds of the baseline on one field. An episode restarts the
moment the ball crosses the goal line, so the clip shows several goals in a row and never shows the
ball resting in the goal.

## v1: the harder game (archived)

`Go2-Soccer-Goal-v1` made v0 harder: two goals 0.6 m wide (own goals possible), five cones at random
places on the robot's half, a red shooting line on the halfway line that the robot must stay behind,
starts anywhere on the robot's half, and a ball that rolls further (rolling resistance 0.2 per second
instead of 0.8). Its push network (29 -> 128 -> 128 -> 3) scored 34.1% of 4,000 episodes. The project
went on with the kicking version of this game, so the push version, its network and its clip are in
[`archive/v1_push_game/`](archive/v1_push_game/README.md). Its code stays in `go2_soccer/`
(`soccer_env_v1_cfg.py`, `field_v1.py`), because the kick game builds on its field.

## Kicking experiment

Can the robot shoot instead of push? The walking policy is taught to kick with its right front leg
(stage 1), then the decision network gets a fourth output that says when to kick (stage 2).

![Architecture](media/kick_architecture.svg)

| Level | Network | Rate | Trained in |
|---|---|---|---|
| Decisions | 30 inputs -> 128 -> 128 -> 4 outputs, ReLU (20,996 weights) | 10 Hz | stage 2 |
| Kick gate | no weights: starts the kick when "kick now" > 0, the ball is in front of the right front leg, and the kick is unused | 10 Hz | |
| Kicking walker | 52 inputs -> 128 -> 128 -> 128 -> 12 joint targets, ELU | 50 Hz | stage 1, frozen in stage 2 |
| Go2 joints | PD control of the 12 joints | 200 Hz | |

### Stage 1: the kicking walker (`Go2-Kick-Walk-v0`)

The stock walking task (`Isaac-Velocity-Flat-UnitreeGo2`) with a ball, and four inputs appended to
its 48: kick on (0/1), kick phase (0 to 1 over the kick), and the ball's position in the robot's
heading frame (x, y; zero while the kick is off). All walking inputs, outputs and rewards are kept,
so the robot still has to walk on command.

A schedule (`KickCommand` in `mdp/kick.py`) repeats, per robot:

1. **Walk** 1 to 3 s on the usual random walking commands. The ball waits 6 m away.
2. **Approach:** 1 s straight ahead at 0 to 0.4 m/s.
3. **Kick:** the ball is put at rest 0.36 to 0.50 m ahead of the base and 0 to 0.25 m to its right
   (the kick zone), the kick input is on for 0.6 s, and the walking command is zero.
4. **Follow:** 0.6 s standing while the ball rolls, then back to 1.

Touches are found from geometry (`BallTouchDetector`): each leg's upper and lower half and the trunk
are capsules, and a part touches the ball when its surface comes within 2 cm of the ball's (a sudden
change of the ball's velocity is put down to the nearest part within 8 cm). A **hit** is the right
front leg touching the ball first during the kick. A **foul** is any other part touching the ball, or
the right front leg touching it while the kick is off. A **whiff** is a kick that touches nothing.

| Added reward | Weight | What it pays |
|---|---|---|
| `kick_hit` | +10 | once, on a hit |
| `kick_ball_forward` | +4 | ball speed along the robot's heading after a clean hit |
| `kick_ball_sideways` | -2 | ball speed across it |
| `kick_foot_to_ball` | +2 | how fast the right front foot closes on the ball during the kick |
| `kick_foul` | -10 | once, on a foul |
| `kick_whiff` | -3 | once, on a whiff |
| `fell` | -10 | once, when the trunk touches the ground |

Training started from the walking policy itself: `scripts/expand_walk_policy.py` widens its first
layer by four zero columns, so at iteration 0 the network walks exactly as before and ignores the
kick. PPO with learning rate 3e-4 and entropy 0.003, 4,096 robots, started on 3 December 2026 at
00:49 on one RTX 4090, shared with the v1 training.

```powershell
python <repo>\scripts\expand_walk_policy.py <walking run>\model_999.pt kick_walk_start.pt
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Kick-Walk-v0 --checkpoint kick_walk_start.pt --no-resume_optimizer_state --max_iterations 1500
python <repo>\scripts\export_mlp_policy.py <run>\model_500.pt policy.pt --activation elu
isaaclab.bat -p <repo>\scripts\evaluate_kick_walk.py --policy policy.pt --num_envs 1000 --seconds 20
```

Training reward peaked around iteration 500 and the walking got worse after it, so the run was
stopped at iteration 1000 and five checkpoints were compared with `evaluate_kick_walk.py`: 1,000
robots for 20 s each (about 4,400 kicks), on the `Go2-Kick-Walk-Play-v0` variant (no pushes), the
network's mean output, no noise.

| Checkpoint | Kick success | Right-leg accuracy | Ball speed forward / sideways [m/s] | Walking error, speed / turning | Falls |
|---|---|---|---|---|---|
| 300 | 99.82% | 99.98% | 1.73 / 0.57 | 0.169 / 0.137 | 22 |
| **500 (chosen)** | **99.42%** | **99.93%** | **2.27 / 0.75** | **0.163 / 0.185** | **40** |
| 700 | 99.30% | | 2.43 / 0.77 | 0.180 / 0.207 | 104 |
| 900 | 99.66% | 100% | 2.50 / 0.85 | 0.189 / 0.227 | 95 |
| 1000 | 99.71% | 99.93% | 2.51 / 0.89 | 0.182 / 0.245 | 102 |
| walking policy (reference) | 0.3% | 15.5% | 0.55 | 0.091 / 0.124 | 182 |

- **Kick success** = kicks that hit / kicks. **Right-leg accuracy** = hits / (hits + fouls): of the
  kicks where the ball was touched, how often the right front leg touched it first and alone.
- **Walking error** = mean error of the robot's speed [m/s] and turning rate [rad/s] against the
  command, while walking (not around kicks).
- Iteration 500 kicks a third harder than 300 for almost the same walking error, and falls less than
  half as often as the later ones: 0.12 falls per robot-minute, against 0.55 for the walking policy
  (which does not see the ball). Its walking error is 1.5 to 1.8 times the walking policy's. Iteration
  500 was reached after 18 minutes of training.

`media/kick_walker_kicks.mp4`: 30 s of the chosen walker with a camera following it from its right
side. Files in `checkpoints/kick_walk/`: `policy.pt` (TorchScript, `(N, 52)` in, `(N, 12)` out,
equal to `go2_soccer/assets/go2_kick_walk_policy.pt`), `model.pt` (the rsl_rl checkpoint), the
training settings, and the evaluations above (`eval_checkpoint_*.json`, `eval_walker_reference.json`).

### Stage 2: the kick game (`Go2-Soccer-Kick-v0`)

The v1 game (field, cones, goals, shooting line, starts), with the kicking walker as the legs.
The decision network has v1's 29 inputs plus one, whether the kick has been used, and four outputs:
the walking command (3) and "kick now".

Rules:

- One kick per episode, from behind the shooting line (crossing it still ends the episode, -20).
- The kick starts when "kick now" > 0, the ball is in the kick zone of stage 1 (0.36 to 0.50 m
  ahead of the base, 0 to 0.25 m to its right), and the kick is unused. The robot then stands and
  the kicking walker gets its kick input for 0.6 s. A request with the ball elsewhere is ignored.
- After the kick the episode ends with the result: a goal (+50), an own goal (-50), the ball out
  (-10), or the ball sure to stop short of both goal lines (`kick_short`, -10). `kick_short` is
  decided 0.6 s after the kick starts, from the ball's speed along the field, as v1's `ball_short`:
  a ball kicked towards a side line counts as short rather than out.
- A kick that misses the ball (`kick_missed`), any touch of the ball by anything but the right front
  leg, or a touch by the right front leg outside the kick (`illegal_touch`), ends the episode (-10
  each). So the robot cannot push the ball any more: the only way to move it is the kick.

Shaping: `approach_spot` (+2 per metre) pays closing on the spot from which the kicking walker hits
the ball towards the goal (0.43 m behind the ball and 0.12 m to the left of the line from the goal
through it), until the kick. `kick_hit` (+5) pays a hit, and `kick_aim` (+3 times the cosine of the
angle between the robot's heading and the ball-to-goal line at the moment of the kick) pays aiming.

**Why a gate.** A first trial let the kick start whenever the output exceeded 1.0 with the ball
within 0.7 m. Most kicks then missed a ball the leg could not reach, each miss ended the episode with
-10, and the network learned never to kick (83% of episodes timed out). With the gate, a kick request
can only start a kick that the walker will land: a probe of the frozen walker with the ball anywhere
in the zone hit 98% of kicks, against 79% with the ball up to 3 cm outside it.

### Stage 2 result

Trained on 3 December 2026 on one RTX 4090, 2,048 fields, seed 42, the same way as v1: 500
iterations with the default entropy bonus (0.002, exploration noise down to 0.07 and the goal rate
stalling at 23 to 26% in training), then resumed from `model_500.pt` with 0.005 for 1,000 more.

```powershell
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Kick-v0 --max_iterations 500
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Kick-v0 --checkpoint <run>\model_500.pt --max_iterations 1000 agent.algorithm.entropy_coef=0.005
```

Training took 3 hours 7 minutes (1 hour 18 minutes to iteration 500, then 1 hour 50 minutes), on a
GPU shared with the v1 training until its last 35 minutes.

| Iteration | Goals, 1,000 episodes, seed 0 | Goals, 4,000 episodes, seed 1 |
|---|---|---|
| 400 | 22.2% | |
| 1,000 | 29.2% | |
| 1,100 | 31.2% | 29.0% |
| 1,200 | 32.1% | 30.6% |
| 1,300 | 32.1% | 30.5% |
| 1,400 | 30.1% | 30.8% |
| **1,499 (last)** | **31.5%** | **30.9%** |

From 1,200 on the checkpoints are equal within the noise. The last one has the best goal rate over
both seeds together (31.0% of 5,000 episodes) and is the one kept. Its result, from a third seed
(4,000 episodes, seed 2), next to v1's on the same game without the kick:

| Network | Goals | Own goal | Line crossed | Ball out | Short | Foul | Kick missed | Robot fell | Robot out | Time out | Mean time to goal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 (pushes the ball) | 34.1% | 0.2% | 1.8% | 25.7% | 14.1% | | | 5.4% | 0.15% | 18.6% | 11.4 s |
| **Kick game** | **30.6%** | **0%** | **0.1%** | **26.9%** | **20.4%** | **1.4%** | **0.5%** | **4.2%** | **0.5%** | **15.3%** | **7.1 s** |

| Kick measure | Result |
|---|---|
| Episodes with a kick | 3,165 of 4,000 (79%) |
| **Kick success** (kicks that hit the ball) | **99.3%** (3,142 of 3,165) |
| **Right-leg accuracy** (first touches by the right front leg) | **98.8%** (3,160 of 3,197) |
| Other first touches | left front leg 13, hind legs 18, trunk 6 |
| Goals per kick | 38.7% |

- The kick works as stage 1 promised: the gate only lets kicks start that the walker lands, and they
  hit the ball 99% of the time with the right leg.
- The kick game scores 3.5 points less than v1 (about 3 standard errors at 4,000 episodes each), but
  its goals come 4.3 s sooner, and it almost never crosses the line or scores an own goal. Its misses
  are aim (ball out, 27%) and kicks counted as short (20%, which includes kicks towards a side line;
  see Rules). One shot per episode leaves no second chance, where v1 can keep pushing.
- In 835 episodes (21%) there was no kick at all, mostly time-outs: the robot did not get the ball in
  front of its right front leg, or chose not to kick, within 20 s.

`media/kick_game.mp4` is 150 s on one field, uncut, with the same seed as `archive/v1_push_game/v1_game.mp4`: 18
episodes, 7 goals (at about 15, 23, 44, 60, 73, 89 and 136 s; the first is a shot of about 5.5 m from
beside its own goal), 6 balls out, 4 short, 1 time-out. This stretch is a little better than average
(7 of 18 against 30.6%).

Files in `checkpoints/kick_game/`, as in `checkpoints/baseline/`:

| File | What it is |
|---|---|
| `policy.pt` | the decision network as TorchScript: `(N, 30)` in, `(N, 4)` out |
| `policy.onnx`, `policy.onnx.data` | the same network as ONNX: input `obs` `(1, 30)`, output `actions` `(1, 4)`; agrees with `policy.pt` to 3e-6 |
| `model.pt` | the rsl_rl checkpoint of iteration 1,499 |
| `train_agent.yaml`, `train_env.yaml`, `train_agent_iterations_0-500.yaml` | the training settings |
| `eval_1000_episodes_seed0.json`, `eval_4000_episodes_seed1.json` | the selection runs of the kept network |
| `eval_4000_episodes_seed2.json` | the kick game row and kick numbers above |
| `selection/` | the selection runs of the other checkpoints |

The network needs the frozen kicking walker (`go2_soccer/assets/go2_kick_walk_policy.pt`) under it;
`evaluate.py --task Go2-Soccer-Kick-v0` loads both.

## Second kick game (`Go2-Soccer-Kick-v1`)

Agreed on 3 December 2026 after watching the first kick game, where the robot got stuck on cones and
inside its own goal. Geometry in `field_kick_v1.py`, scene and rules in `soccer_kick_v1_env_cfg.py`,
the kick logic in `mdp/multi_kick.py`. The legs are the same frozen kicking walker (stage 1).

| | First kick game (`-Kick-v0`) | Second kick game (`-Kick-v1`) |
|---|---|---|
| Field | 6 m x 4 m | 12 m x 8 m |
| Goals | 0.6 m wide, posts only | 1.2 m wide, with a net (back and sides, 0.5 m deep) |
| Shooting line | halfway line (x = 0) | start of the third nearest the goal (x = +2), red |
| Kicks | one; the episode ends after it | up to 3; the robot walks on after each |
| Moving the ball with the body | a foul, ends the episode | allowed (dribbling); only a kicked ball scores |
| Robot, ball and cone starts | the robot's half | the first two thirds (x from -5.2 to +1.6) |
| Episode | 20 s | 30 s |
| Decision network | 30 -> 128 -> 128 -> 4 | 31 -> 128 -> 128 -> 4, ReLU (21,124 weights) |

**Kicks.** A kick starts when "kick now" > 0, the ball is in the kick zone in front of the right front
leg (as before), the ball is behind the shooting line, no kick is under way and kicks are left. The
robot stands for the 0.6 s of the kick, then walks on command again. A kick that does not touch the
ball is used up (-3).

**The kicked-ball rule.** The ball counts as kicked from the moment a kick hits it until anything else
of the robot touches it. Only a kicked ball scores (`goal_scored`, +50). A ball pushed or dribbled into
the goal ends the episode without a goal (`goal_pushed`, -10).

**Inputs (31).** As in the first kick game, for this field (both goals' posts, the five cones nearest
first, the distance behind the shooting line, all relative to the robot, positions x 0.25), with
"kick used" replaced by two: the kicks left as a fraction of 3, and whether a kick is under way.

**Rewards.**

| Term | Weight | What it pays |
|---|---|---|
| `goal` | +50 | a kicked ball into the goal |
| `ball_to_goal` | +4 per metre | the ball getting closer to the goal centre, however it moves |
| `kick_distance` | +6 per metre | the same, once more, while the ball is kicked: the further a kick carries the ball towards the goal, the more it pays |
| `approach_spot` | +2 per metre | closing on the spot the kicking walker kicks from (paid as the change of distance, so it sums to zero over any round trip) |
| `kick_hit` | +3 | per kick that hits the ball |
| `kick_aim` | +2 x cosine | per kick, how well the robot faced the goal from the ball when it started |
| `kick_clear_shot` | +2 | per kick started with no cone near the straight line from the ball to the goal |
| `kick_missed` | -3 | per kick that touched nothing |
| `cone_touch` | -2 per second | while any part of the robot touches a cone |
| `goal_pushed`, `ball_out`, `ball_short`, `robot_in_goal`, `stalled`, `robot_out` | -10 each | once, at that ending |
| `line_crossed`, `robot_fell` | -20 each | once, at that ending |
| `own_goal` | -50 | once |
| `time` | -0.2 per second | every second without a result |
| `command_rate` | -0.02 | squared change of the action between decisions |

**Endings.** `goal_scored`, `goal_pushed`, `own_goal`, `ball_out`; `ball_short` when nothing more can
score (the ball is past the line out of reach and will stop before the goal line, or no kick is left
and it will stop before the goal line; as before, only the travel along x is predicted);
`line_crossed` (the robot's base past x = +2); `robot_in_goal` (its base inside either goal);
`stalled` (the robot has moved less than 0.15 m and turned less than 0.5 rad for 2 s while the ball is
still and no kick is on); `robot_fell`; `robot_out`; `time_out` (30 s).

```powershell
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Kick-v1
isaaclab.bat -p <repo>\scripts\evaluate.py --task Go2-Soccer-Kick-v1 --policy <repo>\checkpoints\kick_game_v1_long\policy.pt
```

(`kick_game_v1_long` is the network to use; see
[trained longer](#second-kick-game-trained-longer-the-baseline-to-use).)

`evaluate.py` reports for this game the kicks per episode, the kick success, goals per kick, and how
far a kick that hit carried the ball towards the goal on average.

A hand-written policy that walks to the ball and asks for a kick all the time (no aiming) hit the
ball with all of its 148 kicks in 256 episodes, which checks the kick gate and the touch detection on
the new field; it scored once.

### Second kick game: result

Trained on 3 December 2026 on one RTX 4090, 2,048 fields, seed 42, 2,000 iterations in one run with
the entropy bonus at 0.005 from the start (no stall this time: the exploration noise went from 0.5
down to 0.25 by iteration 300, then rose again to about 0.68). The whole run took 2 hours 35 minutes; the
kept iteration was reached after 2 hours 28 minutes. A few short evaluations shared the GPU during it.

```powershell
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Kick-v1
```

The training goal rate (with exploration noise) was about 30% at iteration 600, about 40% from
iteration 800 to 1,400, and between 41% and 55% over the last 500 iterations; it understates the
network, which kept improving. Checkpoints compared with `evaluate.py`,
without exploration noise:

| Iteration | Goals, 1,000 episodes, seed 0 | Goals, 4,000 episodes, seed 1 |
|---|---|---|
| 600 | 39.8% | |
| 1,000 | 45.9% | |
| 1,200 | 51.0% | |
| 1,400 | 54.9% | |
| 1,600 | 56.8% | |
| 1,800 | 60.6% | 60.9% |
| **1,900** | **60.9%** | **63.3%** |
| 1,999 (last) | 58.8% | 57.9% |

Iteration 1,900 has the best goal rate over both seeds together (62.8% of 5,000 episodes, against
60.8% for 1,800 and 58.0% for 1,999) and is the one kept. Its result on a third seed (4,000 episodes,
seed 2, `eval_4000_episodes_seed2.json`):

| Ending | Episodes | Share |
|---|---|---|
| **Goal (kicked)** | **2,519** | **63.0%** |
| Goal pushed in (no goal) | 0 | 0% |
| Own goal | 2 | 0.05% |
| Ball out | 735 | 18.4% |
| Ball short | 256 | 6.4% |
| Stalled | 230 | 5.8% |
| Robot fell | 192 | 4.8% |
| Line crossed | 64 | 1.6% |
| Robot in a goal | 1 | 0.03% |
| Robot out | 1 | 0.03% |
| Time out | 0 | 0% |

| Kick measure | Result |
|---|---|
| Kicks | 3,883 in 4,000 episodes (0.97 per episode) |
| Episodes by number of kicks | none 408, one 3,324, two 245, three 23 |
| **Kick success** (kicks that hit the ball) | **98.7%** (3,833; 47 touched nothing, 3 were still under way when the episode ended) |
| Goals per kick | 64.9% |
| How far a kick that hit carried the ball towards the goal | 6.8 m on average |
| Mean time to a goal | 9.6 s |

- The robot dribbles the ball up and takes one long, aimed shot: 83% of episodes have exactly one kick,
  and a kick carries the ball 6.8 m towards the goal on average. A second or third kick is rare (7%).
- The failures are mostly shots that miss (ball out, 18%) or stop short (6%). Pushing the ball in never
  happens, and the robot no longer ends up in a goal (1 episode in 4,000). Stalling, mostly next to the
  ball or a cone, ends 6% of episodes.
- This game is not directly comparable with the first kick game (30.6%): the field, the goals and the
  shooting line all changed, and the robot now has three kicks and may dribble.

`media/kick_game_v1.mp4` is 150 s on one field, uncut, seed 4: 15 episodes, 8 goals (at about 11, 40,
51, 64, 75, 82, 94 and 105 s; the first is a long shot taken from before the halfway line), 3 balls
short, 1 ball out, 1 fall, and 2 stalls (at 19 s the robot is pinned against a cone next to its own
goal, with the ball beside the cone). This stretch is a little worse than average (8 of 15 against 63%).

Files in `checkpoints/kick_game_v1/`, as in `checkpoints/kick_game/`:

| File | What it is |
|---|---|
| `policy.pt` | the decision network as TorchScript: `(N, 31)` in, `(N, 4)` out |
| `policy.onnx`, `policy.onnx.data` | the same network as ONNX: input `obs` `(1, 31)`, output `actions` `(1, 4)`; agrees with `policy.pt` to 2e-6 |
| `model.pt` | the rsl_rl checkpoint of iteration 1,900 (actor, critic, optimizer) |
| `train_agent.yaml`, `train_env.yaml` | the training settings |
| `eval_1000_episodes_seed0.json`, `eval_4000_episodes_seed1.json` | the selection runs of the kept network |
| `eval_4000_episodes_seed2.json` | the result above |
| `selection/` | the selection runs of the other checkpoints |

The `policy` field of the evaluation files names the file that was evaluated on the training PC;
`kick_v1_iter1900.pt` there is `policy.pt` here.

### Second kick game: trained longer (the baseline to use)

**Use `checkpoints/kick_game_v1_long/` as the baseline** (for the out-of-distribution tests too): the
same game, the same task id and the same network shape (31 -> 128 -> 128 -> 4, ReLU), trained 1,200
iterations longer. `checkpoints/kick_game_v1/` stays as it was, for comparison.

Trained on 3 December 2026, resumed from iteration 1,900 (`checkpoints/kick_game_v1/model.pt`) for
1,400 more iterations, with the entropy bonus lowered from 0.005 to 0.001. Over the last 300 iterations
of the first run the training goal rate had levelled off at 47 to 48% while the exploration noise
stayed at 0.66 to 0.68. With 0.001 the noise fell to 0.33 and the training goal rate rose to about 65%.
The run took 1 hour 57 minutes on the same GPU, shared with evaluations.

```powershell
isaaclab.bat -p scripts\reinforcement_learning\train.py --task Go2-Soccer-Kick-v1 --checkpoint <first run>\model_1900.pt --max_iterations 1400 agent.algorithm.entropy_coef=0.001
```

Chosen as before, without exploration noise:

| Iteration | Goals, 1,000 episodes, seed 0 | Goals, 4,000 episodes, seed 1 | Both seeds, 5,000 episodes |
|---|---|---|---|
| 1,900 (the 63% network) | 60.9% | 63.3% | 62.8% |
| 2,400 | 69.4% | | |
| 2,600 | 70.3% | | |
| 2,800 | 66.6% | | |
| 2,900 | 67.1% | | |
| 3,000 | 73.0% | 71.5% | 71.8% |
| **3,100** | **74.3%** | **72.3%** | **72.7%** |
| 3,200 | 71.4% | 71.1% | 71.1% |
| 3,299 (last) | 72.3% | 71.0% | 71.2% |

Iteration 3,100 on the third seed (4,000 episodes, seed 2, `eval_4000_episodes_seed2.json`), next to
the 63% network on the same seed:

| Ending | Trained longer (3,100) | First network (1,900) |
|---|---|---|
| **Goal (kicked)** | **2,855 (71.4%)** | 2,519 (63.0%) |
| Ball out | 545 (13.6%) | 735 (18.4%) |
| Ball short | 213 (5.3%) | 256 (6.4%) |
| Robot fell | 179 (4.5%) | 192 (4.8%) |
| Stalled | 165 (4.1%) | 230 (5.8%) |
| Line crossed | 33 (0.8%) | 64 (1.6%) |
| Own goal | 5 (0.1%) | 2 (0.05%) |
| Robot in a goal | 4 (0.1%) | 1 (0.03%) |
| Robot out | 1 | 1 |
| Goal pushed in, time out | 0 | 0 |

| Kick measure | Trained longer (3,100) | First network (1,900) |
|---|---|---|
| Kicks per episode | 0.96 (none 339, one 3,482, two 159, three 20) | 0.97 |
| Kicks that hit the ball | 99.7% | 98.7% |
| Goals per kick | 74.0% | 64.9% |
| How far a kick that hit carried the ball towards the goal | 7.0 m | 6.8 m |
| Mean time to a goal | 9.0 s | 9.6 s |

The gain is mostly aim: fewer balls out (18% -> 14%) and fewer stalls. The robot still dribbles up and
takes one long shot. 70 to 80% was the hope; more of the same training looks unlikely to add much,
since the rate over seeds 0 and 1 stays between 71 and 73% from iteration 3,000 to the end.

Files in `checkpoints/kick_game_v1_long/`, as in `checkpoints/kick_game_v1/`; `model.pt` is
iteration 3,100 of the resumed run, and `kick_v1_iter3100.pt` in the evaluation files is `policy.pt`.
The ONNX file agrees with `policy.pt` to 1e-6.

## Things to know

- The task is built and tested on the Newton physics backend only, the default of Isaac Lab 3 for
  the Go2, and the walking policy was trained on it. `presets=physx` did not start on the training PC
  (Isaac Lab could not load its `OvPhysxManager`); `presets=isaacsim_physx` has not been tried.
- On Newton, Isaac Lab normally runs all physics steps of one decision in a single call. This task
  switches that off (see `soccer_env.py`), because the walking policy has to act between those
  steps. It costs some speed: about 44,000 decisions per second with 2,048 fields.
- Record clips with `--num_envs 1`. The camera looks at the centre of the grid of fields, which is
  the single field when there is only one.
- The checkpoint `model_*.pt` is an rsl_rl file. The decision network's weights are in
  `actor_state_dict` under `mlp.0`, `mlp.2` and `mlp.4` (weight and bias each).
  `distribution.std_param` there is the exploration noise of training (the standard deviation itself,
  not its log); it is not part of the deployed network.
- Isaac Lab 3 stores quaternions as (x, y, z, w), not (w, x, y, z) as Isaac Lab 2 did. Use the helpers
  in `isaaclab.utils.math` (`quat_apply`, `yaw_quat`) rather than writing the formulas out.
- To resume a training run, pass `--checkpoint <run>\model_N.pt --max_iterations M` to `train.py`. It
  restores the networks, the optimizer and the iteration count, and runs M more iterations. Hydra
  overrides go after the options, for example `agent.algorithm.entropy_coef=0.005`.
- Watch `Mean action std` in the training log. With the entropy bonus at 0.002, the exploration
  noise of v1 and of the kick game fell to about 0.05 to 0.07 within 500 iterations and learning
  stalled; resuming with 0.005 restarted it. Judge a run by evaluating checkpoints with
  `evaluate.py`, not by the training goal rate, which includes the noise: in v1 it stayed at 25 to
  30% while the network itself went from 19% to 34%.
- Isaac Lab 3's scripts have no `--headless` option; they run without a window unless given
  `--visualizer kit`.
- A camera following a robot: `sim.set_camera_view` does not move the camera that records clips.
  `record_clip.py --follow` sets a `KitVisualizerCfg` that tracks the robot (`origin_type="asset"`)
  and turns its offsets with the robot's heading every step.
- Once, two trainings running together on the GPU, one crashed with `CUDA error: an illegal memory
  access was encountered` (v1, iteration 530, seconds after the other run was stopped). The error is
  reported where the GPU noticed it, not where it happened. Restarting from the last checkpoint went
  through.

## Credits

Built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause) and
[rsl_rl](https://github.com/leggedrobotics/rsl_rl). `go2_soccer/mdp/actions.py` adapts Isaac Lab's
`PreTrainedPolicyAction`. The Go2 robot model comes from Isaac Lab's assets at run time and is not
part of this repository. The walking policies in `go2_soccer/assets/` were trained for this project
(see "The frozen walking policy" and "Kicking experiment").
