# Experiment: int8 quantization of the decision network

Question: how much of the baseline's goal rate survives when the decision network
(14 -> 64 -> 64 -> 3, ReLU) is quantized to int8?

Everything specific to this experiment lives in this folder. The environment in `go2_soccer/` and
the evaluation script in `scripts/evaluate.py` are shared and stay unchanged.

## Starting point

- Float baseline: `checkpoints/baseline/policy.pt` (TorchScript) and `policy.onnx`.
- Raw weights, if you want to quantize by hand: `checkpoints/baseline/model.pt` is the rsl_rl
  checkpoint (a `torch.load`-able dict; the actor weights are under `actor_state_dict`).
- The walking policy under it (`go2_soccer/assets/go2_walk_policy.pt`) stays in float. Only the
  decision network is the subject here.

## Measuring a quantized network

Save the quantized network as TorchScript with the same interface as the baseline (a `(N, 14)`
float tensor in, a `(N, 3)` float tensor out) and run the shared evaluation from the Isaac Lab
folder, with `<repo>` being the top folder of this project:

```powershell
isaaclab.bat -p <repo>\scripts\evaluate.py --policy <repo>\experiments\quantization\policy_int8.pt --policy_device cpu --output <repo>\experiments\quantization\results\int8.json
```

`--policy_device cpu` matters because PyTorch's int8 kernels run on the CPU only. The float
baseline, run the same way on the CPU, scored 995 goals in 1,000 episodes.

Two limits of the measurement, both described under "Baseline" in the top README:

- The same command does not give the same count twice. The float baseline gave 993 to 998 goals
  per 1,000 episodes over seven runs, so a loss of a few goals per 1,000 is inside the noise. Use
  more episodes (`--num_envs 4000`) or several runs.
- The float baseline is close to the ceiling, so a small loss from quantization may not show in the
  goal rate at all. The time to goal (4.2 s for the baseline) and a harder version of the game are
  two ways to get a more sensitive measure.

## Two more networks to quantize (added 3 December 2026)

- **v1** (`archive/v1_push_game/checkpoints/`, 29 -> 128 -> 128 -> 3, ReLU): the harder game, now
  archived. Its float goal rate is far from the ceiling (see `archive/v1_push_game/README.md`), so a loss from quantization shows in it
  directly. Evaluate with `--task Go2-Soccer-Goal-v1`.
- **Kick game** (`checkpoints/kick_game/`, 30 -> 128 -> 128 -> 4, ReLU): the fourth output, "kick
  now", only matters through its sign, which may make it robust to quantization, or very sensitive
  near zero. Evaluate with `--task Go2-Soccer-Kick-v0`; the script also reports kick success.

The frozen low-level networks (the walking policy and the kicking walker) stay in float here too.

## Idea to follow up (noted 2 December 2026)

If a situation turns out to be out of distribution for the network, use weight-space programming to
extend the network so that this specific situation is handled, instead of retraining. This connects
this experiment to the out-of-distribution one in `experiments/ood/`.

## The second kick game (added 3 December 2026)

`checkpoints/kick_game_v1/` (31 -> 128 -> 128 -> 4, ReLU, 63% goals in float) is the network of the
game the project continues with. Evaluate a quantized version with `--task Go2-Soccer-Kick-v1`; the
script also reports kicks per episode, kick success and goals per kick.
