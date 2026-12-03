"""Export the actor of an rsl_rl checkpoint to TorchScript, without starting the simulator.

For plain MLP actors without an input normalizer (all the networks of this project): the checkpoint's
``actor_state_dict`` holds ``mlp.<i>.weight`` / ``mlp.<i>.bias`` for the linear layers, with the
activation between them. The exported module maps observations ``(N, inputs)`` to the mean action
``(N, outputs)``, as ``play.py``'s ``exported/policy.pt`` does.

Usage (Isaac Lab's Python; no simulator needed):

    isaaclab.bat -p scripts/export_mlp_policy.py <model_*.pt> <out.pt> --activation elu
    isaaclab.bat -p scripts/export_mlp_policy.py <model_*.pt> <out.pt> --activation relu --check <policy.pt>

``--check`` compares the export with another TorchScript policy on random inputs.
"""

import argparse

import torch
from torch import nn

ACTIVATIONS = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}


def build_actor(state: dict, activation: str) -> nn.Sequential:
    indices = sorted({int(name.split(".")[1]) for name in state if name.startswith("mlp.") and name.endswith(".weight")})
    layers: list[nn.Module] = []
    for position, index in enumerate(indices):
        weight, bias = state[f"mlp.{index}.weight"], state[f"mlp.{index}.bias"]
        linear = nn.Linear(weight.shape[1], weight.shape[0])
        linear.weight.data.copy_(weight)
        linear.bias.data.copy_(bias)
        layers.append(linear)
        if position < len(indices) - 1:
            layers.append(ACTIVATIONS[activation]())
    return nn.Sequential(*layers).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", help="rsl_rl checkpoint (model_*.pt)")
    parser.add_argument("output", help="where to write the TorchScript policy")
    parser.add_argument("--activation", choices=sorted(ACTIVATIONS), required=True)
    parser.add_argument("--check", default=None, help="TorchScript policy to compare with")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["actor_state_dict"]
    if any("normalizer" in name for name in state):
        raise SystemExit("this actor has an input normalizer; export it with play.py instead")
    actor = build_actor(state, args.activation)
    scripted = torch.jit.script(actor)
    scripted.save(args.output)
    inputs = actor[0].in_features
    print(f"iteration {ckpt.get('iter')}: {inputs} -> {actor[-1].out_features}; wrote {args.output}")

    if args.check:
        other = torch.jit.load(args.check, map_location="cpu").eval()
        obs = torch.randn(4096, inputs)
        with torch.no_grad():
            diff = (scripted(obs) - other(obs)).abs().max().item()
        print(f"largest difference from {args.check}: {diff:.3g}")


if __name__ == "__main__":
    main()
