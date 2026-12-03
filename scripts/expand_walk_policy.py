"""Make the starting checkpoint of the kicking walker from the walking policy's rsl_rl checkpoint.

The kicking walker has 4 more inputs than the walking policy (kick on, kick phase, ball x, ball y),
appended after the walking policy's 48. This script widens the first layer of the actor and of the
critic by zero columns for them, so the widened network computes exactly what the walking policy
computed until training changes it. The iteration count is set to 0.

Usage (plain Python with torch, no simulator needed):

    python scripts/expand_walk_policy.py <walking model_999.pt> <out.pt> [--extra 4]

Then train with ``--checkpoint <out.pt> --no-resume_optimizer_state``.
"""

import argparse

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", help="rsl_rl checkpoint of the walking policy (model_*.pt)")
    parser.add_argument("dst", help="where to write the widened checkpoint")
    parser.add_argument("--extra", type=int, default=4, help="number of inputs to add")
    args = parser.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    out = {"iter": 0, "infos": None}
    for key in ("actor_state_dict", "critic_state_dict"):
        state = dict(ckpt[key])
        weight = state["mlp.0.weight"]
        state["mlp.0.weight"] = torch.cat([weight, torch.zeros(weight.shape[0], args.extra)], dim=1)
        out[key] = state
        print(f"{key}: mlp.0.weight {tuple(weight.shape)} -> {tuple(state['mlp.0.weight'].shape)}")
    torch.save(out, args.dst)
    print(f"wrote {args.dst}")


if __name__ == "__main__":
    main()
