#!/usr/bin/env python3
"""Expands a checkpoint to a longer observation layout: Training stage 1 to stage 2's, or a
stage-2 checkpoint to grasp recovery's (--recovery) or the Step rewind's (--rewind).

Stage 2 appends the Object's observations after stage 1's, and grasp recovery its own after
those, so the policy and the critic keep every weight and get zero weights for the new
inputs: at the first iteration they act exactly as the shorter policy, and learn to use the
new inputs from there. The observation normalizers treat the new inputs as already
normalised (mean 0, std 1) until the running statistics catch up.

The result has no optimizer state (Adam starts afresh; train.py --resume then
loads it without one) and iteration 0, so the stage-2 run counts from 0.

    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python training/scripts/expand_checkpoint.py \
        <stage-1 model_N.pt> <out>/model_0.pt [--object book | --observations 223]
    # a basin policy to grasp recovery's 233 observations (train with --set recovery_enabled=true)
    ... expand_checkpoint.py <stage-2 basin model_N.pt> <out>/model_0.pt --object basin --recovery
    # a basin_cube policy to the Step rewind's 242 observations (train with --set rewind_enabled=true)
    ... expand_checkpoint.py <stage-2 basin_cube model_N.pt> <out>/model_0.pt --object basin_cube --rewind
    # ... to rewind_mode "reverse"'s 243 (train with --set rewind_enabled=true --set rewind_mode=reverse)
    ... expand_checkpoint.py <stage-2 basin_cube model_N.pt> <out>/model_0.pt --object basin_cube --rewind reverse

The size is stage 2's with the given Object: 223 for the cube and the basin, 231
for the book (its hinge and cover lip are appended after the rigid Objects' layout),
255 for bag, bag_sealed and bag_original (10 joints and both short ends), 241 for basin_cube.
--recovery adds grasp recovery's 10 (per Limb its Grip point in its Hand-base frame, its
lost bit and its own Phase; motion_imitation_cfg.RECOVERY_OBSERVATIONS_PER_LIMB), last:
233 for the basin, the only Object it supports. --rewind adds the Step rewind's Set-down bit (1;
motion_imitation_cfg.REWIND_OBSERVATIONS), last: 242 for basin_cube, the only Object it supports;
--rewind reverse its two bits (reversing, returning; docs/adr/0006): 243.
"""
import argparse
from pathlib import Path

import torch


def expand(state, new_dim):
    old_dim = state["mlp.0.weight"].shape[1]
    extra = new_dim - old_dim
    if extra < 0:
        raise SystemExit(f"cannot shrink {old_dim} observations to {new_dim}")
    weight = state["mlp.0.weight"]
    state["mlp.0.weight"] = torch.cat((weight, weight.new_zeros(weight.shape[0], extra)), dim=1)
    for key, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
        if key in state:
            value = state[key]
            state[key] = torch.cat((value, value.new_full((*value.shape[:-1], extra), fill)), dim=-1)
    return old_dim


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--observations", type=int, default=None, help="stage 2's size (default: its config)")
    parser.add_argument("--object", default="cube", help="stage 2's Object, which sets the size (default cube)")
    parser.add_argument("--recovery", action="store_true",
                        help="with grasp recovery's observations (recovery_enabled; the basin only)")
    parser.add_argument("--rewind", nargs="?", const="setdown", default=None, choices=("setdown", "reverse"),
                        metavar="MODE",
                        help="with the Step rewind's bits (rewind_enabled; basin_cube only): the Set-down bit "
                             "(MODE setdown, the default) or the reversing and returning bits (MODE reverse)")
    args = parser.parse_args()

    if args.observations is None:
        from bimanual_training.motion_imitation_cfg import object_observation_space

        args.observations = object_observation_space(args.object, args.recovery, args.rewind is not None,
                                                     args.rewind or "setdown")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    old = expand(checkpoint["actor_state_dict"], args.observations)
    expand(checkpoint["critic_state_dict"], args.observations)
    checkpoint["optimizer_state_dict"] = None
    checkpoint["iter"] = 0
    checkpoint["infos"] = {"expanded_from": str(args.checkpoint), "observations": [old, args.observations]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(f"{args.checkpoint} ({old} observations) -> {args.output} ({args.observations})")


if __name__ == "__main__":
    main()
