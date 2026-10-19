#!/usr/bin/env python3
"""Cuts a Reference (CONTEXT.md) short: every per-frame track sliced to frames [0, --end].

The result is a Reference like any other (training/references/<name>.npz) with a sidecar that
keeps the source's (Object, Demonstration, extra bodies) and notes the source and the cut, and the
source's last index (phase_last_index_of_source): the environment then observes the Phase as
frame / that index, the source's mapping, unless --set phase_last_index says otherwise; and the
source's mean hand pose (default_hand_of_source), on which the hand actions are residuals, so a
policy trained on the source commands the same hand targets. Used
for the Step rewind (docs/adr/0004-step-rewind-reward-set-down.md): basin_cube_1_lift ends at
frame 2200, just after the basin's highest frame (2194), so it has no lowering or set-down of its own.

    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python training/scripts/truncate_reference.py \
        basin_cube_1 --end 2200 --name basin_cube_1_lift
"""
import argparse
import json

import numpy as np

from bimanual_training import REFERENCES_DIR


def truncate(data, end):
    """``{key: array}`` with every per-frame array (first axis the frame count) cut to frames
    [0, ``end``]; the others (``dt``) as they are."""
    frames = len(data["object_pose"])
    if not 0 < end < frames:
        raise SystemExit(f"--end {end}: the Reference has frames 0..{frames - 1}")
    out = {}
    for key in data.files:
        value = np.asarray(data[key])
        out[key] = value[:end + 1] if value.ndim > 0 and len(value) == frames else value
    return out, frames


def default_hand(path):
    """``[[20 floats] per Side]``: the mean hand joint pose over the frames of the Reference at ``path``
    (as the environment computes it, in float32)."""
    import torch

    from bimanual_training import limbs

    data = np.load(path)
    q = torch.as_tensor(np.stack([data[f"{side}_q"] for side in limbs.SIDES], axis=1), dtype=torch.float32)
    return q[:, :, limbs.NUM_ARM:].mean(dim=0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="name of a Reference in training/references")
    parser.add_argument("--end", type=int, required=True, help="the last frame kept (inclusive)")
    parser.add_argument("--name", required=True, help="name of the truncated Reference")
    args = parser.parse_args()

    source = REFERENCES_DIR / f"{args.source}.npz"
    out, frames = truncate(np.load(source), args.end)
    sidecar = source.with_suffix(".json")
    info = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    dt = float(out["dt"])
    info.update({
        "frames": args.end + 1,
        "duration_s": round(args.end * dt, 3),
        "truncated_from": {"reference": args.source, "frames": frames, "end_frame": args.end},
        # The environment observes the Phase as frame / this (motion_imitation_cfg.phase_last_index), so a
        # policy trained on the source sees the same Phase at each frame.
        "phase_last_index_of_source": int(info.get("phase_last_index_of_source", frames - 1)),
        # The hand actions are residuals on the Reference's mean hand pose (motion_imitation_env's
        # default_hand): the source's, per Side (limbs.SIDES order), so the same action commands the same
        # hand targets.
        "default_hand_of_source": info.get("default_hand_of_source", default_hand(source)),
    })
    path = REFERENCES_DIR / f"{args.name}.npz"
    np.savez_compressed(path, **out)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"{args.source}: {frames} frames -> {path} (frames 0..{args.end}, {args.end + 1} frames)")


if __name__ == "__main__":
    main()
