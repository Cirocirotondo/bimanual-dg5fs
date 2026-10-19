"""Runs a Training stage 2 basin environment for tests/test_recovery_env.py, in its own process
(one simulation per process), and writes what it saw to an .npz.

    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python tests/recovery_probe.py rollout out.npz [--set KEY=VALUE ...]
    ... tests/recovery_probe.py forced_release out.npz

rollout: 4 envs from frame 650 of basin_3, the Reference's feed-forward actions plus a fixed
perturbation, 40 steps; observations, rewards and dones per step.
forced_release: 4 envs from frame 700 with a Forced release of the left Hand at frame 710; the
hand targets, the open pose, loss_allowed and the lost bits per step.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from bimanual_training.launch import make_env, parse_settings  # noqa: E402

STEPS = 40


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("rollout", "forced_release"))
    parser.add_argument("output")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    env_args = argparse.Namespace(num_envs=4, device="cuda:0", reference="basin_3", stage=2, viz=None)
    overrides = {"object": "basin", "palm_keypoint_threshold_m": 0.2, "seed": 0}
    if args.mode == "rollout":
        overrides["rsi_start_index"] = 650
    else:
        overrides.update(rsi_start_index=700, recovery_enabled=True, recovery_forced_release_frame=710,
                         recovery_forced_release_hand="left")
    overrides.update(parse_settings(args.set))
    env, stack = make_env(env_args, **overrides)
    import numpy as np
    import torch

    try:
        record = {key: [] for key in ("obs", "reward", "terminated", "truncated", "hand_targets", "loss_allowed",
                                      "lost", "reference_index")}
        observations, _ = env.reset()
        record["obs"].append(observations["policy"].cpu().numpy())
        with torch.no_grad():
            for step in range(STEPS):
                actions = env.reference_actions()
                pattern = torch.sin(torch.arange(actions.shape[1], device=env.device, dtype=torch.float32) + step)
                actions = actions + 0.3 * pattern
                observations, reward, terminated, truncated, _ = env.step(actions)
                record["obs"].append(observations["policy"].cpu().numpy())
                record["reward"].append(reward.cpu().numpy())
                record["terminated"].append(terminated.cpu().numpy())
                record["truncated"].append(truncated.cpu().numpy())
                record["reference_index"].append(env.reference_index.cpu().numpy())
                if args.mode == "forced_release":
                    record["hand_targets"].append(env.position_targets[..., 6:].cpu().numpy())
                    record["loss_allowed"].append(env.recovery.loss_allowed().cpu().numpy())
                    record["lost"].append(env.recovery.lost.cpu().numpy())
        out = {key: np.stack(values) for key, values in record.items() if values}
        if args.mode == "forced_release":
            out["open_hand"] = env.recovery.open_hand.cpu().numpy()
        np.savez(args.output, **out)
    finally:
        env.close()
        stack.close()


if __name__ == "__main__":
    main()
