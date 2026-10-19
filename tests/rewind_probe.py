"""Runs a Training stage 2 basin_cube environment for tests/test_rewind_env.py, in its own process
(one simulation per process), and writes what it saw to an .npz.

    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python tests/rewind_probe.py rollout out.npz [--set KEY=VALUE ...]
    ... tests/rewind_probe.py failure_start out.npz

rollout: 4 envs from frame 1950 of basin_cube_1 (the basin just lifted, the cube in it), the
Reference's feed-forward actions plus a fixed perturbation, 40 steps; observations, rewards, dones
and Phases per step.
failure_start: 4 envs of basin_cube_1_lift in training mode with every reset a Failure-state
initialization (rewind_failure_start_probability 1): the cube's pose, the Phase, the set-down bit
and the rewind state per step.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from bimanual_training.launch import make_env, parse_settings  # noqa: E402

STEPS = 40


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("rollout", "failure_start"))
    parser.add_argument("output")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    reference = "basin_cube_1" if args.mode == "rollout" else "basin_cube_1_lift"
    env_args = argparse.Namespace(num_envs=4, device="cuda:0", reference=reference, stage=2, viz=None)
    overrides = {"object": "basin_cube", "palm_keypoint_threshold_m": 0.2, "cube_position_threshold_m": 0.25,
                 "seed": 0}
    if args.mode == "rollout":
        overrides["rsi_start_index"] = 1950
    else:
        overrides.update(rewind_enabled=True, rewind_failure_start_probability=1.0, rewind_removal_probability=0.0)
    overrides.update(parse_settings(args.set))
    env, stack = make_env(env_args, **overrides)
    import numpy as np
    import torch

    try:
        record = {key: [] for key in ("obs", "reward", "terminated", "truncated", "reference_index", "cube_pose",
                                      "setdown", "allowed", "rewound")}
        observations, _ = env.reset()
        record["obs"].append(observations["policy"].cpu().numpy())
        if args.mode == "failure_start":
            record["start_cube_pose"] = [torch.cat(env.cube_pose(), dim=-1).cpu().numpy()]
            record["start_index"] = [env.reference_index.cpu().numpy()]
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
                record["cube_pose"].append(torch.cat(env.cube_pose(), dim=-1).cpu().numpy())
                rewind = getattr(env, "rewind", None)
                if rewind is not None:
                    record["setdown"].append(rewind.setdown.cpu().numpy())
                    record["allowed"].append(rewind.allowed.cpu().numpy())
                    record["rewound"].append(rewind.rewound.cpu().numpy())
        out = {key: np.stack(values) for key, values in record.items() if len(values)}
        np.savez(args.output, **out)
    finally:
        env.close()
        stack.close()


if __name__ == "__main__":
    main()
