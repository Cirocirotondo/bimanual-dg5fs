"""Runs a Training stage 2 basin environment with grasp recovery for tests/test_student_env.py, in its
own process (one simulation per process), and writes what it saw to an .npz.

    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python tests/student_probe.py rollout out.npz [--set KEY=VALUE ...]
    ... tests/student_probe.py task out.npz

rollout: 4 envs from frame 650 of basin_3, the Reference's feed-forward actions plus a fixed
perturbation, 40 steps; every observation group, rewards and dones per step.
task: the same with a large perturbation and task_episode_steps=30 (Task evaluation's episode): dones per step.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from bimanual_training.launch import make_env, parse_settings  # noqa: E402

STEPS = 40


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("rollout", "task"))
    parser.add_argument("output")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    env_args = argparse.Namespace(num_envs=4, device="cuda:0", reference="basin_3", stage=2, viz=None)
    overrides = {"object": "basin", "palm_keypoint_threshold_m": 0.2, "seed": 0, "rsi_start_index": 650,
                 "recovery_enabled": True}
    if args.mode == "task":
        overrides["task_episode_steps"] = 30
    overrides.update(parse_settings(args.set))
    env, stack = make_env(env_args, **overrides)
    import numpy as np
    import torch

    try:
        record = {key: [] for key in ("policy", "student", "privileged", "reward", "terminated", "truncated",
                                      "reference_index")}
        observations, _ = env.reset()
        groups = sorted(observations)

        def keep(observations):
            for group in ("policy", "student", "privileged"):
                if group in observations:
                    record[group].append(observations[group].cpu().numpy())

        keep(observations)
        scale = 3.0 if args.mode == "task" else 0.3
        with torch.no_grad():
            for step in range(STEPS):
                actions = env.reference_actions()
                pattern = torch.sin(torch.arange(actions.shape[1], device=env.device, dtype=torch.float32) + step)
                observations, reward, terminated, truncated, _ = env.step(actions + scale * pattern)
                keep(observations)
                record["reward"].append(reward.cpu().numpy())
                record["terminated"].append(terminated.cpu().numpy())
                record["truncated"].append(truncated.cpu().numpy())
                record["reference_index"].append(env.reference_index.cpu().numpy())
        out = {key: np.stack(values) for key, values in record.items() if values}
        out["groups"] = np.array(groups)
        spaces = env.single_observation_space
        out["spaces"] = np.array([spaces[g].shape[0] for g in groups])
        np.savez(args.output, **out)
    finally:
        env.close()
        stack.close()


if __name__ == "__main__":
    main()
