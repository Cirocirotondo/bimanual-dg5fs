"""Runs a Training stage 2 basin_cube environment for tests/test_rewind_env.py, in its own process
(one simulation per process), and writes what it saw to an .npz.

    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python tests/rewind_probe.py rollout out.npz [--set KEY=VALUE ...]
    ... tests/rewind_probe.py failure_start out.npz
    ... tests/rewind_probe.py restart_start out.npz --set rewind_mode=reverse

rollout: 4 envs from frame 1950 of basin_cube_1 (the basin just lifted, the cube in it), the
Reference's feed-forward actions plus a fixed perturbation, 40 steps; observations, rewards, dones
and Phases per step.
failure_start: 4 envs of basin_cube_1_lift in training mode with every reset a Failure-state
initialization (rewind_failure_start_probability 1): the cube's pose, the Phase, the set-down bit
and the rewind state per step (with --set rewind_mode=reverse: the reversing and returning bits too).
restart_start: as failure_start with every reset a Restart initialization (rsi_start_probability 1,
rewind_restart_start_fraction 1, rewind_removal_probability 1, no Failure-state initialization), and at the
reset the cube as simulated, the Restart's cube and the re-anchored Reference's first frame.
home_exit (16 envs): from frame 1400 of basin_cube_1_lift in rewind_mode "reverse", the cube removed at 1405
(before the Reversal's stop frame: a Return home at once once it rests), the Reference's feed-forward actions
(which aim at the first frame in the Return home), 150 steps; per step the Return home's state, the palm speed
and errors, the exit state, and the palm keypoints as simulated.
restart_noise (16 envs): every reset a Restart initialization (as restart_start, rewind_mode "reverse"), --resets
resets (env.reset()); per reset the joints and velocities as simulated, the drive targets, the observation,
the joint limits, the start state recorded and the palm keypoints as simulated; then 20 feed-forward steps.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from bimanual_training.launch import make_env, parse_settings  # noqa: E402

STEPS = 40


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("rollout", "failure_start", "restart_start", "home_exit", "restart_noise"))
    parser.add_argument("output")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--resets", type=int, default=1)
    args = parser.parse_args()
    reference = "basin_cube_1" if args.mode == "rollout" else "basin_cube_1_lift"
    num_envs = 16 if args.mode in ("home_exit", "restart_noise") else 4
    env_args = argparse.Namespace(num_envs=num_envs, device="cuda:0", reference=reference, stage=2, viz=None)
    overrides = {"object": "basin_cube", "palm_keypoint_threshold_m": 0.2, "cube_position_threshold_m": 0.25,
                 "seed": 0}
    if args.mode == "rollout":
        overrides["rsi_start_index"] = 1950
    elif args.mode in ("restart_start", "restart_noise"):
        overrides.update(rewind_enabled=True, rewind_failure_start_probability=0.0, rewind_removal_probability=1.0,
                         rsi_start_probability=1.0, rewind_restart_start_fraction=1.0)
        if args.mode == "restart_noise":
            overrides["rewind_mode"] = "reverse"
    elif args.mode == "home_exit":
        overrides.update(rewind_enabled=True, rewind_mode="reverse", rsi_start_index=1400, rewind_removal_frame=1405)
    else:
        overrides.update(rewind_enabled=True, rewind_failure_start_probability=1.0, rewind_removal_probability=0.0)
    overrides.update(parse_settings(args.set))
    env, stack = make_env(env_args, **overrides)
    import numpy as np
    import torch

    try:
        if args.mode == "home_exit":
            np.savez(args.output, **home_exit(env))
            return
        if args.mode == "restart_noise":
            np.savez(args.output, **restart_noise(env, args.resets))
            return
        record = {key: [] for key in ("obs", "reward", "terminated", "truncated", "reference_index", "cube_pose",
                                      "setdown", "allowed", "rewound", "reversing", "returning", "removed",
                                      "awaiting", "entered", "restart_start")}
        observations, _ = env.reset()
        record["obs"].append(observations["policy"].cpu().numpy())
        if args.mode in ("failure_start", "restart_start"):
            record["start_cube_pose"] = [torch.cat(env.cube_pose(), dim=-1).cpu().numpy()]
            record["start_index"] = [env.reference_index.cpu().numpy()]
        if args.mode == "restart_start":
            rewind = env.rewind
            position, quat, velocity = env.cube_state()
            record["start_cube_state"] = [torch.cat((position, quat, velocity), dim=-1).cpu().numpy()]
            record["start_restart"] = [rewind.restart_start.cpu().numpy()]
            record["start_rewound"] = [rewind.rewound.cpu().numpy()]
            record["start_removal_frame"] = [rewind.removal_frame.cpu().numpy()]
            record["restart_cube"] = [rewind.restart_cube.cpu().numpy()]
            record["box_centre"] = [rewind.box_centre.cpu().numpy()]
            index = env.reference_index
            for key in ("cube_pose", "palm_position", "object_pose", "q"):
                record[f"start_ref_{key}"] = [env.ref(key, index).cpu().numpy()]
                record[f"reference_{key}_0"] = [getattr(env.reference, key)[0].cpu().numpy()]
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
                    for key in ("removed", "awaiting", "entered", "restart_start"):
                        record[key].append(getattr(rewind, key).cpu().numpy())
                    if rewind.reverse:
                        record["reversing"].append(rewind.reversing.cpu().numpy())
                        record["returning"].append(rewind.returning.cpu().numpy())
        out = {key: np.stack(values) for key, values in record.items() if len(values)}
        np.savez(args.output, **out)
    finally:
        env.close()
        stack.close()


def _keypoints(env):
    from bimanual_training.reference import palm_keypoints

    return palm_keypoints(*env.palm_pose())


def home_exit(env):
    import numpy as np
    import torch

    rewind = env.rewind
    keys = ("returning", "exited_now", "home_timed_out", "home_steps", "palm_speed", "home_exit_palm", "home_exit_speed",
            "home_exit_hand")
    record = {key: [] for key in keys + ("palm_error", "hand_error", "keypoints", "terminated", "reference_index")}
    env.reset()
    with torch.no_grad():
        for _ in range(150):
            _, _, terminated, _, _ = env.step(env.reference_actions())
            for key in keys:
                record[key].append(getattr(rewind, key).cpu().numpy())
            record["palm_error"].append(rewind.palm_errors().cpu().numpy())
            record["hand_error"].append(rewind.hand_errors().cpu().numpy())
            record["keypoints"].append(_keypoints(env).cpu().numpy())
            record["terminated"].append(terminated.cpu().numpy())
            record["reference_index"].append(env.reference_index.cpu().numpy())
    out = {key: np.stack(values) for key, values in record.items()}
    out["dt"] = np.array(env.step_dt)
    return out


def restart_noise(env, resets):
    import numpy as np
    import torch

    from bimanual_training import limbs
    from bimanual_training.motion_imitation_cfg import OBSERVATIONS_PER_LIMB

    rewind = env.rewind
    record = {key: [] for key in ("q", "dq", "targets", "applied_targets", "previous_targets", "observed_targets",
                                  "restart_palm", "restart_hand", "restart_start", "keypoints", "exit_hand_q")}
    first = env.reference.palm_keypoints[0]
    for _ in range(resets):
        observations, _ = env.reset()
        record["q"].append(env.q.cpu().numpy())
        record["dq"].append(env.dq.cpu().numpy())
        record["targets"].append(env.position_targets.cpu().numpy())
        record["applied_targets"].append(env.applied_targets.cpu().numpy())
        record["previous_targets"].append(env.previous_targets.cpu().numpy())
        # The observation's targets: per Limb, after the normalised joints.
        joints = limbs.NUM_JOINTS
        per_limb = observations["policy"][:, :2 * OBSERVATIONS_PER_LIMB].view(env.num_envs, 2, OBSERVATIONS_PER_LIMB)
        record["observed_targets"].append(per_limb[..., joints:2 * joints].cpu().numpy())
        record["restart_palm"].append(rewind.restart_palm.cpu().numpy())
        record["restart_hand"].append(rewind.restart_hand.cpu().numpy())
        record["restart_start"].append(rewind.restart_start.cpu().numpy())
        record["exit_hand_q"].append(rewind.exit_hand_q.cpu().numpy())
        record["keypoints"].append((_keypoints(env) - first).square().sum(-1).mean(-1).sqrt().amax(dim=1).cpu().numpy())
    terminated = []
    with torch.no_grad():
        for _ in range(20):
            _, _, done, _, _ = env.step(env.reference_actions())
            terminated.append(done.cpu().numpy())
    out = {key: np.stack(values) for key, values in record.items()}
    out.update(terminated=np.stack(terminated), joint_lower=env.joint_lower.cpu().numpy(),
               joint_upper=env.joint_upper.cpu().numpy(), reference_q_0=env.reference.q[0].cpu().numpy(),
               finite=np.array(bool(torch.isfinite(env.q).all())))
    return out


if __name__ == "__main__":
    main()
