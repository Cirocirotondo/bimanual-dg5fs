# Training

RL on the bimanual Twin in the style of simtoolreal_newton: Isaac Lab 3 (kit-less)
on Newton / MuJoCo-Warp, PPO from RSL-RL. Sim only. Terms (Reference, Phase,
Training stage, ...) are defined in `../CONTEXT.md`.

All commands run from `bimanual-dg5fs/` with the Isaac Lab interpreter:

    PY="env -u PYTHONPATH deps/IsaacLab/.venv/bin/python"

## Setup (once)

    bash training/setup.sh                       # Isaac Lab at the pinned commit in deps/, packages, USDs
    $PY training/scripts/build_reference.py teleoperation/demonstrations/20261012_093615_lift_cube_trimmed.npz

`convert_urdf.py` turns the Limb URDFs into `training/assets/usd/` (fixed joints
merged); `build_reference.py` turns a Demonstration into `training/references/<name>.npz`
(measured joints, Hand-base poses and fingertips in the world, checked against
the Hand base MuJoCo recorded).

## Stage 1: Motion imitation (no Object)

    $PY training/scripts/evaluate.py --replay                 # feed-forward check that the task is feasible
    $PY training/scripts/train.py --name stage1               # 1024 envs on the desktop, ~0.5 s per iteration
    tensorboard --logdir training/logs
    $PY training/scripts/evaluate.py --checkpoint training/logs/motion_imitation/<run>/model_<N>.pt [--start N]
    $PY training/scripts/evaluate_viser.py        # in the browser: http://localhost:8080

- 50 Hz, one control step per Reference frame; uniform Reference state
  initialization; the episode ends with the Reference.
- Actions (52), per Limb: Hand-base twist in the world frame -> one damped
  least-squares IK step on the arm; hand targets = mean Reference hand pose + 0.15 a.
- Observations (205): per Limb normalised q, targets, dq, Hand-base position and
  6D orientation, fingertips in the Hand-base frame; plus the Phase.
- Rewards: Hand-base keypoints (0.8, sigma 5 cm), hand q / dq, action rates.
  Termination: a Limb's Hand-base keypoint RMS > 8 cm or a hand joint off by
  > 1.35 rad for 5 steps.
- Success: from frame 0 to the end without termination, mean Hand-base error
  < 2 cm and hand joint RMS < 0.1 rad. `--replay` reaches 1.5 cm / 0.004 rad.

PPO uses simtoolreal's hyperparameters ([512, 256] ELU, lr 5e-5 fixed, 24 steps,
5 epochs x 4 minibatches, gamma 0.99, lambda 0.95, entropy 0.001) on RSL-RL's
OnPolicyRunner rather than simtoolreal's own PPO, which is tied to its single-arm env.

`evaluate_viser.py` picks run, checkpoint (or the feed-forward replay) and start
frame in the browser, streams the deterministic rollout, then lets you scrub it:
both Limbs, the Reference as a transparent ghost, Hand-base frames, per-Limb error
curves. "Terminate as in training" off lets a policy run to the end of the Reference.

Physics uses MuJoCo's native contacts (`use_mujoco_contacts=True`): Newton's own
pipeline sizes its buffers from every shape pair the two Limbs could form (3400
contacts, 17340 constraint rows per world, 18 GB at 4096 envs). With MuJoCo's
the run needs 3 GB at 1024 envs and is twice as fast.

## Grasp recovery (basin, stage 2)

    $PY training/scripts/expand_checkpoint.py <basin model_N.pt> <out>/model_0.pt --object basin --recovery
    $PY training/scripts/train.py --stage 2 --reference basin_3 --set object=basin --set recovery_enabled=true \
        --resume <out>/model_0.pt
    $PY training/scripts/evaluate.py --stage 2 --reference basin_3 --set object=basin --checkpoint <model>.pt \
        --start 620 --forced-release 720:left
    $PY training/scripts/evaluate_run.py <run> --forced-release 720 800 900 [--forced-release-only]

Off by default (`recovery_enabled`; the `recovery_*` settings, `--set` as any other).
On, each Hand has its own Phase (`docs/adr/0003-recovery-per-hand-phase.md`, terms in
`CONTEXT.md`): a Hand is lost when its Grip point (the middle of its basin bar) stays
more than 8 cm from a fixed point in its Hand-base frame (where the bar sits while the
Reference lifts) for 5 steps while the Reference holds it (until the basin is back down),
back within 5 cm for 5 steps. A loss after a Forced release (20% of the episodes: during
the lift one Hand opens and its arm retreats from its bar, 0.25 m/s outward and 0.15 m/s
down, for 20 steps; at its end that Hand is lost, whatever its distance: a policy learned
to keep the open Hand within reach otherwise) or a Failure-state initialization (15% of the resets: a lifted frame
with a Forced release at once) starts a Recovery: the holding Hand's Phase freezes and
it must keep its Grip point still, the lost Hand replays its approach from its
Re-entry frame (searched in the last 150 frames of its approach) aimed at its bar where
it is now; both resume once it is back and the
basin is within the Object thresholds of the frozen frame, or the episode ends after
200 steps. While a Forced release's loss window is open the basin's own track does not
end the episode. Any other loss ends the episode (`hand_lost`); evaluation lets any loss
recover, and reports why an episode ended early. Observations: 233 (per Limb its Grip point in the Hand-base frame, its lost
bit and its own Phase, last). Logged: `Episode/recovery_*`, `hand_lost_termination_fraction`,
`forced_release_fraction`, `failure_start_fraction`. The windows found in the Reference
are printed at startup (`[recovery] ...`).

## Step rewind (basin_cube, stage 2)

    $PY training/scripts/truncate_reference.py basin_cube_1 --end 2200 --name basin_cube_1_lift
    $PY training/scripts/expand_checkpoint.py <basin_cube model_N.pt> <out>/model_0.pt --object basin_cube --rewind
    $PY training/scripts/train.py --stage 2 --reference basin_cube_1_lift --set object=basin_cube \
        --set rewind_enabled=true --resume <out>/model_0.pt
    $PY training/scripts/evaluate.py --stage 2 --reference basin_cube_1_lift --set object=basin_cube \
        --checkpoint <model>.pt --start 1900 --cube-removal 2000
    $PY training/scripts/evaluate_run.py <run> --cube-removal 2000 2100 [--cube-removal-only]

Off by default (`rewind_enabled`; the `rewind_*` settings, `--set` as any other;
`docs/adr/0004-step-rewind-reward-set-down.md`, terms in `CONTEXT.md`). Trained on
`basin_cube_1_lift`, the Demonstration cut at frame 2200, just after the basin's highest frame
(2194; no lowering or set-down of its own). A truncated Reference keeps its source's Phase mapping:
its sidecar's `phase_last_index_of_source` (2606) becomes the observed Phase's denominator unless
`--set phase_last_index=N` says otherwise, so a policy trained on the full Demonstration sees the
same Phase at each frame; likewise its `default_hand_of_source` (the source's mean hand pose, on
which the hand actions are residuals) replaces the cut's own mean. While the Reference has the cube in the basin (frames 982 to the end), the cube
centre leaving the basin (outside its inner radius at its height, or below its bottom) for 5
steps is a cube out. In training only an environment-made removal may rewind: 15% of the resets
start at a lifted frame (lift-off + 20 to the peak, 1965-2194) with the cube teleported onto the
Table (the Reference's cube start + 10 cm Gaussian, in a +-35 cm box, clear of the basin and the
Hands, random yaw), 20% of the episodes starting before the lift have it teleported at such a
frame; any other cube out ends the episode (`cube_lost`), so does a second one. Once the removed
cube rests (5 steps on the Table, < 5 cm/s) inside the box, a Set-down starts: the Phase freezes,
every Reference target is the first frame's (basin, Hand bases, hand joints; the cube untracked),
the palm, hand-joint and Object terminations are off, the policy observes a Set-down bit (242
observations, last); after 200 steps it ends (`setdown_timeout`). When the basin is back within
12 cm / 0.5 rad of its first frame at rest and both Hands within 10 cm of theirs, the Phase
returns to 0 and the Reference is replayed re-anchored: step 1 to the cube where it rests
(translation, yaw folded into +-45 deg), step 2 (from the cube's release, frame 1012) to the basin
where it was set down, blended over the cube's carry (604-1012), the cube's anchor ramped in from
none at frame 0 (where the exit left the Hands) to the grasp (509; `rewind_blend_anchors`). Evaluation
lets any cube out rewind (`rewind_any_removal`). Logged: `Episode/rewind_*`,
`setdown_timeout_fraction`, `cube_lost_termination_fraction`. The frames found in the Reference are
printed at startup (`[rewind] ...`).

## Fleet (tars / case / ur5)

`training/fleet/`: `fleet.sh` pushes the project, launches supervised runs in
rootless docker (simtoolreal_newton's `str_newton:v2` image, same Isaac Lab commit),
reports status and pulls results; `supervise_train.sh` restarts a run from its newest
checkpoint until its target; `wait_wave.sh` waits for a wave and pulls it. About
100-125k steps/s per GPU at 4096 envs. How agents run waves: `../GPU_AGENT_BRIEF.md`,
`../FLEET_DISPATCHER.md`, `../WAVE_PLAN.md`; the diary is `../NIGHT_LOG.md`.

The UR5 PC is a fourth host (`HOST=ur5`, ssh alias via tars; `ur5-case` via case;
gpu_worker slot `ur5`, runs pulled as `UR5_*`). It trains natively like the desktop:
`push` symlinks `deps/IsaacLab` to simtoolreal_newton's checkout there (same
commit, used read-only) and refuses to leave < 10 GB free; `0 supervise` runs
`supervise_train.sh` under setsid (pid in `training/logs/queue/<run>.pid`), at most
1024 envs, one run at a time, only when the GPU has <= 2 GB used; `stop <run>`
kills that run's process group only. It is the robot's control PC: never touch
the user's processes there.

Next stages: a fixed Object pose, then a Transform bank.
