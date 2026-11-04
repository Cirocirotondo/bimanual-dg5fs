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

**Reversed Phase** (`--set rewind_mode=reverse`; `docs/adr/0006-step-rewind-reversed-phase.md`, terms
Reversal and Return home in `CONTEXT.md`; expand with `--rewind reverse`, 243 observations). Same
removal, rest, box and GR1 guard; what follows the rest replaces the Set-down. **Reversal**: the
Phase runs backward from the frame of the rest, 2 frames per step (`rewind_reverse_speed`), down to
the stop frame, 1424 in `basin_cube_1_lift` (the left Hand's Grip point comes within 8 cm of its
grip reference at 1474, the right at 1604, recovery.py's measure; minus 50 frames:
`rewind_reverse_stop_margin_frames`, or `rewind_reverse_stop_frame=N`). The targets are the
Reference's own frames (palm poses, hand joints, basin pose), the velocity targets negated and
doubled, the cube untracked; rewards and palm / hand-joint / Object terminations are the nominal ones
against the reversed targets; the policy observes the reversing bit (second to last). **Return home**:
at the stop frame the Reference is suspended (Phase held, targets the first frame, velocities zero);
the palm keypoint Gaussian widens to 20 cm (`rewind_home_palm_std_m`), the hand-joint one to 0.7 rad
(`rewind_home_hand_std_rad`), plus `rewind_home_progress_weight` x (1 - clip(d / 0.5 m, 0, 1)), d the
mean of the two palm errors and 0.5 m/rad x the hand-joint RMS error; no Object or cube term; palm,
hand-joint and Object terminations off, `cube_lost` stays; the policy observes the returning bit
(last). Both palms within 10 cm and both Hands within 0.4 rad RMS of the first frame: the exit, Phase
0, re-anchored as after a Set-down; after 150 steps without it the episode ends (`home_timeout`, no
penalty). The Set-down's own settings are not used. Logged: `Episode/rewind_entered_fraction`,
`rewind_reversal_done_fraction`, `rewind_home_success_fraction`, `rewind_success_fraction`,
`home_timeout_fraction`, `cube_lost_termination_fraction`, `rewind_reversal_steps`,
`rewind_home_steps`, and the state the exits leave (the larger Hand's): `rewind_home_exit_palm_m`,
`rewind_home_exit_speed_m_s`, `rewind_home_exit_hand_rad`. **Still exit** (`--set
rewind_home_still_m_s=V`, default None = off; `docs/adr/0006`, "Exit state"): the exit also needs both
palms slower than V m/s (the palm keypoints' RMS displacement over the last step); the budget and
`home_timeout` are unchanged. `evaluate.py --cube-removal` reports the Reversal (start / stop frame, duration,
frames followed back) and the Return home (with the exit's palm error and speed); its video shows "REVERSING (frame N ↓)", "RETURN HOME (t s)"
and "REWOUND", the Reference panel the reversed frame; `--replay` follows the Reversal backward.

**Restart initialization** (`--set rewind_restart_start_fraction=P`, default 0; either mode; term in
`CONTEXT.md`, `docs/adr/0006`'s last section). A share of the training resets starts exactly as an exit
leaves an episode, to practise the restarted, displaced cube grasp directly: Phase 0, the Limbs and the
basin at the first frame, the cube teleported as a removal teleports it (same Gaussian, box,
clearances, random yaw, at rest), the Reference re-anchored to it as after an exit, both bits 0,
`rewind_exit_grace_frames` as after an exit. Like a post-exit episode it allows no further removal (a
cube out ends it, `cube_lost`). Shares, in order: RSI draws the frame (0 with `rsi_start_probability`),
a Failure-state initialization replaces it with `rewind_failure_start_probability`, then P of the resets
left at frame 0 become Restart initializations (with 0.2 / 0.15 / 0.5: 8.5% of the resets). Logged:
`Episode/rewind_restart_start_fraction`, `rewind_restart_success_fraction` (began with one and reached
the Reference's end); `rewind_success_fraction` excludes them (removal, rewind, exit, end). Evaluation:
`evaluate.py --restart-start` (every episode, frame 0) and `evaluate_run.py <run> --restart-start
[--restart-start-only] [--repeats N]` (`restart_start.md` / `.json` / `.mp4`: per rollout the cube's
offset and yaw, grasped, in the basin, basin lifted, finished, termination and frame, start palm and hand
errors); the video shows "RESTART START". **Perturbed start** (`--set rewind_restart_arm_noise_rad=A`,
`rewind_restart_hand_noise_rad=H`, `rewind_restart_joint_velocity_std=W`, all default 0 = off, bit for bit
as before; `docs/adr/0006`, "Exit state"): a Restart initialization starts each arm / hand joint off the
first frame by a Gaussian of std A / H rad (clipped to the joint limits) and every joint velocity at a
Gaussian of std W rad/s (0: at rest), the drive targets, previous targets, hand actions and the exit's
hand-joint blend at the perturbed joints, as a real exit leaves them; A = 0.05 moves the palm keypoints
by 6.6 cm on average (larger Hand, RMS; median 6.3, at most 17.6 cm over 200 starts). Logged:
`Episode/rewind_restart_palm_m`, `rewind_restart_hand_rad` (the start state, comparable with the exits').

## Student distillation and Task evaluation (basin, stage 2)

    $PY training/scripts/train.py --num-envs 1024 --name student_a \
        --distill-teacher training/logs/motion_imitation/<teacher run>/model_N.pt [--aux-weight 0.1]
    $PY training/scripts/evaluate.py --checkpoint <student run>/model_N.pt --task --start 0 [--forced-release left]
    $PY training/scripts/evaluate_run.py <run> --task [--task-release left right] [--release-wall-step 720]

`docs/adr/0005-recurrent-student-distilled-without-phase.md`, terms in `CONTEXT.md` (Teacher, Student,
Distillation, Task evaluation). `--distill-teacher` trains a Student with RSL-RL's `DistillationRunner`
(DAgger: the Student drives, sampling with a fixed std of 0.2, the Teacher's mean action is the label,
MSE, 2 epochs per 24-step rollout, truncated BPTT over the 24 steps, lr 1e-3; `--distill-lr`,
`--distill-loss`, `--student-rnn-hidden`) in the Teacher's environment, read from the Teacher's
`config.json` (stage, Reference, Object, `recovery_*`, rewards; `--set` still overrides), with every
Hand loss entering a Recovery (`recovery_recover_any_loss`) so the Student's own losses are labelled, not
terminated. The Student is a GRU (256) and the Teacher's MLP shape (`agents.py`); it observes the
`student` group (`--set student_observations=true`, off by default: the Teacher's observations without
the shared Phase, the lost bits and the per-Hand Phases, 228 of 233 for the basin;
`student_observation_layout` in `motion_imitation_cfg.py`) while the Teacher keeps reading `policy`.
`--aux-weight W > 0` is variant b (`bimanual_training/distillation.py`): a linear head on the GRU state
also reconstructs the `privileged` group (Phases through a sigmoid and MSE, lost bits as logits with
BCE), loss = imitation + W x reconstruction, logged as `Loss/aux`; the head is saved with the checkpoint
and ignored at inference. Run directory, `config.json`, `model_<N>.pt`, `--resume` and `--max-iterations`
are PPO's, so `supervise_train.sh` drives it unchanged (no `--seed-checkpoint`: the Teacher is not a
Student checkpoint). `evaluate.py` recognises a Student's checkpoint, builds its environment from its run
and resets its memory at each rollout. Task evaluation (`--task`, the basin;
`bimanual_training/task_evaluation.py`) judges the Object, not the frame-by-frame tracking: only physical
terminations (the basin tilted over 60 deg or off the Table), a budget of 1.5x the Reference's length;
success = both Grip points within 5 cm of their grip references, then the basin 12 cm up for 1 s, then
set down (resting within 2 cm of its rest height) within 10 cm of the Reference's final pose. With
`--forced-release HAND` the release is triggered by the basin's state (8 cm up for 0.3 s, early in the lift;
`--release-lift-m`, `--release-hold-s`, or `--release-wall-step N` at a step instead) and the recovery
succeeds when both Hands regrasp and the basin is lifted 12 cm for 0.5 s again and set down. Reported too: lift-off and down times against the Reference's (basin_3: lift-off
684, peak 810, down 1028), the palms' DTW distance to the Reference's (per step of the warping path),
the frame-aligned errors as information, and the smoothness.

PPO fine-tuning of a Student (the ADR's "later RL fine-tune"; GRIT / RMA's asymmetric critic):

    $PY training/scripts/train.py --num-envs 1024 --name student_b_ppo \
        --student-ppo training/logs/motion_imitation/<student run>/model_2999.pt [--critic-init <teacher>/model_N.pt]

`--student-ppo` runs RSL-RL's `OnPolicyRunner` with `agents.MotionImitationStudentPPORunnerCfg`
(`bimanual_training/student_ppo.py`): the actor is the Student's `RNNModel` (GRU, then its MLP; shape
copied from the Student's `config.json`) initialised from the checkpoint's `student_state_dict` as it is
(weights, observation normalizer and the Gaussian std; `--init-std` replaces the std at the start, not on
a resume) and reading the `student` group only; the critic is a fresh MLP (512, 256) on `policy`, the
Teacher's observation with the Phase and the lost bits (`obs_groups = {"actor": ["student"], "critic":
["policy"]}`; `--critic-init CKPT` starts it from a PPO checkpoint's critic instead, e.g. the Teacher's).
PPO takes its recurrent path (trajectory mini-batches over the 24-step rollouts, GRU state reset on
dones). The environment, rewards and terminations are the Student's run's (its `config.json`; `--set`
still overrides) with `recovery_recover_any_loss` on, as in the Distillation. Defaults: lr 1e-4 with the
adaptive schedule, entropy 0, min std 0.1 (`--learning-rate`, `--schedule`, `--entropy-coef`,
`--min-std`). Checkpoints are PPO's (`actor_state_dict`, `critic_state_dict`), the run's `config.json`
says `"student_ppo": true`, `--resume` takes one of the run's own checkpoints (the iteration counts from
0), so `supervise_train.sh` drives it with seed `-`; `evaluate.py` / `evaluate_run.py` load the actor as a
Student (the run's environment, the memory reset at each rollout).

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
