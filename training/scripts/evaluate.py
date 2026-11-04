#!/usr/bin/env python3
"""Runs the Reference once from a start frame and scores the tracking.

    # a trained policy (deterministic: the mean action)
    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python training/scripts/evaluate.py \
        --checkpoint training/logs/motion_imitation/<run>/model_3000.pt [--start 0] \
        [--video rollout.mp4] [--json result.json]
    # no policy: feed-forward actions from the Reference (checks the task is feasible)
    ... training/scripts/evaluate.py --replay

Success (Motion imitation stage): the whole Reference without early termination,
mean Hand-base position error under 2 cm and mean hand joint RMS error under
0.1 rad (worst Limb at each step). With an articulated Object (the book) its
joint error against the Reference (the hinge) is reported too, with the final
angle reached next to the Reference's; it does not enter the success test. For the
bag (10 joints) the error is the worst joint's and the angles the largest of any joint.
With basin_cube (the cube beside the basin) the cube's error against its track is
reported too, with where it ends (height, in the basin or not) and where it is
when the basin is highest; its error enters the success test with the Object's gates.

--video renders the rollout next to the Reference with the MuJoCo Scene
(bimanual_training/video.py). training/scripts/evaluate_run.py does all of this
for a run's checkpoint at several start frames.

Grasp recovery (a checkpoint trained with --set recovery_enabled=true, or expanded with
scripts/expand_checkpoint.py --recovery): --forced-release FRAME[:HAND] opens one Hand
(left, right; random when omitted) at that Reference frame as a training Forced release
does, with any Hand loss entering a Recovery (recover_any_loss), and reports what followed:
the loss and its Re-entry frame, whether the Hand regrasped, the frame the Phases resumed
at and whether the episode finished the Reference. With --set recovery_table_clearance_m=0.03
the Table is forbidden during the Recovery (termination reason: table); the basin's bottom rim
height above the Table is reported at the release and at its lowest during the Recovery.

    ... training/scripts/evaluate.py --stage 2 --reference basin_3 --set object=basin \
        --checkpoint <model>.pt --start 620 --forced-release 720:left

Step rewind (basin_cube; a checkpoint trained with --set rewind_enabled=true, or expanded with
scripts/expand_checkpoint.py --rewind): --cube-removal FRAME teleports the cube onto the Table at
that Reference frame (one where the Reference has the cube in the basin, e.g. while it is lifted)
as a training removal does, with any cube out allowed to rewind (rewind_any_removal) and the
training perturbations off, and reports what followed: where the cube came to rest, how long the
Set-down took, whether its exit was reached, whether the episode then finished the Reference, and
why it ended early otherwise. With rewind_mode "reverse" (docs/adr/0006) it reports instead the
Reversal (the frame it began at, its stop frame, its duration, how many frames back it was followed,
whether the stop frame was reached) and the Return home (its duration, whether its exit was reached, and
the state the exit left: the larger Hand's palm keypoint error to the first frame and palm speed).

    ... training/scripts/evaluate.py --stage 2 --reference basin_cube_1_lift --set object=basin_cube \
        --checkpoint <model>.pt --start 1900 --cube-removal 2000

Restart initialization (basin_cube; CONTEXT.md, docs/adr/0006's last section): --restart-start begins
the episode (at frame 0) as a Step rewind's exit leaves one -- the cube teleported onto the Table as a
removal teleports it, the Reference re-anchored to it -- and reports the cube's offset from the
Reference's start and its yaw, whether the cube was grasped (lifted LIFTED_M off the Table), put in the
basin (its centre inside the basin, below the rim, at some step), the basin lifted with it (as
cube_lifted_in_basin), whether the Reference's end was reached, the termination's reason and frame, and the
Limbs' start state (the larger Hand's palm keypoint and hand-joint errors to the first frame, after any
rewind_restart_*_noise perturbation).

    ... training/scripts/evaluate.py --stage 2 --reference basin_cube_1_lift --set object=basin_cube \
        --set rewind_mode=reverse --checkpoint <model>.pt --restart-start
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")       # before anything imports mujoco

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bimanual_training.launch import add_env_arguments, make_env, parse_settings, run_env_settings  # noqa: E402

PALM_SUCCESS_M = 0.02
HAND_SUCCESS_RAD = 0.1
HIGH_FREQUENCY_HZ = 4.0       # joint motion above this counts as vibration
# Training stage 2 (with the Object): its mean and largest distance from the Reference.
OBJECT_MEAN_SUCCESS_M = 0.03
OBJECT_MAX_SUCCESS_M = 0.07   # simtoolreal_newton's gate
# basin_cube: the basin counts as lifted (with the cube in it or not) this far above its start.
LIFTED_M = 0.05


def smoothness(q, dt):
    """Vibration measures of a joint trajectory ``(T, 2, 26)`` sampled every ``dt``.

    ``*_acc_rms``: RMS joint acceleration [rad/s^2], arm and hand apart.
    ``*_hf``: share of the joint-velocity power above HIGH_FREQUENCY_HZ (0..1).
    """
    from bimanual_training import limbs

    out = {}
    if len(q) < 8:
        return out
    velocity = np.diff(q, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    frequencies = np.fft.rfftfreq(len(velocity), dt)
    power = np.abs(np.fft.rfft(velocity - velocity.mean(axis=0), axis=0)) ** 2
    for name, joints in (("arm", slice(0, limbs.NUM_ARM)), ("hand", slice(limbs.NUM_ARM, None))):
        out[f"{name}_acc_rms"] = float(np.sqrt(np.mean(acceleration[..., joints] ** 2)))
        total = power[..., joints].sum()
        out[f"{name}_hf"] = float(power[frequencies > HIGH_FREQUENCY_HZ][..., joints].sum() / max(total, 1e-12))
    return out


def is_distilled(checkpoint):
    """True for a Student's checkpoint (train.py --distill-teacher, or --student-ppo), False for a PPO one."""
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return "student_state_dict" in loaded or is_fine_tuned_student(checkpoint, loaded)


def run_config(checkpoint):
    """The config.json next to a checkpoint (its run's), or None."""
    config = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "config.json")
    return json.load(open(config)) if os.path.isfile(config) else None


def is_fine_tuned_student(checkpoint, loaded):
    """True for a checkpoint of train.py --student-ppo (PPO's format, a recurrent actor on the student group)."""
    from bimanual_training.student_ppo import is_student_ppo

    return "actor_state_dict" in loaded and is_student_ppo(loaded, run_config(checkpoint))


def load_policy(env, checkpoint, device):
    import importlib.metadata as metadata

    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "student_state_dict" in loaded:
        return load_student(env, checkpoint, loaded["student_state_dict"], device)
    if is_fine_tuned_student(checkpoint, loaded):
        return load_fine_tuned_student(env, checkpoint, loaded["actor_state_dict"], device)

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import OnPolicyRunner

    from bimanual_training.agents import MotionImitationPPORunnerCfg

    agent_cfg = handle_deprecated_rsl_rl_cfg(MotionImitationPPORunnerCfg(), metadata.version("rsl-rl-lib"))
    agent_cfg.device = device
    runner = OnPolicyRunner(RslRlVecEnvWrapper(env), agent_cfg.to_dict(), log_dir=None, device=device)
    # A checkpoint expanded to a new observation layout (scripts/expand_checkpoint.py) carries no
    # optimizer state, as train.py --resume handles too.
    fresh = loaded.get("optimizer_state_dict") is None
    runner.load(checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True}
                if fresh else None)
    return runner.get_inference_policy(device=device)


def load_student(env, checkpoint, state_dict, device):
    """A distilled Student (recurrent) as its run's config.json describes it, in evaluation mode: its
    forward is the mean action, its recurrent state persists between calls (reset() clears it)."""
    import copy
    import importlib.metadata as metadata

    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

    config = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "config.json")
    agent = json.load(open(config))["agent"] if os.path.isfile(config) else {}
    if "student" in agent:
        student_cfg, groups = copy.deepcopy(agent["student"]), agent["obs_groups"]["student"]
    else:
        # No config.json next to it: the default Student, with the GRU size of the weights.
        from bimanual_training.agents import MotionImitationDistillationRunnerCfg

        defaults = handle_deprecated_rsl_rl_cfg(MotionImitationDistillationRunnerCfg(), metadata.version("rsl-rl-lib"))
        student_cfg, groups = defaults.to_dict()["student"], ["student"]
        student_cfg["rnn_hidden_dim"] = int(state_dict["rnn.rnn.weight_hh_l0"].shape[1])
    return recurrent_policy(env, checkpoint, student_cfg, groups, state_dict, device)


def load_fine_tuned_student(env, checkpoint, state_dict, device):
    """A Student fine-tuned with PPO (train.py --student-ppo): its actor as its run's config.json describes
    it (the Student's RNNModel on the actor's groups), in evaluation mode, as load_student."""
    import copy

    config = run_config(checkpoint)
    if config is None:
        raise SystemExit(f"{checkpoint}: a --student-ppo checkpoint needs its run's config.json (the actor's model)")
    agent = config["agent"]
    return recurrent_policy(env, checkpoint, copy.deepcopy(agent["actor"]), agent["obs_groups"]["actor"], state_dict,
                            device)


def recurrent_policy(env, checkpoint, model_cfg, groups, state_dict, device):
    """A Student's model (``model_cfg``: its RSL-RL settings with ``class_name``) on the observation ``groups``
    with the weights ``state_dict``, in evaluation mode."""
    from rsl_rl.utils import resolve_callable
    from tensordict import TensorDict

    missing = [group for group in groups if group not in env.single_observation_space.spaces]
    if missing:
        raise SystemExit(f"{checkpoint} is a Student's: the environment needs its observation groups {missing} "
                         "(--set student_observations=true)")
    obs = TensorDict({group: torch.zeros(1, env.single_observation_space[group].shape[0]) for group in groups},
                     batch_size=[1])
    model_class = resolve_callable(model_cfg.pop("class_name"))
    model = model_class(obs, {"student": groups}, "student", env.cfg.action_space, **model_cfg)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def rollout(env, policy, start):
    """One deterministic rollout of a 1-env environment from Reference frame ``start``.

    ``policy`` None runs the feed-forward replay. Returns the scores and, per
    tracked frame, the joints and the Reference frame they were scored against.
    """
    from tensordict import TensorDict

    from bimanual_training import limbs

    env.cfg.rsi_start_index = int(start)
    observations, _ = env.reset()
    if policy is not None:
        # A recurrent Student starts the episode with an empty memory (a no-op for an MLP policy).
        policy.reset()
    palm, hand, tips, q, targets, index, steps = [], [], [], [], [], [], []
    has_object = hasattr(env, "object_pose")
    has_joints = bool(getattr(env, "articulated", False))
    has_cube = bool(getattr(env, "extra_objects", None))       # the cube beside the basin
    cube = {key: [] for key in ("error", "angle", "height", "above", "distance", "basin_height")}
    cube_pose, reference_cube = [], []                          # per traced frame, for the video
    object_error, object_angle, object_height, object_pose = [], [], [], []
    joint_error, joint_q, joint_reference = [], [], []          # per scored step: hinge error, angle, Reference's
    object_joint_q, reference_joint_q = [], []                  # per traced frame, for the video
    reference_q, reference_object = [], []
    terminated_at = termination_reason = None
    # Step rewind: per traced frame the Set-down's state (video), and what followed a removal.
    has_rewind = getattr(env, "rewind", None) is not None
    # A Restart initialization: the cube where it was put, and what the policy made of it.
    restart = restart_start(env) if has_rewind else None
    setdown_trace, setdown_steps_trace, rewound_trace, cube_rest_trace = [], [], [], []
    rewind = {"removal_frame": None, "cube_rest_position_m": None, "setdown_entered": False, "setdown_steps": 0,
              "exit_reached": False, "exit_at_step": None, "cube_lost": False, "setdown_timeout": False}
    # rewind_mode "reverse": the Reversal and the Return home.
    reverse = has_rewind and bool(env.rewind.reverse)
    reversing_trace, returning_trace, home_steps_trace = [], [], []
    if reverse:
        rewind.update(mode="reverse", reversal_start_frame=None, reversal_stop_frame=int(env.rewind.stop_frame),
                      reversal_lowest_frame=None, reversal_steps=0, reversal_done=False, home_steps=0,
                      home_timeout=False, exit_palm_cm=None, exit_speed_m_s=None, exit_hand_rad=None)
    # Grasp recovery: per traced frame the lost bits, each Hand's Phase and the Grip points (video),
    # and what followed a Forced release.
    has_recovery = getattr(env, "recovery", None) is not None
    lost_trace, limb_index, grip_points, recovering, releasing = [], [], [], [], []
    recovery = {"release_frame": None, "release_hand": None, "release_end_distance_m": None,
                "lost_hand": None, "lost_at_frame": None,
                "reentry_frame": None, "regrasped": False, "resumed_at_frame": None, "recovery_steps": 0,
                "hand_lost_termination": False, "recovery_timeout": False, "table_termination": False,
                "rim_clearance_at_release_m": None, "rim_clearance_min_in_recovery_m": None}
    # no_grad, not inference_mode: inference tensors left in the environment's
    # buffers would stop a later checkpoint's runner from initialising.
    with torch.no_grad():
        while True:
            if policy is None:
                actions = env.reference_actions()
            else:
                actions = policy(TensorDict(observations, batch_size=[env.num_envs]))
            observations, _, early, timeout, extras = env.step(actions)
            metrics = extras["metrics"]
            palm.append(float(metrics["palm_position_error_m"][0]))
            hand.append(float(metrics["hand_rms_error_rad"][0]))
            tips.append(float(metrics["fingertip_error_m"][0]))
            if has_object:
                object_error.append(float(metrics["object_position_error_m"][0]))
                object_angle.append(float(metrics["object_orientation_error_rad"][0]))
                object_height.append(float(metrics["object_height_m"][0]))
            if has_cube:
                for key, metric in (("error", "cube_position_error_m"), ("angle", "cube_orientation_error_rad"),
                                    ("height", "cube_height_m"), ("above", "cube_above_basin_m"),
                                    ("distance", "cube_basin_distance_m"), ("basin_height", "object_height_m")):
                    cube[key].append(float(metrics[metric][0]))
            if has_recovery:
                state = {key: value[0] for key, value in extras["recovery"].items()}
                frame = int(extras["reference_index"][0])
                if bool(state["releasing"]) and recovery["release_frame"] is None:
                    recovery["release_frame"] = frame
                    recovery["release_hand"] = limbs.SIDES[int(state["release_hand"])]
                    recovery["rim_clearance_at_release_m"] = float(state["rim_clearance"])
                if float(state["release_end_distance"]) >= 0.0 and recovery["release_end_distance_m"] is None:
                    recovery["release_end_distance_m"] = float(state["release_end_distance"])
                    recovery["release_end_tilt_rad"] = basin_tilt(env, frame)
                if bool(state["in_recovery"]) and recovery["lost_hand"] is None:
                    lost = int(state["lost"].long().argmax())
                    recovery.update(lost_hand=limbs.SIDES[lost], lost_at_frame=frame,
                                    reentry_frame=int(state["limb_index"][lost]))
                recovery["regrasped"] |= bool(state["regained"].any()) or bool(state["resumed"])
                if bool(state["resumed"]) and recovery["resumed_at_frame"] is None:
                    recovery["resumed_at_frame"] = frame
                recovery["recovery_steps"] += int(state["in_recovery"])
                if bool(state["in_recovery"]) or bool(state["table"]):
                    clearance = float(state["rim_clearance"])
                    lowest = recovery["rim_clearance_min_in_recovery_m"]
                    recovery["rim_clearance_min_in_recovery_m"] = clearance if lowest is None else min(lowest, clearance)
                recovery["table_termination"] |= bool(state["table"])
                recovery["hand_lost_termination"] |= bool(state["hand_lost"])
                recovery["recovery_timeout"] |= bool(state["recovery_timeout"])
            if restart is not None and not restart["in_basin"]:
                from bimanual_dg5fs import scene

                above, distance = float(metrics["cube_above_basin_m"][0]), float(metrics["cube_basin_distance_m"][0])
                restart["in_basin"] = bool(0.0 < above < scene.BASIN_HEIGHT and distance < scene.BASIN_BOTTOM_RADIUS)
            if has_rewind:
                state = {key: value[0] for key, value in extras["rewind"].items()}
                if int(state["removed_at"]) >= 0 and rewind["removal_frame"] is None:
                    rewind["removal_frame"] = int(state["removed_at"])
                if bool(state["entered"]) and not rewind["setdown_entered"]:
                    rewind["setdown_entered"] = True
                    rewind["cube_rest_position_m"] = [round(float(v), 4) for v in state["cube_rest"]]
                rewind["setdown_steps"] = int(state["setdown_steps"])
                if bool(state["exited_now"]):
                    rewind["exit_reached"] = True
                    rewind["exit_at_step"] = int(env.episode_length_buf[0])
                rewind["cube_lost"] |= bool(state["cube_lost"])
                rewind["setdown_timeout"] |= bool(state["setdown_timeout"])
                if reverse:
                    if int(state["reversal_start"]) >= 0 and rewind["reversal_start_frame"] is None:
                        rewind["reversal_start_frame"] = int(state["reversal_start"])
                    if bool(state["reversing"]):
                        frame = int(extras["reference_index"][0])
                        lowest = rewind["reversal_lowest_frame"]
                        rewind["reversal_lowest_frame"] = frame if lowest is None else min(lowest, frame)
                    rewind["reversal_steps"] = int(state["reverse_steps"])
                    rewind["home_steps"] = int(state["home_steps"])
                    rewind["reversal_done"] |= bool(state["reversal_done"])
                    rewind["home_timeout"] |= bool(state["home_timeout"])
                    if bool(state["exited_now"]):
                        # The state the Return home's exit left (the larger Hand's).
                        rewind.update(exit_palm_cm=round(100.0 * float(state["home_exit_palm"]), 1),
                                      exit_speed_m_s=round(float(state["home_exit_speed"]), 3),
                                      exit_hand_rad=round(float(state["home_exit_hand"]), 3))
            if has_joints:
                scored = int(extras["reference_index"][0])
                joint_error.append(float(metrics["object_joint_error_rad"][0]))
                joint_q.append(float(metrics["object_joint_q_rad"][0]))
                joint_reference.append(float(env.reference.object_joint_q[scored, 0]))
            if bool(early[0]):
                terminated_at = int(extras["reference_index"][0])
                termination_reason = ending(extras)
                break
            if bool(timeout[0]):
                break
            # The state the errors were measured on (an ending step has already reset it).
            q.append(env.q[0].cpu().numpy())
            # The Reference as this episode sees it (moved by the Object placement in stage 3).
            frame = env.reference_index[:1]
            reference_q.append(env.ref("q", frame, env_ids=frame.new_zeros(1))[0].cpu().numpy())
            if has_object:
                reference_object.append(env.ref("object_pose", frame, env_ids=frame.new_zeros(1))[0].cpu().numpy())
            targets.append(env.applied_targets[0].cpu().numpy())
            if has_object:
                position, quat = env.object_pose()
                object_pose.append(torch.cat((position[0], quat[0])).cpu().numpy())
            if has_cube:
                position, quat = env.cube_pose()
                cube_pose.append(torch.cat((position[0], quat[0])).cpu().numpy())
                reference_cube.append(env.ref("cube_pose", frame, env_ids=frame.new_zeros(1))[0].cpu().numpy())
            if has_joints:
                object_joint_q.append(env.object_joint_q()[0].cpu().numpy())
                reference_joint_q.append(env.ref("object_joint_q", frame, env_ids=frame.new_zeros(1))[0].cpu().numpy())
            index.append(int(env.reference_index[0]))
            # The episode's steps so far (the Phase stands still in a Recovery; the steps do not).
            steps.append(int(env.episode_length_buf[0]))
            if has_recovery:
                state = extras["recovery"]
                lost_trace.append(state["lost"][0].cpu().numpy())
                limb_index.append(state["limb_index"][0].cpu().numpy())
                grip_points.append(state["grip_points"][0].cpu().numpy())
                recovering.append(bool(state["in_recovery"][0]))
                releasing.append(bool(state["releasing"][0]))
            if has_rewind:
                state = extras["rewind"]
                setdown_trace.append(bool(state["setdown"][0]))
                setdown_steps_trace.append(int(state["setdown_steps"][0]))
                rewound_trace.append(bool(state["rewound"][0]))
                cube_rest_trace.append(state["cube_rest"][0].cpu().numpy() if bool(state["entered"][0]) else None)
                if reverse:
                    reversing_trace.append(bool(state["reversing"][0]))
                    returning_trace.append(bool(state["returning"][0]))
                    home_steps_trace.append(int(state["home_steps"][0]))
    palm, hand, tips = np.array(palm), np.array(hand), np.array(tips)
    span = env.reference.last_index - int(start)
    result = {
        "start": int(start),
        "frames_tracked": len(palm),
        "frames_to_track": span,
        "terminated_at": terminated_at,
        "termination_reason": termination_reason,
        "palm_mean_m": float(palm.mean()), "palm_max_m": float(palm.max()),
        "hand_rms_mean_rad": float(hand.mean()), "hand_rms_max_rad": float(hand.max()),
        "fingertip_mean_m": float(tips.mean()), "fingertip_max_m": float(tips.max()),
    }
    result["success"] = bool(terminated_at is None and len(palm) >= span
                             and palm.mean() < PALM_SUCCESS_M and hand.mean() < HAND_SUCCESS_RAD)
    if has_object:
        object_error = np.array(object_error)
        result.update({
            "object_mean_m": float(object_error.mean()), "object_max_m": float(object_error.max()),
            "object_angle_mean_rad": float(np.mean(object_angle)),
            "object_lift_m": float(max(object_height) - env.reference.object_pose[0, 2].item()),
            "reference_lift_m": float((env.reference.object_pose[:, 2].max() - env.reference.object_pose[0, 2]).item()),
        })
        result["success"] = bool(result["success"] and object_error.mean() < OBJECT_MEAN_SUCCESS_M
                                 and object_error.max() < OBJECT_MAX_SUCCESS_M)
    if has_joints:
        # The hinge: its error, the angle reached at the last tracked frame and the widest
        # opening, each next to the Reference's over the same frames. The angles come from
        # the trace: an episode's ending step has already reset the hinge to the start frame.
        # With several joints (the bag) the error is the worst joint's and the angles the largest
        # of any joint.
        traced, traced_reference = np.ravel(object_joint_q), np.ravel(reference_joint_q)
        if env.reference.object_joints > 1:
            # Several joints (the bag's bends and twists): the largest angle of any joint at each frame.
            traced = np.abs(np.asarray(object_joint_q)).max(axis=1) if len(object_joint_q) else traced
            traced_reference = (np.abs(np.asarray(reference_joint_q)).max(axis=1) if len(reference_joint_q)
                                else traced_reference)
        if not len(traced):
            traced, traced_reference = np.asarray(joint_q), np.asarray(joint_reference)
        result.update({
            "object_joint_error_mean_rad": float(np.mean(joint_error)),
            "object_joint_error_max_rad": float(np.max(joint_error)),
            "object_joint_final_rad": float(traced[-1]), "reference_joint_final_rad": float(traced_reference[-1]),
            "object_joint_max_rad": float(np.max(traced)), "reference_joint_max_rad": float(np.max(traced_reference)),
        })
    if has_cube:
        result.update(cube_scores(env, cube))
        # The cube is tracked like the Object, with the same gates.
        result["success"] = bool(result["success"] and result["cube_mean_m"] < OBJECT_MEAN_SUCCESS_M
                                 and result["cube_max_m"] < OBJECT_MAX_SUCCESS_M)
    if has_rewind:
        rewind["setdown_time_s"] = rewind["setdown_steps"] * env.step_dt
        rewind["finished"] = bool(terminated_at is None)
        rewind["termination_reason"] = termination_reason
        if reverse:
            rewind["reversal_time_s"] = rewind["reversal_steps"] * env.step_dt
            rewind["home_time_s"] = rewind["home_steps"] * env.step_dt
            start_frame, lowest = rewind["reversal_start_frame"], rewind["reversal_lowest_frame"]
            # How far back the reversed Reference was followed (to the stop frame when it was reached).
            if rewind["reversal_done"] and start_frame is not None:
                lowest = rewind["reversal_stop_frame"] if lowest is None else min(lowest, rewind["reversal_stop_frame"])
            rewind["reversed_frames"] = (None if start_frame is None else
                                         0 if lowest is None else max(0, start_frame - lowest))
        result["rewind"] = rewind
    if restart is not None:
        restart.update(grasped=bool(result["cube_lift_m"] >= LIFTED_M), basin_lifted=bool(result["cube_lifted_in_basin"]),
                       finished=bool(terminated_at is None), termination_reason=termination_reason,
                       terminated_at=terminated_at, frames_tracked=len(palm))
        result["restart"] = restart
    if has_recovery:
        recovery["finished"] = bool(terminated_at is None and len(palm) >= span)
        recovery["termination_reason"] = termination_reason
        result["recovery"] = recovery
    # Vibration of the joints, of the targets sent to the drives, and of the
    # Reference over the same frames: the policy should be no shakier than the demo.
    dt = env.step_dt
    # The Reference this episode followed (moved by the Object placement in stage 3).
    followed = np.array(reference_q) if reference_q else np.zeros((0, 2, 26))
    result["smoothness"] = {"joints": smoothness(np.array(q), dt), "targets": smoothness(np.array(targets), dt),
                            "reference": smoothness(followed, dt)}
    trace = {"q": np.array(q), "reference_index": np.array(index), "palm_m": palm[:len(q)], "hand_rad": hand[:len(q)],
             "step": np.array(steps), "step_dt": float(dt),
             "object_pose": np.array(object_pose) if has_object else None,
             "reference_q": np.array(reference_q), "reference_object": np.array(reference_object) if has_object else None,
             "object_joint_q": np.array(object_joint_q) if has_joints else None,
             "reference_object_joint_q": np.array(reference_joint_q) if has_joints else None,
             "cube_pose": np.array(cube_pose) if has_cube else None,
             "reference_cube": np.array(reference_cube) if has_cube else None}
    if has_rewind:
        trace.update({"setdown": np.array(setdown_trace), "setdown_steps": np.array(setdown_steps_trace),
                      "rewound": np.array(rewound_trace), "cube_rest": cube_rest_trace,
                      # The Set-down's targets: the Reference's first frame.
                      "setdown_reference_q": env.reference.q[0].cpu().numpy(),
                      "setdown_reference_object": env.reference.object_pose[0].cpu().numpy(),
                      "setdown_palm_targets": env.reference.palm_position[0].cpu().numpy()})
        if reverse:
            trace.update({"reversing": np.array(reversing_trace), "returning": np.array(returning_trace),
                          "home_steps": np.array(home_steps_trace)})
        trace["restart_start"] = restart is not None
    if has_recovery:
        trace.update({"lost": np.array(lost_trace), "limb_index": np.array(limb_index),
                      "grip_points": np.array(grip_points), "in_recovery": np.array(recovering),
                      "releasing": np.array(releasing)})
    if hasattr(env, "placement"):
        import math

        entry = int(env.placement[0])
        t = env.bank_translation[entry]
        trace["placement"] = (f"pose: x {100 * float(t[0]):+.1f} cm, y {100 * float(t[1]):+.1f} cm, "
                              f"yaw {math.degrees(float(env.bank_yaw[entry])):+.1f} deg")
    return result, trace


def restart_start(env):
    """env 0's Restart initialization just after its reset: the cube's offset [cm] from the Reference's cube
    start and its yaw [deg] as drawn and folded onto the Reference's, and the Limbs' start state (after any
    rewind_restart_*_noise perturbation; the larger Hand's): palm keypoint RMS error [cm] and hand-joint RMS
    error [rad] to the first frame; None when the episode began otherwise."""
    import math

    from bimanual_training.placement import fold_yaw

    rewind = env.rewind
    if not bool(rewind.restart_start[0]):
        return None
    cube = rewind.restart_cube[0].tolist()
    centre = rewind.box_centre.tolist()
    return {"cube_offset_cm": [round(100.0 * (cube[0] - centre[0]), 1), round(100.0 * (cube[1] - centre[1]), 1)],
            "cube_yaw_deg": round(math.degrees(cube[3]), 1),
            "cube_yaw_folded_deg": round(math.degrees(float(fold_yaw(cube[3] - rewind.cube_start_yaw))), 1),
            "start_palm_cm": round(100.0 * float(rewind.restart_palm[0]), 2),
            "start_hand_rad": round(float(rewind.restart_hand[0]), 3),
            "grasped": False, "in_basin": False, "basin_lifted": False}


def restart_line(r):
    """One line on a rollout begun with a Restart initialization (rollout()'s ``result["restart"]``)."""
    x, y = r["cube_offset_cm"]
    start = (f", Limbs {r['start_palm_cm']:.1f} cm / {r['start_hand_rad']:.2f} rad off the first frame"
             if "start_palm_cm" in r else "")
    text = (f"RESTART START: cube at ({x:+.1f}, {y:+.1f}) cm from its start, yaw {r['cube_yaw_deg']:+.0f} deg{start}; "
            f"{'grasped' if r['grasped'] else 'not grasped'}, {'put in the basin' if r['in_basin'] else 'not in the basin'}, "
            f"{'basin lifted' if r['basin_lifted'] else 'basin not lifted'}; ")
    if r["finished"]:
        return text + "finished the Reference"
    return text + f"ended by {r['termination_reason']} at frame {r['terminated_at']}"


def in_basin(above, distance):
    """The cube's centre above the basin's bottom and within its bottom radius of the basin's axis."""
    from bimanual_dg5fs import scene

    return bool(above > 0.0 and distance < scene.BASIN_BOTTOM_RADIUS)


def cube_scores(env, cube):
    """The cube beside the basin, from its per-step metrics (scored before any reset): its error
    against its track, where it ends, and where it is when the simulated basin is highest."""
    error = np.array(cube["error"])
    lift = int(np.argmax(cube["basin_height"]))
    return {
        "cube_mean_m": float(error.mean()), "cube_max_m": float(error.max()),
        "cube_angle_mean_rad": float(np.mean(cube["angle"])),
        "cube_lift_m": float(max(cube["height"]) - env.reference.cube_pose[0, 2].item()),
        "reference_cube_lift_m": float((env.reference.cube_pose[:, 2].max() - env.reference.cube_pose[0, 2]).item()),
        "cube_final_height_m": cube["height"][-1],
        "cube_final_basin_distance_m": cube["distance"][-1],
        "cube_final_above_basin_m": cube["above"][-1],
        "cube_final_in_basin": in_basin(cube["above"][-1], cube["distance"][-1]),
        "basin_lift_height_m": cube["basin_height"][lift],
        "cube_height_at_lift_m": cube["height"][lift],
        "cube_basin_distance_at_lift_m": cube["distance"][lift],
        # In the basin when the basin is highest, and that at least LIFTED_M above its start.
        "cube_lifted_in_basin": bool(in_basin(cube["above"][lift], cube["distance"][lift]) and
                                     cube["basin_height"][lift] - env.reference.object_pose[0, 2].item() >= LIFTED_M),
    }


def report(result, last_index):
    if result["terminated_at"] is not None:
        print(f"early termination at frame {result['terminated_at']} of {last_index} ({result['termination_reason']})")
    print(f"frames tracked: {result['frames_tracked']} / {result['frames_to_track']}")
    print(f"Hand-base position error: mean {100 * result['palm_mean_m']:.2f} cm, "
          f"max {100 * result['palm_max_m']:.2f} cm")
    print(f"hand joint RMS error:     mean {result['hand_rms_mean_rad']:.3f} rad, "
          f"max {result['hand_rms_max_rad']:.3f} rad")
    print(f"fingertip error:          mean {100 * result['fingertip_mean_m']:.2f} cm, "
          f"max {100 * result['fingertip_max_m']:.2f} cm")
    if "object_mean_m" in result:
        print(f"Object position error:    mean {100 * result['object_mean_m']:.2f} cm, "
              f"max {100 * result['object_max_m']:.2f} cm; lifted {100 * result['object_lift_m']:.1f} cm "
              f"(Reference {100 * result['reference_lift_m']:.1f} cm)")
    if "cube_mean_m" in result:
        print(f"cube position error:      mean {100 * result['cube_mean_m']:.2f} cm, "
              f"max {100 * result['cube_max_m']:.2f} cm, angle mean {np.degrees(result['cube_angle_mean_rad']):.1f} deg; "
              f"lifted {100 * result['cube_lift_m']:.1f} cm (Reference {100 * result['reference_cube_lift_m']:.1f} cm)")
        print(f"cube at the end:          height {100 * result['cube_final_height_m']:.1f} cm, "
              f"{100 * result['cube_final_basin_distance_m']:.1f} cm from the basin's axis, "
              f"{100 * result['cube_final_above_basin_m']:.1f} cm above its bottom: "
              f"{'in' if result['cube_final_in_basin'] else 'NOT in'} the basin")
        print(f"cube at the basin's lift: basin at {100 * result['basin_lift_height_m']:.1f} cm, cube at "
              f"{100 * result['cube_height_at_lift_m']:.1f} cm, {100 * result['cube_basin_distance_at_lift_m']:.1f} cm "
              f"from its axis: {'lifted in' if result['cube_lifted_in_basin'] else 'NOT lifted in'} the basin")
    if "object_joint_error_mean_rad" in result:
        deg = np.degrees
        print(f"Object joint error:       mean {deg(result['object_joint_error_mean_rad']):.1f} deg, "
              f"max {deg(result['object_joint_error_max_rad']):.1f} deg; final {deg(result['object_joint_final_rad']):.1f} "
              f"deg (Reference {deg(result['reference_joint_final_rad']):.1f}), widest "
              f"{deg(result['object_joint_max_rad']):.1f} deg (Reference {deg(result['reference_joint_max_rad']):.1f})")
    smooth = result.get("smoothness", {})
    if smooth.get("joints") and smooth.get("reference"):
        j, t, r = smooth["joints"], smooth["targets"], smooth["reference"]
        print(f"arm acceleration RMS:     joints {j['arm_acc_rms']:.2f}, targets {t['arm_acc_rms']:.2f}, "
              f"Reference {r['arm_acc_rms']:.2f} rad/s^2")
        print(f"arm power > {HIGH_FREQUENCY_HZ:.0f} Hz:        joints {j['arm_hf']:.1%}, targets {t['arm_hf']:.1%}, "
              f"Reference {r['arm_hf']:.1%}")
        print(f"hand acceleration RMS:    joints {j['hand_acc_rms']:.2f}, targets {t['hand_acc_rms']:.2f}, "
              f"Reference {r['hand_acc_rms']:.2f} rad/s^2")
        print(f"hand power > {HIGH_FREQUENCY_HZ:.0f} Hz:       joints {j['hand_hf']:.1%}, targets {t['hand_hf']:.1%}, "
              f"Reference {r['hand_hf']:.1%}")
    if "recovery" in result:
        print(recovery_line(result["recovery"]))
    if "rewind" in result:
        print(rewind_line(result["rewind"]))
    if "restart" in result:
        print(restart_line(result["restart"]))
    print("SUCCESS" if result["success"] else "not yet")


def basin_tilt(env, frame):
    """The angle [rad] between env 0's Object up axis and the Reference's at ``frame`` (the tilt
    the Recovery's resume test reads)."""
    from bimanual_training.rotations import normalize_canonical_quaternion, quat_rotate

    _, quat = env.object_pose()
    index = torch.tensor([frame], device=quat.device)
    reference = env.ref("object_pose", index, env_ids=index.new_zeros(1))[0, 3:7]
    up = torch.tensor([0.0, 0.0, 1.0], device=quat.device)
    cos = (quat_rotate(quat[0], up) * quat_rotate(normalize_canonical_quaternion(reference), up)).sum()
    return float(torch.acos(cos.clamp(-1.0, 1.0)))


def recovery_line(recovery):
    """One line on what followed a Forced release (rollout()'s ``result["recovery"]``)."""
    r = recovery
    if r["release_frame"] is None:
        text = "no Forced release"
    else:
        text = f"Forced release of the {r['release_hand']} Hand at frame {r['release_frame']}"
        if r.get("rim_clearance_at_release_m") is not None:
            text += f" (the basin's rim {100 * r['rim_clearance_at_release_m']:.1f} cm above the Table)"
        if r.get("release_end_distance_m") is not None:
            text += f" (its Grip point {100 * r['release_end_distance_m']:.1f} cm away at the end"
            if r.get("release_end_tilt_rad") is not None:
                text += f", the basin tilted {np.degrees(r['release_end_tilt_rad']):.0f} deg"
            text += ")"
    if r["lost_hand"] is None:
        text += ": no Hand loss"
    else:
        text += (f": {r['lost_hand']} Hand lost at frame {r['lost_at_frame']}, Re-entry frame {r['reentry_frame']}, "
                 f"{'regrasped' if r['regrasped'] else 'not regrasped'}, "
                 + (f"resumed at frame {r['resumed_at_frame']}" if r["resumed_at_frame"] is not None else "not resumed")
                 + f" after {r['recovery_steps']} steps")
        if r.get("rim_clearance_min_in_recovery_m") is not None:
            text += f", the rim at least {100 * r['rim_clearance_min_in_recovery_m']:.1f} cm above the Table"
    end = ("finished the Reference" if r["finished"] else
           f"early termination ({r['termination_reason']})" if r.get("termination_reason") else "reached the end")
    return f"recovery: {text}; {end}"


def rewind_line(rewind):
    """One line on what followed a cube removal (rollout()'s ``result["rewind"]``)."""
    r = rewind
    if r.get("mode") == "reverse":
        return reverse_line(r)
    if r["removal_frame"] is None:
        text = "no cube removal"
    else:
        text = f"cube out at frame {r['removal_frame']}"
    if r["setdown_entered"]:
        rest = ", ".join(f"{100 * v:.1f}" for v in r["cube_rest_position_m"])
        text += (f", at rest at ({rest}) cm; Set-down {r['setdown_time_s']:.2f} s, "
                 + (f"exit reached at step {r['exit_at_step']}" if r["exit_reached"] else "exit not reached"))
    elif r["removal_frame"] is not None:
        text += ", no Set-down"
    end = ("finished the Reference" if r["finished"] else
           f"early termination ({r['termination_reason']})" if r.get("termination_reason") else "reached the end")
    return f"rewind: {text}; {end}"


def reverse_line(r):
    """rewind_line in rewind_mode "reverse": the Reversal and the Return home."""
    text = "no cube removal" if r["removal_frame"] is None else f"cube out at frame {r['removal_frame']}"
    if r["reversal_start_frame"] is not None:
        rest = ", ".join(f"{100 * v:.1f}" for v in r["cube_rest_position_m"])
        text += (f", at rest at ({rest}) cm; Reversal from frame {r['reversal_start_frame']} to "
                 f"{r['reversal_stop_frame']}: {r['reversal_time_s']:.2f} s, {r['reversed_frames']} frames back, "
                 + ("stop reached" if r["reversal_done"] else "stop not reached"))
        if r["reversal_done"]:
            text += (f"; Return home {r['home_time_s']:.2f} s, "
                     + (f"exit reached at step {r['exit_at_step']}" if r["exit_reached"] else "exit not reached"))
            if r.get("exit_palm_cm") is not None:
                text += f" (palm {r['exit_palm_cm']:.1f} cm off, {r['exit_speed_m_s']:.2f} m/s)"
    elif r["removal_frame"] is not None:
        text += ", no Reversal"
    end = ("finished the Reference" if r["finished"] else
           f"early termination ({r['termination_reason']})" if r.get("termination_reason") else "reached the end")
    return f"rewind (reverse): {text}; {end}"


def ending(extras):
    """Why the episode of env 0 ended early this step: palm, hand joint, object (held Grip point in a
    Recovery), hand_lost, recovery timeout, table (recovery_table_clearance_m) or non-finite, joined
    when several."""
    reasons = []
    recovery = extras.get("recovery")
    rewind = extras.get("rewind")
    for name, ended in extras.get("terminations", {}).items():
        if not bool(ended[0]):
            continue
        if name == "stage" and rewind is not None:
            reasons += [label for key, label in (("cube_lost", "cube_lost"), ("setdown_timeout", "setdown_timeout"),
                                                 ("home_timeout", "home_timeout"))
                        if key in rewind and bool(rewind[key][0])]
        elif name == "stage" and recovery is not None:
            reasons += [label for key, label in (("hand_lost", "hand_lost"), ("recovery_timeout", "recovery timeout"),
                                                 ("table", "table")) if bool(recovery.get(key, [False])[0])]
        elif name == "object" and recovery is not None and bool(recovery["in_recovery"][0]):
            reasons.append("held Grip point")
        else:
            reasons.append(name.replace("_", " "))
    return ", ".join(reasons) or None


def forced_release_settings(spec):
    """``FRAME[:HAND]`` -> the environment settings of an evaluation Forced release."""
    frame, _, hand = spec.partition(":")
    if hand and hand not in ("left", "right"):
        raise SystemExit(f"--forced-release {spec}: the Hand is left or right")
    return {"recovery_enabled": True, "recovery_recover_any_loss": True, "recovery_forced_release_frame": int(frame),
            "recovery_forced_release_hand": hand or None}


def cube_removal_settings(frame):
    """The environment settings of an evaluation cube removal at Reference frame ``frame``."""
    return {"rewind_enabled": True, "rewind_any_removal": True, "rewind_removal_frame": int(frame)}


def restart_start_settings():
    """The environment settings of an evaluation in which every episode begins with a Restart initialization."""
    return {"rewind_enabled": True, "rewind_restart_start": True}


def grip_detector(env):
    """What measures the Hands' grip on the basin (grip_distance): the environment's grasp recovery, or
    a stand-alone one when the policy was trained without it (only its Reference windows are used)."""
    if getattr(env, "recovery", None) is not None:
        return env.recovery
    if getattr(env, "_task_grip_detector", None) is None:
        from bimanual_training.recovery import GraspRecovery

        env._task_grip_detector = GraspRecovery(env)
    return env._task_grip_detector


def task_release_hand(spec):
    """``--forced-release`` in task mode: ``left``, ``right``, ``random`` or ``FRAME[:HAND]`` (the frame is
    not used: the release follows the basin's state) -> "left", "right" or None (random)."""
    frame, _, hand = spec.partition(":")
    if not hand and frame in ("left", "right", "random"):
        hand = frame
    if hand and hand not in ("left", "right", "random"):
        raise SystemExit(f"--forced-release {spec}: the Hand is left, right or random")
    return None if hand in ("", "random") else hand


def task_rollout(env, policy, start, release=False, release_hand=None, wall_step=None, band=None,
                 release_lift_m=None, release_hold_s=None):
    """One deterministic Task evaluation rollout of a 1-env basin environment from Reference frame ``start``
    (bimanual_training/task_evaluation.py): the environment's own terminations off, the physical ones and
    the time budget applied here; with ``release`` a Forced release of ``release_hand`` (None: random)
    when the basin has been ``release_lift_m`` up for ``release_hold_s`` (None: task_evaluation's
    RELEASE_HEIGHT_M, RELEASE_HOLD_S), or at episode step ``wall_step``. Returns the scores and a
    trace for the video (as rollout())."""
    import math

    from tensordict import TensorDict

    from bimanual_dg5fs import scene
    from bimanual_training import limbs
    from bimanual_training import task_evaluation as te
    from bimanual_training.rotations import normalize_canonical_quaternion, quat_rotate

    if getattr(env.cfg, "object", None) != "basin":
        raise SystemExit("Task evaluation is defined for the basin (--set object=basin)")
    if release and getattr(env, "recovery", None) is None:
        raise SystemExit("a Forced release needs grasp recovery (recovery_enabled)")
    reference, device, dt = env.reference, env.device, env.step_dt
    span = reference.last_index - int(start)
    budget = te.budget_steps(span)
    env.cfg.task_episode_steps = budget
    env.cfg.rsi_start_index = int(start)
    observations, _ = env.reset()
    if policy is not None:
        policy.reset()
    up = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    rest = reference.object_pose[0]
    rest_z = float(rest[2])
    rest_up = quat_rotate(normalize_canonical_quaternion(rest[3:7]).unsqueeze(0), up)[0].cpu().numpy()
    env0 = torch.zeros(1, dtype=torch.long, device=device)
    last = torch.tensor([reference.last_index], device=device)
    final_position = env.ref("object_pose", last, env_ids=env0)[0, :3].cpu().numpy()
    detector = grip_detector(env)
    release_lift_m = te.RELEASE_HEIGHT_M if release_lift_m is None else release_lift_m
    release_hold_s = te.RELEASE_HOLD_S if release_hold_s is None else release_hold_s
    nominal, recovered = te.TaskMonitor(dt), None
    trigger = te.ReleaseTrigger(dt, hold_s=release_hold_s, height_m=release_lift_m)
    has_recovery = getattr(env, "recovery", None) is not None
    release_step = release_end_step = released_hand = None
    was_releasing = False
    heights, palms, palm_error, hand_error, grip, q, targets, index, steps = [], [], [], [], [], [], [], [], []
    object_pose, reference_q, reference_object = [], [], []
    lost_trace, limb_index, grip_points, recovering, releasing = [], [], [], [], []
    lost_hand = resumed_at = None
    terminated_at = reason = None
    step = 0
    with torch.no_grad():
        while True:
            actions = env.reference_actions() if policy is None else policy(TensorDict(observations,
                                                                                         batch_size=[env.num_envs]))
            observations, _, early, timeout, extras = env.step(actions)
            step += 1
            if bool(early[0]):
                terminated_at, reason = step, "non-finite"
                break
            if bool(timeout[0]):
                break                               # the budget: this step's state is already reset
            position, quat = env.object_pose()
            basin_up = quat_rotate(quat, up)[0].cpu().numpy()
            position = position[0].cpu().numpy()
            speed = float(env.object_linear_velocity()[0].norm())
            palm_position, palm_quat = env.palm_pose()
            distance = detector.grip_distance(palm_position, palm_quat, env.grip_points())[0].cpu().numpy()
            height = float(position[2] - rest_z)
            grasped = bool((distance < te.GRASP_M).all())
            to_final = float(np.linalg.norm(position - final_position))
            nominal.update(height, grasped, to_final, speed)
            if recovered is not None:
                recovered.update(height, grasped, to_final, speed)
            metrics = extras["metrics"]
            heights.append(height)
            palms.append(palm_position[0].cpu().numpy().reshape(-1))
            palm_error.append(float(metrics["palm_position_error_m"][0]))
            hand_error.append(float(metrics["hand_rms_error_rad"][0]))
            grip.append(distance)
            q.append(env.q[0].cpu().numpy())
            targets.append(env.applied_targets[0].cpu().numpy())
            frame = env.reference_index[:1]
            index.append(int(frame[0]))
            steps.append(step)
            object_pose.append(np.concatenate((position, quat[0].cpu().numpy())))
            reference_q.append(env.ref("q", frame, env_ids=env0)[0].cpu().numpy())
            reference_object.append(env.ref("object_pose", frame, env_ids=env0)[0].cpu().numpy())
            if has_recovery:
                state = {key: value[0] for key, value in extras["recovery"].items()}
                lost_trace.append(state["lost"].cpu().numpy())
                limb_index.append(state["limb_index"].cpu().numpy())
                grip_points.append(state["grip_points"].cpu().numpy())
                recovering.append(bool(state["in_recovery"]))
                releasing.append(bool(state["releasing"]))
                if bool(state["in_recovery"]) and lost_hand is None:
                    lost_hand = limbs.SIDES[int(state["lost"].long().argmax())]
                if bool(state["resumed"]) and resumed_at is None:
                    resumed_at = int(frame[0])
                if was_releasing and not bool(state["releasing"]) and release_end_step is None:
                    # The release is over: from here the recovery has to regrasp, lift and set down.
                    release_end_step = step
                    recovered = te.TaskMonitor(dt, hold_s=te.RECOVERY_HOLD_S)
                    recovered.update(height, grasped, to_final, speed)
                was_releasing = bool(state["releasing"])
            reason = te.physical_termination(position, basin_up, rest_up, scene.TABLE_CENTER_XY, scene.TABLE_SIZE,
                                             scene.TABLE_TOP_Z)
            if reason is not None:
                terminated_at = step
                break
            if release and release_step is None:
                fire = step == wall_step if wall_step is not None else trigger.update(height)
                if fire:
                    released_hand = release_hand or limbs.SIDES[int(torch.randint(0, 2, (1,)))]
                    env.recovery.force_release(env0, limbs.SIDES.index(released_hand))
                    release_step = step
            if (nominal.success and step >= span
                    and (release_step is None or (recovered is not None and recovered.success))):
                break
    env.cfg.task_episode_steps = None
    heights = np.array(heights)
    nominal_out = nominal.as_dict(dt)
    # Timing next to the Reference's over the same frames (start + 1 on), as steps since the start.
    reference_heights = (reference.object_pose[int(start) + 1:, 2] - rest_z).cpu().numpy()
    reference_timing = te.timing(reference_heights)
    policy_timing = te.timing(heights, until=nominal.set_down_step)
    timing = {}
    for key in ("lift_off", "peak", "down"):
        mine, theirs = policy_timing[key], reference_timing[key]
        timing[f"{key}_s"] = None if mine is None else (mine + 1) * dt
        timing[f"reference_{key}_frame"] = None if theirs is None else int(start) + 1 + theirs
        timing[f"{key}_ratio"] = None if mine is None or theirs is None else (mine + 1) / (theirs + 1)
    frames = torch.arange(int(start) + 1, reference.last_index + 1, device=device)
    reference_palms = env.ref("palm_position", frames, env_ids=torch.zeros_like(frames)).cpu().numpy()   # (M, 2, 3)
    reference_hand = env.ref("q", frames, env_ids=torch.zeros_like(frames))[..., limbs.NUM_ARM:].cpu().numpy()
    dtw_mean, dtw_length, palm_warped, hand_warped = float("nan"), 0, float("nan"), float("nan")
    if palms:
        dtw_mean, dtw_length, _, path = te.dtw(np.array(palms), reference_palms.reshape(len(frames), -1), band=band,
                                               return_path=True)
        # Along the palms' warping path: the imitation without the pace.
        palm_warped, hand_warped = te.path_errors(np.array(palms).reshape(-1, 2, 3), np.array(q)[..., limbs.NUM_ARM:],
                                                  reference_palms, reference_hand, path)
    result = {
        "task": True, "start": int(start), "budget_steps": budget, "steps": step, "step_dt": float(dt),
        "terminated_at": terminated_at, "termination_reason": reason,
        "success": nominal.success, "nominal": nominal_out,
        "max_height_m": float(heights.max()) if len(heights) else 0.0,
        "timing": timing,
        "dtw_palm_m": dtw_mean, "dtw_path_length": dtw_length, "dtw_band": band,
        "palm_warped_m": palm_warped, "hand_rms_warped_rad": hand_warped,
        # Frame-aligned against the Reference frame the environment's Phase points at: information only.
        "palm_mean_m": float(np.mean(palm_error)) if palm_error else float("nan"),
        "hand_rms_mean_rad": float(np.mean(hand_error)) if hand_error else float("nan"),
        "grip_distance_max_m": [float(v) for v in np.max(grip, axis=0)] if grip else None,
    }
    if release:
        result["release"] = {
            "trigger": f"step {wall_step}" if wall_step is not None else
                       f"basin {100 * release_lift_m:.0f} cm up for {release_hold_s:.2f} s",
            "hand": released_hand, "release_step": release_step, "release_end_step": release_end_step,
            "frame": None if release_step is None else index[release_step - 1],
            "recovery": (recovered.as_dict(dt, offset=release_end_step - 1) if recovered is not None
                         else {"grasp_step": None, "lift_step": None, "lifted_step": None, "set_down_step": None,
                               "success": False}),
        }
        result["recovery_success"] = bool(recovered is not None and recovered.success)
        if release_end_step is not None:
            # What the basin did after the release: its highest point and its longest stay LIFT_M up, from the
            # release's end and from the regrasp (the recovery needs RECOVERY_HOLD_S of it after the regrasp).
            after = heights[release_end_step - 1:]
            regrasp = recovered.grasp_step
            result["release"].update(
                max_height_after_m=float(after.max()),
                lifted_after_release_s=te.longest_run(after, te.LIFT_M) * dt,
                lifted_after_regrasp_s=None if regrasp is None else te.longest_run(after[regrasp:], te.LIFT_M) * dt)
    if has_recovery:
        result["recovery"] = {"lost_hand": lost_hand, "resumed_at_frame": resumed_at}
    result["smoothness"] = {"joints": smoothness(np.array(q), dt), "targets": smoothness(np.array(targets), dt),
                            "reference": smoothness(np.array(reference_q), dt)}
    trace = {"q": np.array(q), "reference_index": np.array(index), "palm_m": np.array(palm_error),
             "hand_rad": np.array(hand_error), "step": np.array(steps), "step_dt": float(dt),
             "object_pose": np.array(object_pose), "reference_q": np.array(reference_q),
             "reference_object": np.array(reference_object)}
    if has_recovery:
        trace.update({"lost": np.array(lost_trace), "limb_index": np.array(limb_index),
                      "grip_points": np.array(grip_points), "in_recovery": np.array(recovering),
                      "releasing": np.array(releasing)})
    return result, trace


def task_line(result):
    """One line on a Task evaluation rollout (task_rollout()'s result)."""
    from bimanual_training.task_evaluation import LIFT_M

    r, n, t = result, result["nominal"], result["timing"]

    def at(key):
        value = n.get(f"{key}_time_s")
        return "-" if value is None else f"{value:.1f} s"

    text = (f"{'SUCCESS' if r['success'] else 'failed'}: grasp {at('grasp')}, lifted from {at('lift')}, set down "
            f"{at('set_down')}; peak {100 * r['max_height_m']:.1f} cm")
    if t.get("lift_off_s") is not None:
        text += f"; lift-off {t['lift_off_s']:.1f} s"
        if t.get("lift_off_ratio") is not None:
            text += f" (x{t['lift_off_ratio']:.2f} the Reference)"
    if t.get("down_s") is not None:
        text += f", down {t['down_s']:.1f} s"
        if t.get("down_ratio") is not None:
            text += f" (x{t['down_ratio']:.2f})"
    text += f"; DTW palms {100 * r['dtw_palm_m']:.1f} cm"
    if r.get("release"):
        rel = r["release"]
        if rel["release_step"] is None:
            text += "; no Forced release (the basin never rose enough)"
        else:
            rec = rel["recovery"]
            text += (f"; Forced release of the {rel['hand']} Hand at step {rel['release_step']} (frame {rel['frame']}): "
                     f"{'RECOVERED' if r['recovery_success'] else 'not recovered'} (regrasp step "
                     f"{rec['grasp_step']}, re-lift {rec['lift_step']}, set down {rec['set_down_step']}")
            if rel.get("max_height_after_m") is not None:
                after = rel["lifted_after_regrasp_s"]
                text += (f"; after it peak {100 * rel['max_height_after_m']:.1f} cm, "
                         f"{100 * LIFT_M:.0f} cm up for {rel['lifted_after_release_s']:.2f} s"
                         + ("" if after is None else f" ({after:.2f} s after the regrasp)"))
            text += ")"
    if r["terminated_at"] is not None:
        text += f"; ended at step {r['terminated_at']} ({r['termination_reason']})"
    else:
        text += f"; {r['steps']} of {r['budget_steps']} steps"
    return text


def report_task(result):
    print(f"Task evaluation from frame {result['start']}, budget {result['budget_steps']} steps "
          f"({result['budget_steps'] * result['step_dt']:.1f} s)")
    print(task_line(result))
    t = result["timing"]
    print("Reference timing: lift-off frame {}, peak {}, down {}".format(
        t["reference_lift_off_frame"], t["reference_peak_frame"], t["reference_down_frame"]))
    print(f"along the palms' DTW path: palm {100 * result['palm_warped_m']:.2f} cm, hand RMS "
          f"{result['hand_rms_warped_rad']:.3f} rad (means)")
    print(f"info (frame-aligned): palm {100 * result['palm_mean_m']:.2f} cm, hand RMS "
          f"{result['hand_rms_mean_rad']:.3f} rad (means)")
    smooth = result.get("smoothness", {})
    if smooth.get("targets") and smooth.get("reference"):
        tg, rf = smooth["targets"], smooth["reference"]
        print(f"target acceleration RMS: arm {tg['arm_acc_rms']:.2f} (Reference {rf['arm_acc_rms']:.2f}), "
              f"hand {tg['hand_acc_rms']:.2f} (Reference {rf['hand_acc_rms']:.2f}) rad/s^2")
    print("SUCCESS" if result["success"] else "not yet")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_env_arguments(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--replay", action="store_true", help="feed-forward actions from the Reference")
    parser.add_argument("--start", type=int, default=0, help="Reference frame to start from")
    parser.add_argument("--video", default=None, help="write the rollout next to the Reference as an .mp4")
    parser.add_argument("--policy-video", default=None,
                        help="write the rollout alone as a 1920x1080 .mp4: no captions, no Reference")
    parser.add_argument("--json", default=None, help="write the scores to this file")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override an environment setting as train.py does, e.g. --set object=basin (repeatable)")
    parser.add_argument("--forced-release", default=None, metavar="FRAME[:HAND]",
                        help="grasp recovery: open the left or right (default random) Hand at this frame and "
                             "report the Recovery (needs a checkpoint with recovery observations)")
    parser.add_argument("--cube-removal", type=int, default=None, metavar="FRAME",
                        help="Step rewind (basin_cube): teleport the cube onto the Table at this frame and report "
                             "the Set-down (rewind_mode reverse: the Reversal and the Return home) and the rewind "
                             "(needs a checkpoint with the rewind bits)")
    parser.add_argument("--restart-start", action="store_true",
                        help="Restart initialization (basin_cube): begin at frame 0 as a Step rewind's exit leaves an "
                             "episode, the cube displaced on the Table (needs a checkpoint with the rewind bits)")
    parser.add_argument("--run-settings", action="store_true",
                        help="build the environment from the checkpoint's run (its config.json: stage, Reference, "
                             "settings; --set still overrides); automatic for a distilled Student")
    task = parser.add_argument_group("Task evaluation (bimanual_training/task_evaluation.py)")
    task.add_argument("--task", action="store_true",
                      help="judge the basin's grasp, lift and set-down within 1.5x the Reference's length, with "
                           "physical terminations only; with --forced-release HAND (left, right, random) the release "
                           "is triggered by the basin's state (8 cm up for 0.3 s) and the recovery is judged too")
    task.add_argument("--release-wall-step", type=int, default=None, metavar="N",
                      help="--task --forced-release: release at episode step N instead of by the basin's state")
    task.add_argument("--release-lift-m", type=float, default=None,
                      help="--task --forced-release: the basin this far above its rest triggers the release (0.08)")
    task.add_argument("--release-hold-s", type=float, default=None,
                      help="--task --forced-release: ... for this long (0.3 s)")
    task.add_argument("--dtw-band", type=int, default=None, metavar="STEPS",
                      help="--task: Sakoe-Chiba band of the palm DTW (default none)")
    args = parser.parse_args()
    args.num_envs = 1

    settings = {}
    if args.checkpoint and (args.run_settings or is_distilled(args.checkpoint)):
        config = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "config.json")
        if not os.path.isfile(config):
            raise SystemExit(f"no {config}: pass the environment with --stage, --reference and --set")
        args.stage, settings = run_env_settings(json.load(open(config))["env"])
        reference = settings.pop("reference", None)
        if args.reference is None:
            args.reference = reference
        print(f"environment of the run {os.path.dirname(config)}: stage {args.stage}, Reference {args.reference}",
              flush=True)
    settings.update(parse_settings(args.set))
    if args.task:
        if settings.get("recovery_enabled") or args.forced_release:
            # Any Hand loss enters a Recovery, as in the evaluation of grasp recovery.
            settings.update(recovery_enabled=True, recovery_recover_any_loss=True)
    elif args.forced_release:
        settings.update(forced_release_settings(args.forced_release))
    if args.cube_removal is not None:
        settings.update(cube_removal_settings(args.cube_removal))
    if args.restart_start:
        if args.start != 0 or args.task:
            raise SystemExit("--restart-start begins at frame 0 (no --start) and is not a --task rollout")
        settings.update(restart_start_settings())
    env, stack = make_env(args, **settings, rsi_start_index=args.start)
    try:
        policy = None if args.replay else load_policy(env, args.checkpoint, args.device)
        if args.task:
            release = args.forced_release is not None
            result, trace = task_rollout(env, policy, args.start, release=release,
                                         release_hand=task_release_hand(args.forced_release) if release else None,
                                         wall_step=args.release_wall_step, band=args.dtw_band,
                                         release_lift_m=args.release_lift_m, release_hold_s=args.release_hold_s)
            result["checkpoint"] = "replay" if args.replay else args.checkpoint
            report_task(result)
        else:
            result, trace = rollout(env, policy, args.start)
            result["checkpoint"] = "replay" if args.replay else args.checkpoint
            report(result, env.reference.last_index)
        if args.json:
            with open(args.json, "w") as f:
                json.dump(result, f, indent=2)
        if args.video:
            from bimanual_training.video import drawn_object, write_rollout_video

            label = "feed-forward replay" if args.replay else os.path.basename(args.checkpoint)
            write_rollout_video(args.video, trace, env.reference, label, result,
                                object_name=drawn_object(env.cfg))
            print(f"video: {args.video}")
        if args.policy_video:
            from bimanual_training.video import drawn_object, write_policy_video

            write_policy_video(args.policy_video, trace, object_name=drawn_object(env.cfg))
            print(f"policy video: {args.policy_video}")
    finally:
        env.close()
        stack.close()


if __name__ == "__main__":
    main()
