#!/usr/bin/env python3
"""Evaluates a run's checkpoint from several start frames, with videos.

For each run directory: its newest checkpoint (or --checkpoint NAME), --repeats
deterministic rollouts per start frame (scripts/evaluate.py's rollout), a video
of the one with the median palm error next to the Reference, and a summary, all
in <run dir>/eval/<checkpoint stem>/:

    start_<N>.json, start_<N>.mp4, summary.md

Repeats, because the GPU physics is not bit-reproducible and a closed-loop
rollout amplifies that: the same checkpoint from frame 0 measured 2.01 and
2.69 cm mean palm error in two runs of the same command.

    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python training/scripts/evaluate_run.py \
        training/logs/motion_imitation/<run> [<run> ...] [--starts 0 300 500 700] [--checkpoint model_5999.pt]

The environment is built once and reused for every run and start frame.

Grasp recovery: a run trained with recovery_enabled is evaluated with its recovery settings
and any Hand loss entering a Recovery (recover_any_loss). --forced-release FRAME [FRAME ...]
adds, for each frame and each Hand, --repeats rollouts that start --release-lead frames
before it and open that Hand there (scripts/evaluate.py --forced-release), with a short
table of what followed in <run dir>/eval/<checkpoint stem>/forced_release.md (and .json,
and a video per frame and Hand unless --no-video). It forces recovery_enabled on, so a
checkpoint expanded with scripts/expand_checkpoint.py --recovery can be swept zero-shot.
--set KEY=VALUE (repeatable) overrides an environment setting over the run's (e.g. --set
recovery_release_steps=30); --tag NAME writes the sweep to <run dir>/eval/<checkpoint stem>/forced_<NAME>/
instead, so sweeps with different settings stay apart.

Step rewind (basin_cube): a run trained with rewind_enabled is evaluated with its rewind settings
and any cube out allowed to rewind (rewind_any_removal). --cube-removal FRAME [FRAME ...] adds, for
each frame, --repeats rollouts that start --release-lead frames before it and teleport the cube onto
the Table there (scripts/evaluate.py --cube-removal), with a short table of what followed in
<run dir>/eval/<checkpoint stem>/cube_removal.md (and .json, and a video per frame unless
--no-video); --cube-removal-only skips the --starts rollouts. It forces rewind_enabled on, so a
checkpoint expanded with scripts/expand_checkpoint.py --rewind can be swept zero-shot. A run trained
with rewind_mode "reverse" (or --set rewind_mode=reverse) gets the Reversal's and the Return home's
columns instead of the Set-down's.

Restart initialization (basin_cube; scripts/evaluate.py --restart-start): --restart-start adds --repeats
rollouts each begun with a Restart initialization (frame 0, the cube displaced on the Table, the Reference
re-anchored to it as after an exit), with a table of each one (the cube's offset and yaw, grasped, put in
the basin, basin lifted, finished, the termination's reason and frame) in
<run dir>/eval/<checkpoint stem>/restart_start.md (and .json, and restart_start.mp4 of the first unless
--no-video; restart_<TAG>/ with --tag); --restart-start-only skips the --starts rollouts. It forces
rewind_enabled on.

Task evaluation (the basin; scripts/evaluate.py --task, bimanual_training/task_evaluation.py): --task
replaces the tracking rollouts by --repeats Task evaluation rollouts per start frame (default 0) and,
with --task-release HAND [HAND ...] (left, right, random), --repeats more per Hand with a Forced
release triggered by the basin's state (or at --release-wall-step); the table goes to
<run dir>/eval/<checkpoint stem>/task.md (and task.json; task_<TAG> with --tag), a video per row
unless --no-video. A distilled Student's run is evaluated with its Student observations.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")       # before anything imports mujoco

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_policy, recovery_line, restart_line, rewind_line, rollout, task_line, task_rollout  # noqa: E402

from bimanual_training.launch import add_env_arguments, make_env, parse_settings  # noqa: E402


def short_name(run):
    """The run name without its launch timestamp (the video caption has little room);
    a pulled run keeps its host: TARS_2026-10-12_15-24-54_m1_adaptive -> TARS m1_adaptive."""
    return re.sub(r"^(?:([A-Z]+)_)?\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_",
                  lambda m: f"{m.group(1)} " if m.group(1) else "", run)


def run_reference(run_dir):
    config = run_dir / "config.json"
    if config.is_file():
        return json.loads(config.read_text())["env"].get("reference", "lift_cube")
    return "lift_cube"


def spread_placements(env, count):
    """Bank entry 0 (the Demonstration's placement) and ``count`` entries spread over the
    bank by farthest-point sampling (x, y in metres, yaw through a 0.1 m lever arm)."""
    import torch

    from bimanual_training.placement import NEAREST_YAW_LEVER_ARM_M, fold_yaw

    points = torch.cat((env.bank_translation[:, :2],
                        (NEAREST_YAW_LEVER_ARM_M * fold_yaw(env.bank_yaw)).unsqueeze(1)), dim=1)
    chosen = [0]
    distance = (points - points[0]).norm(dim=1)
    for _ in range(min(count, len(points) - 1)):
        index = int(distance.argmax())
        chosen.append(index)
        distance = torch.minimum(distance, (points - points[index]).norm(dim=1))
    return chosen


def placement_label(env, index):
    import math

    t, y = env.bank_translation[index], float(env.bank_yaw[index])
    return f"x {100 * float(t[0]):+.1f} cm, y {100 * float(t[1]):+.1f} cm, yaw {math.degrees(y):+.1f}°"


# The early-termination settings a run was trained with: the evaluation ends an episode
# where training would have, not on the cfg defaults (a run trained with a 20 cm palm
# threshold would otherwise be cut at 8 cm).
TERMINATION_SETTINGS = ("palm_keypoint_threshold_m", "hand_position_threshold_rad", "grace_steps",
                        "object_position_threshold_m", "cube_position_threshold_m", "object_joint_threshold_rad")


def run_terminations(run_dir):
    """``{setting: value}`` of TERMINATION_SETTINGS in the run's config.json (empty for older runs)."""
    config = run_dir / "config.json"
    env = json.loads(config.read_text())["env"] if config.is_file() else {}
    return {key: env[key] for key in TERMINATION_SETTINGS if key in env}


def run_recovery(run_dir):
    """``{setting: value}`` of the run's grasp recovery settings (recovery_*; empty when it trained
    without), with any Hand loss entering a Recovery as evaluation wants and no Forced release of its own."""
    config = run_dir / "config.json"
    env = json.loads(config.read_text())["env"] if config.is_file() else {}
    if not env.get("recovery_enabled"):
        return {}
    settings = {key: value for key, value in env.items() if key.startswith("recovery_")}
    settings.update(recovery_recover_any_loss=True, recovery_forced_release_frame=None,
                    recovery_forced_release_hand=None)
    return settings


def run_rewind(run_dir):
    """``{setting: value}`` of the run's Step rewind settings (rewind_*; empty when it trained without),
    with any cube out allowed to rewind as evaluation wants and no removal of its own."""
    config = run_dir / "config.json"
    env = json.loads(config.read_text())["env"] if config.is_file() else {}
    if not env.get("rewind_enabled"):
        return {}
    settings = {key: value for key, value in env.items() if key.startswith("rewind_")}
    settings.update(rewind_any_removal=True, rewind_removal_frame=None, rewind_restart_start=False)
    return settings


def run_student(run_dir):
    """``{"student_observations": True}`` for a distilled Student's run (train.py --distill-teacher), else {}."""
    config = run_dir / "config.json"
    env = json.loads(config.read_text())["env"] if config.is_file() else {}
    return {"student_observations": True} if env.get("student_observations") else {}


def run_object(run_dir):
    """The run's Object (stage 2), None when its config predates the choice (the
    environment then takes the Reference's)."""
    config = run_dir / "config.json"
    if config.is_file():
        return json.loads(config.read_text())["env"].get("object")
    return None


def run_stage(run_dir):
    config = run_dir / "config.json"
    if config.is_file():
        return int(json.loads(config.read_text())["env"].get("stage", 1))
    return 1


def newest_checkpoint(run_dir):
    models = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not models:
        raise SystemExit(f"no checkpoint in {run_dir}")
    return models[-1]


def ratio(repeats, key):
    """Median over the repeats of (targets' value) / (Reference's value) for one smoothness key."""
    values = []
    for r in repeats:
        smooth = r.get("smoothness", {})
        target, reference = smooth.get("targets", {}).get(key), smooth.get("reference", {}).get(key)
        if target is not None and reference:
            values.append(target / reference)
    return float(np.median(values)) if values else float("nan")


def aggregate(start, repeats):
    """Median and range over the repeats of one start frame."""
    def stat(key, scale=1.0):
        values = np.array([r[key] for r in repeats]) * scale
        return float(np.median(values)), float(values.min()), float(values.max())

    return {
        "start": start,
        "repeats": len(repeats),
        "successes": sum(r["success"] for r in repeats),
        "terminations": sum(r["terminated_at"] is not None for r in repeats),
        "frames_tracked_min": min(r["frames_tracked"] for r in repeats),
        "frames_to_track": repeats[0]["frames_to_track"],
        "palm_mean_cm": stat("palm_mean_m", 100.0),
        "hand_rms_mean_rad": stat("hand_rms_mean_rad"),
        "fingertip_mean_cm": stat("fingertip_mean_m", 100.0),
        "object_mean_cm": stat("object_mean_m", 100.0) if "object_mean_m" in repeats[0] else None,
        "object_max_cm": stat("object_max_m", 100.0) if "object_mean_m" in repeats[0] else None,
        "object_lift_cm": stat("object_lift_m", 100.0) if "object_mean_m" in repeats[0] else None,
        # An articulated Object (the book's hinge) [deg].
        **({"object_joint_error_mean_deg": stat("object_joint_error_mean_rad", 180.0 / np.pi),
            "object_joint_error_max_deg": stat("object_joint_error_max_rad", 180.0 / np.pi),
            "object_joint_final_deg": stat("object_joint_final_rad", 180.0 / np.pi),
            "reference_joint_final_deg": stat("reference_joint_final_rad", 180.0 / np.pi)}
           if "object_joint_error_mean_rad" in repeats[0] else {}),
        # The cube beside the basin (basin_cube): its error, final height, and in how many
        # repeats it ends in the basin / is lifted in it (evaluate.py's cube_lifted_in_basin).
        **({"cube_mean_cm": stat("cube_mean_m", 100.0), "cube_max_cm": stat("cube_max_m", 100.0),
            "cube_final_height_cm": stat("cube_final_height_m", 100.0),
            "cube_final_in_basin": sum(r["cube_final_in_basin"] for r in repeats),
            "cube_lifted_in_basin": sum(r["cube_lifted_in_basin"] for r in repeats)}
           if "cube_mean_m" in repeats[0] else {}),
        # Shakiness of the commands sent to the drives, relative to the Reference's own.
        "arm_target_acc_ratio": ratio(repeats, "arm_acc_rms"),
        "hand_target_acc_ratio": ratio(repeats, "hand_acc_rms"),
        "arm_target_hf": float(np.median([r["smoothness"]["targets"].get("arm_hf", np.nan) for r in repeats])),
        "hand_target_hf": float(np.median([r["smoothness"]["targets"].get("hand_hf", np.nan) for r in repeats])),
        "rollouts": repeats,
    }


def summary_table(run_dir, checkpoint, aggregates):
    lines = [f"# {run_dir.name} / {checkpoint.name}", "",
             "Deterministic rollouts (mean action), worst Limb per frame, repeated because the GPU",
             "physics is not bit-reproducible. Success: the whole Reference without early termination,",
             "palm < 2 cm, hand RMS < 0.1 rad (means). Cells: median [min - max] over the repeats.", "",
             "Smoothness: RMS acceleration of the targets sent to the drives over the Reference's",
             "(x1 = as smooth as the demo), and their share of power above 4 Hz.", "",
             "| start | successes | early terminations | palm mean [cm] | hand RMS mean [rad] | tips mean [cm] "
             "| arm accel. xRef | hand accel. xRef | arm / hand > 4 Hz | video |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def video(a):
        return a.get("video", "start_{}.mp4".format(a["start"]))

    def cell(triple, fmt):
        return f"{triple[0]:{fmt}} [{triple[1]:{fmt}} - {triple[2]:{fmt}}]"

    for a in aggregates:
        lines.append(
            f"| {a.get('placement', a['start'])} | {a['successes']}/{a['repeats']} | {a['terminations']}/{a['repeats']} | "
            f"{cell(a['palm_mean_cm'], '.2f')} | {cell(a['hand_rms_mean_rad'], '.3f')} | "
            f"{cell(a['fingertip_mean_cm'], '.2f')} | {a['arm_target_acc_ratio']:.2f} | "
            f"{a['hand_target_acc_ratio']:.2f} | {a['arm_target_hf']:.1%} / {a['hand_target_hf']:.1%} | "
            f"[{video(a)}]({video(a)}) |")
        if a.get("object_mean_cm"):
            lines.append(f"|  | Object: mean {cell(a['object_mean_cm'], '.1f')} cm, max {cell(a['object_max_cm'], '.1f')} cm, "
                         f"lifted {cell(a['object_lift_cm'], '.1f')} cm |  |  |  |  |  |  |  |  |")
        if a.get("cube_mean_cm"):
            lines.append(f"|  | cube: mean {cell(a['cube_mean_cm'], '.1f')} cm, max {cell(a['cube_max_cm'], '.1f')} cm, "
                         f"final height {cell(a['cube_final_height_cm'], '.1f')} cm; in the basin at the end "
                         f"{a['cube_final_in_basin']}/{a['repeats']}, lifted in it {a['cube_lifted_in_basin']}/"
                         f"{a['repeats']} |  |  |  |  |  |  |  |  |")
        if a.get("object_joint_error_mean_deg"):
            lines.append(f"|  | hinge error: mean {cell(a['object_joint_error_mean_deg'], '.1f')} deg, max "
                         f"{cell(a['object_joint_error_max_deg'], '.1f')} deg; final {cell(a['object_joint_final_deg'], '.0f')} "
                         f"deg (Reference {cell(a['reference_joint_final_deg'], '.0f')}) |  |  |  |  |  |  |  |  |")
    return "\n".join(lines) + "\n"


def evaluate_start(env, policy, run_dir, checkpoint, out, args, repeats, start, stem=None, label=None):
    runs = [rollout(env, policy, start) for _ in range(repeats)]
    results = [r for r, _ in runs]
    summary = aggregate(start, results)
    summary["checkpoint"] = str(checkpoint)
    if label:
        summary["placement"] = label
    stem = stem or f"start_{start}"
    summary["video"] = f"{stem}.mp4"
    print(f"-- {label + ', ' if label else ''}start {start}: {summary['successes']}/{repeats} successes, "
          f"{summary['terminations']}/{repeats} early terminations, palm mean median "
          f"{summary['palm_mean_cm'][0]:.2f} cm [{summary['palm_mean_cm'][1]:.2f} - "
          f"{summary['palm_mean_cm'][2]:.2f}], hand RMS median {summary['hand_rms_mean_rad'][0]:.3f} rad, "
          f"target accel. x{summary['arm_target_acc_ratio']:.2f} arm / x{summary['hand_target_acc_ratio']:.2f} hand"
          + (f", hinge error mean median {summary['object_joint_error_mean_deg'][0]:.1f} deg, final "
             f"{summary['object_joint_final_deg'][0]:.0f} deg (Reference {summary['reference_joint_final_deg'][0]:.0f})"
             if "object_joint_error_mean_deg" in summary else "")
          + (f", cube mean median {summary['cube_mean_cm'][0]:.1f} cm, in the basin at the end "
             f"{summary['cube_final_in_basin']}/{repeats}" if "cube_mean_cm" in summary else ""),
          flush=True)
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=2))
    if not args.no_video:
        from bimanual_training.video import drawn_object, write_rollout_video

        # The rollout with the median palm error stands for the start frame.
        order = np.argsort([r["palm_mean_m"] for r in results])
        result, trace = runs[int(order[len(order) // 2])]
        write_rollout_video(str(out / f"{stem}.mp4"), trace, env.reference,
                            f"{short_name(run_dir.name)} / {checkpoint.stem}", result,
                            object_name=drawn_object(env.cfg))
    return summary


def evaluate_forced_releases(env, policy, run_dir, checkpoint, out, args, repeats):
    """Grasp recovery: a Forced release of each Hand at each of --forced-release's frames, from
    --release-lead frames before it; forced_release.json / .md and a video per frame and Hand."""
    rows = []
    for frame in args.forced_release:
        for hand in ("left", "right"):
            env.cfg.recovery_forced_release_frame = int(frame)
            env.cfg.recovery_forced_release_hand = hand
            start = max(0, int(frame) - args.release_lead)
            runs = [rollout(env, policy, start) for _ in range(repeats)]
            outcomes = [result["recovery"] for result, _ in runs]
            resumed = [o["resumed_at_frame"] for o in outcomes if o["resumed_at_frame"] is not None]
            row = {
                "frame": int(frame), "hand": hand, "start": start, "repeats": repeats,
                "losses": sum(o["lost_hand"] is not None for o in outcomes),
                "regrasped": sum(o["regrasped"] for o in outcomes),
                "resumed": len(resumed),
                "resumed_at_median": float(np.median(resumed)) if resumed else None,
                "finished": sum(o["finished"] for o in outcomes),
                "hand_lost_terminations": sum(o["hand_lost_termination"] for o in outcomes),
                "recovery_timeouts": sum(o["recovery_timeout"] for o in outcomes),
                # recovery_table_clearance_m: the basin's rim below it during the Recovery.
                "table_terminations": sum(o.get("table_termination", False) for o in outcomes),
                "rim_at_release_cm": [round(100 * o["rim_clearance_at_release_m"], 1) for o in outcomes
                                      if o.get("rim_clearance_at_release_m") is not None],
                "rim_min_in_recovery_cm": [round(100 * o["rim_clearance_min_in_recovery_m"], 1) for o in outcomes
                                           if o.get("rim_clearance_min_in_recovery_m") is not None],
                "reentry_frames": [o["reentry_frame"] for o in outcomes if o["reentry_frame"] is not None],
                "ended_by": [o["termination_reason"] for o in outcomes if o.get("termination_reason")],
                "release_end_distance_cm": [round(100 * o["release_end_distance_m"], 1) for o in outcomes
                                            if o.get("release_end_distance_m") is not None],
                "release_end_tilt_deg": [round(float(np.degrees(o["release_end_tilt_rad"])), 1) for o in outcomes
                                         if o.get("release_end_tilt_rad") is not None],
                "rollouts": [result for result, _ in runs],
            }
            rows.append(row)
            print(f"-- Forced release {hand} at {frame} (from {start}): " + recovery_line(outcomes[0])
                  + f" [{row['losses']}/{repeats} losses, {row['resumed']} resumed, {row['finished']} finished]", flush=True)
            if not args.no_video:
                from bimanual_training.video import drawn_object, write_rollout_video

                result, trace = runs[0]
                write_rollout_video(str(out / f"forced_release_{frame}_{hand}.mp4"), trace, env.reference,
                                    f"{short_name(run_dir.name)} / {checkpoint.stem}, release {hand} @ {frame}",
                                    result, object_name=drawn_object(env.cfg))
    env.cfg.recovery_forced_release_frame = None
    env.cfg.recovery_forced_release_hand = None
    (out / "forced_release.json").write_text(json.dumps(rows, indent=2))
    lines = [f"# {run_dir.name} / {checkpoint.name}: Forced releases", "",
             *([f"Settings: {', '.join(args.set)}", ""] if args.set else []),
             f"Each row: {repeats} deterministic rollouts from {args.release_lead} frames before the release, any Hand",
             "loss entering a Recovery. Counts over the rollouts; resumed at: median frame the Phases resumed at.",
             "Basin rim: its bottom rim's lowest point above the Table top, at the release and lowest in the",
             "Recovery; table: episodes ended by recovery_table_clearance_m.", "",
             "| release frame | Hand | Grip point at release end [cm] | basin tilt then [deg] | losses | regrasped "
             "| resumed | resumed at | finished | hand_lost | budget out | table | basin rim at release / lowest in "
             "Recovery [cm] | Re-entry frames | early terminations |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        at = f"{r['resumed_at_median']:.0f}" if r["resumed_at_median"] is not None else "-"
        lines.append(f"| {r['frame']} | {r['hand']} | {', '.join(str(d) for d in r['release_end_distance_cm']) or '-'} "
                     f"| {', '.join(str(d) for d in r['release_end_tilt_deg']) or '-'} | {r['losses']}/{r['repeats']} | {r['regrasped']} | {r['resumed']} | "
                     f"{at} | {r['finished']} | {r['hand_lost_terminations']} | {r['recovery_timeouts']} | "
                     f"{r['table_terminations']} | {', '.join(str(d) for d in r['rim_at_release_cm']) or '-'} / "
                     f"{', '.join(str(d) for d in r['rim_min_in_recovery_cm']) or '-'} | "
                     f"{', '.join(str(f) for f in r['reentry_frames']) or '-'} | {'; '.join(r['ended_by']) or '-'} |")
    (out / "forced_release.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return rows


def evaluate_cube_removals(env, policy, run_dir, checkpoint, out, args, repeats):
    """Step rewind: the cube teleported onto the Table at each of --cube-removal's frames, from
    --release-lead frames before it; cube_removal.json / .md and a video per frame."""
    rows = []
    for frame in args.cube_removal:
        env.cfg.rewind_removal_frame = int(frame)
        start = max(0, int(frame) - args.release_lead)
        runs = [rollout(env, policy, start) for _ in range(repeats)]
        outcomes = [result["rewind"] for result, _ in runs]
        if outcomes and outcomes[0].get("mode") == "reverse":
            rows.append(reverse_row(frame, start, repeats, outcomes, runs))
            print(f"-- cube removal at {frame} (from {start}): " + rewind_line(outcomes[0])
                  + f" [{rows[-1]['reversals']}/{repeats} Reversals, {rows[-1]['stops']} stops, {rows[-1]['exits']} "
                  f"exits, {rows[-1]['finished']} finished]", flush=True)
            if not args.no_video:
                from bimanual_training.video import drawn_object, write_rollout_video

                result, trace = runs[0]
                write_rollout_video(str(out / f"cube_removal_{frame}.mp4"), trace, env.reference,
                                    f"{short_name(run_dir.name)} / {checkpoint.stem}, cube removed @ {frame}",
                                    result, object_name=drawn_object(env.cfg))
            continue
        times = [o["setdown_time_s"] for o in outcomes if o["setdown_entered"]]
        row = {
            "frame": int(frame), "start": start, "repeats": repeats,
            "removals": sum(o["removal_frame"] is not None for o in outcomes),
            "setdowns": sum(o["setdown_entered"] for o in outcomes),
            "cube_rest_cm": [[round(100 * v, 1) for v in o["cube_rest_position_m"]] for o in outcomes
                             if o["cube_rest_position_m"] is not None],
            "setdown_time_s": [round(t, 2) for t in times],
            "exits": sum(o["exit_reached"] for o in outcomes),
            "finished": sum(o["finished"] for o in outcomes),
            "ended_by": [o["termination_reason"] for o in outcomes if o.get("termination_reason")],
            "rollouts": [result for result, _ in runs],
        }
        rows.append(row)
        print(f"-- cube removal at {frame} (from {start}): " + rewind_line(outcomes[0])
              + f" [{row['setdowns']}/{repeats} Set-downs, {row['exits']} exits, {row['finished']} finished]", flush=True)
        if not args.no_video:
            from bimanual_training.video import drawn_object, write_rollout_video

            result, trace = runs[0]
            write_rollout_video(str(out / f"cube_removal_{frame}.mp4"), trace, env.reference,
                                f"{short_name(run_dir.name)} / {checkpoint.stem}, cube removed @ {frame}",
                                result, object_name=drawn_object(env.cfg))
    env.cfg.rewind_removal_frame = None
    (out / "cube_removal.json").write_text(json.dumps(rows, indent=2))
    if rows and rows[0].get("mode") == "reverse":
        lines = reverse_table(run_dir, checkpoint, rows, args, repeats)
        (out / "cube_removal.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)
        return rows
    lines = [f"# {run_dir.name} / {checkpoint.name}: cube removals (Step rewind)", "",
             *([f"Settings: {', '.join(args.set)}", ""] if args.set else []),
             f"Each row: {repeats} deterministic rollouts from {args.release_lead} frames before the removal (the cube",
             "teleported onto the Table), any cube out allowed to rewind. Counts over the rollouts; cube at rest:",
             "where the Set-down started (x, y, z); Set-down: its duration; exit: the basin and the Hands back at the",
             "first frame (the Phase returns to 0); finished: the Reference's end reached after it.", "",
             "| removal frame | start | removals | cube at rest [cm] | Set-downs | Set-down [s] | exits | finished "
             "| early terminations |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rest = "; ".join(", ".join(str(v) for v in p) for p in r["cube_rest_cm"]) or "-"
        lines.append(f"| {r['frame']} | {r['start']} | {r['removals']}/{r['repeats']} | {rest} | {r['setdowns']} | "
                     f"{', '.join(str(t) for t in r['setdown_time_s']) or '-'} | {r['exits']} | {r['finished']} | "
                     f"{'; '.join(r['ended_by']) or '-'} |")
    (out / "cube_removal.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return rows


def reverse_row(frame, start, repeats, outcomes, runs):
    """A cube_removal row for rewind_mode "reverse" (rollout()'s ``result["rewind"]`` per repeat)."""
    reversed_ = [o for o in outcomes if o["reversal_start_frame"] is not None]
    return {
        "mode": "reverse", "frame": int(frame), "start": start, "repeats": repeats,
        "removals": sum(o["removal_frame"] is not None for o in outcomes),
        "cube_rest_cm": [[round(100 * v, 1) for v in o["cube_rest_position_m"]] for o in outcomes
                         if o["cube_rest_position_m"] is not None],
        "reversals": len(reversed_),
        "reversal_frames": [[o["reversal_start_frame"], o["reversal_stop_frame"]] for o in reversed_],
        "reversal_time_s": [round(o["reversal_time_s"], 2) for o in reversed_],
        "reversed_frames": [o["reversed_frames"] for o in reversed_],
        "stops": sum(o["reversal_done"] for o in outcomes),
        "home_time_s": [round(o["home_time_s"], 2) for o in outcomes if o["reversal_done"]],
        "exits": sum(o["exit_reached"] for o in outcomes),
        # The state each exit left (the larger Hand's): palm keypoint error [cm], palm speed [m/s].
        "exit_state": [[o.get("exit_palm_cm"), o.get("exit_speed_m_s")] for o in outcomes if o["exit_reached"]],
        "finished": sum(o["finished"] for o in outcomes),
        "ended_by": [o["termination_reason"] for o in outcomes if o.get("termination_reason")],
        "rollouts": [result for result, _ in runs],
    }


def reverse_table(run_dir, checkpoint, rows, args, repeats):
    """cube_removal.md's lines for rewind_mode "reverse"."""
    lines = [f"# {run_dir.name} / {checkpoint.name}: cube removals (Step rewind, Reversal and Return home)", "",
             *([f"Settings: {', '.join(args.set)}", ""] if args.set else []),
             f"Each row: {repeats} deterministic rollouts from {args.release_lead} frames before the removal (the cube",
             "teleported onto the Table), any cube out allowed to rewind. Counts over the rollouts; cube at rest:",
             "where the Reversal started (x, y, z); Reversal: its start and stop frames, its duration and how many",
             "frames back it was followed; stops: the stop frame reached (the Return home began); home: the Return",
             "home's duration; exit: both Hands home (the Phase returns to 0); exit state: per exit, the larger",
             "Hand's palm keypoint error to the first frame [cm] / palm speed [m/s]; finished: the Reference's end",
             "reached after it.", "",
             "| removal frame | start | removals | cube at rest [cm] | Reversals | from -> stop | Reversal [s] "
             "| frames back | stops | home [s] | exits | exit state [cm / m/s] | finished | early terminations |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rest = "; ".join(", ".join(str(v) for v in p) for p in r["cube_rest_cm"]) or "-"
        frames = "; ".join(f"{a} -> {b}" for a, b in r["reversal_frames"]) or "-"
        lines.append(f"| {r['frame']} | {r['start']} | {r['removals']}/{r['repeats']} | {rest} | {r['reversals']} | "
                     f"{frames} | {', '.join(str(t) for t in r['reversal_time_s']) or '-'} | "
                     f"{', '.join(str(f) for f in r['reversed_frames']) or '-'} | {r['stops']} | "
                     f"{', '.join(str(t) for t in r['home_time_s']) or '-'} | {r['exits']} | "
                     f"{'; '.join(f'{p} / {v}' for p, v in r['exit_state']) or '-'} | {r['finished']} | "
                     f"{'; '.join(r['ended_by']) or '-'} |")
    return lines


def evaluate_restart_starts(env, policy, run_dir, checkpoint, out, args, repeats):
    """Restart initialization: --repeats rollouts each begun with one (frame 0, the cube displaced);
    restart_start.json / .md and a video of the first."""
    env.cfg.rewind_restart_start = True
    try:
        runs = [rollout(env, policy, 0) for _ in range(repeats)]
    finally:
        env.cfg.rewind_restart_start = False
    rows = []
    for k, (result, _) in enumerate(runs):
        rows.append({"rollout": k + 1, **result["restart"], "frames_to_track": result["frames_to_track"],
                     "palm_mean_cm": round(100 * result["palm_mean_m"], 2), "cube_mean_cm": round(100 * result["cube_mean_m"], 1)})
        print(f"-- restart start {k + 1}/{repeats}: " + restart_line(result["restart"]), flush=True)
    video = None
    if not args.no_video and runs:
        from bimanual_training.video import drawn_object, write_rollout_video

        video = "restart_start.mp4"
        result, trace = runs[0]
        write_rollout_video(str(out / video), trace, env.reference,
                            f"{short_name(run_dir.name)} / {checkpoint.stem}, restart start", result,
                            object_name=drawn_object(env.cfg))
    summary = {"checkpoint": str(checkpoint), "repeats": repeats, "video": video,
               **{key: sum(r[key] for r in rows) for key in ("grasped", "in_basin", "basin_lifted", "finished")},
               "rows": rows, "rollouts": [result for result, _ in runs]}
    (out / "restart_start.json").write_text(json.dumps(summary, indent=2))
    lines = [f"# {run_dir.name} / {checkpoint.name}: Restart initializations (Step rewind)", "",
             *([f"Settings: {', '.join(args.set)}", ""] if args.set else []),
             f"Each row: one of {repeats} deterministic rollouts begun with a Restart initialization: Phase 0, the cube",
             "teleported onto the Table as a removal teleports it, the Reference re-anchored to it as after an exit.",
             "Cube offset: from the Reference's cube start (x, y); yaw: as drawn (folded onto the Reference's in",
             "brackets). Grasped: the cube lifted 5 cm off the Table; in the basin: its centre inside the basin, below",
             "the rim, at some step; basin lifted: the basin 5 cm up with the cube in it at its highest; finished: the",
             "Reference's end reached; frames: tracked of the Reference's. Start palm / hand: the Limbs' start state",
             "(after any rewind_restart_*_noise perturbation), the larger Hand's palm keypoint RMS error [cm] and",
             "hand-joint RMS error [rad] to the first frame.", "",
             f"Totals: grasped {summary['grasped']}/{repeats}, in the basin {summary['in_basin']}/{repeats}, basin lifted "
             f"{summary['basin_lifted']}/{repeats}, finished {summary['finished']}/{repeats}"
             + (f"; video [{video}]({video}) (rollout 1)." if video else "."), "",
             "| rollout | cube offset [cm] | yaw [deg] | grasped | in the basin | basin lifted | finished | frames "
             "| palm mean [cm] | cube mean [cm] | ended by (frame) | start palm [cm] | start hand [rad] |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def mark(value):
        return "yes" if value else "no"

    for r in rows:
        x, y = r["cube_offset_cm"]
        ended = "-" if r["finished"] else f"{r['termination_reason']} ({r['terminated_at']})"
        lines.append(f"| {r['rollout']} | {x:+.1f}, {y:+.1f} | {r['cube_yaw_deg']:+.0f} ({r['cube_yaw_folded_deg']:+.0f}) | "
                     f"{mark(r['grasped'])} | {mark(r['in_basin'])} | {mark(r['basin_lifted'])} | {mark(r['finished'])} | "
                     f"{r['frames_tracked']}/{r['frames_to_track']} | {r['palm_mean_cm']:.2f} | {r['cube_mean_cm']:.1f} | "
                     f"{ended} | {r['start_palm_cm']:.1f} | {r['start_hand_rad']:.2f} |")
    (out / "restart_start.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return summary


def evaluate_placements(env, policy, run_dir, checkpoint, out, args, repeats):
    """Stage 3: from frame 0 at the Demonstration's placement and at spread bank entries.

    One p<entry>_start_0.json / .mp4 per placement, and start_0.json pooling every
    placement (what the wave table reads)."""
    per_placement = []
    for index in spread_placements(env, args.placements):
        env.cfg.placement_index = index
        label = placement_label(env, index)
        per_placement.append(evaluate_start(env, policy, run_dir, checkpoint, out, args, repeats, 0,
                                            stem=f"p{index}_start_0", label=f"bank {index} ({label})"))
    pooled = aggregate(0, [r for summary in per_placement for r in summary["rollouts"]])
    pooled["checkpoint"] = str(checkpoint)
    pooled["placements"] = [s["placement"] for s in per_placement]
    (out / "start_0.json").write_text(json.dumps(pooled, indent=2))
    demo_video = out / "p0_start_0.mp4"
    if demo_video.exists():
        import shutil

        shutil.copyfile(demo_video, out / "start_0.mp4")
    return per_placement


def task_row(label, start, release, results):
    """Counts and medians over Task evaluation rollouts (task_rollout's results)."""
    def median(values, scale=1.0):
        values = [v * scale for v in values if v is not None]
        return float(np.median(values)) if values else None

    return {
        "label": label, "start": start, "release": release, "repeats": len(results),
        "successes": sum(r["success"] for r in results),
        "recoveries": sum(r.get("recovery_success", False) for r in results) if release else None,
        "releases": sum(r["release"]["release_step"] is not None for r in results) if release else None,
        "terminations": [r["termination_reason"] for r in results if r["terminated_at"] is not None],
        # After the release: how long the regrasp took [s] and the longest stay 12 cm up after it [s].
        "regrasp_after_s": median([(r["release"]["recovery"]["grasp_step"] - r["release"]["release_step"] + 1)
                                   * r["step_dt"] for r in results
                                   if r["release"]["recovery"]["grasp_step"] is not None]) if release else None,
        "lifted_after_regrasp_s": median([r["release"].get("lifted_after_regrasp_s") for r in results])
        if release else None,
        "lift_off_s": median([r["timing"]["lift_off_s"] for r in results]),
        "lift_off_ratio": median([r["timing"]["lift_off_ratio"] for r in results]),
        "down_s": median([r["timing"]["down_s"] for r in results]),
        "down_ratio": median([r["timing"]["down_ratio"] for r in results]),
        "set_down_s": median([r["nominal"]["set_down_time_s"] for r in results]),
        "max_height_cm": median([r["max_height_m"] for r in results], 100.0),
        "dtw_palm_cm": median([r["dtw_palm_m"] for r in results], 100.0),
        "palm_mean_cm": median([r["palm_mean_m"] for r in results], 100.0),
        "hand_rms_mean_rad": median([r["hand_rms_mean_rad"] for r in results]),
        "palm_warped_cm": median([r.get("palm_warped_m") for r in results], 100.0),
        "hand_rms_warped_rad": median([r.get("hand_rms_warped_rad") for r in results]),
        "arm_target_acc_ratio": ratio(results, "arm_acc_rms"),
        "hand_target_acc_ratio": ratio(results, "hand_acc_rms"),
        "rollouts": results,
    }


def evaluate_task(env, policy, run_dir, checkpoint, out, args, repeats):
    """Task evaluation: --repeats rollouts per start frame, and per --task-release Hand with a Forced release;
    task.json / task.md and a video per row."""
    rows = []
    plans = [(f"start {start}", start, None) for start in args.starts]
    plans += [(f"release {hand}", args.starts[0], hand) for hand in (args.task_release or [])]
    for label, start, hand in plans:
        release = hand is not None
        runs = [task_rollout(env, policy, start, release=release, release_hand=None if hand == "random" else hand,
                             wall_step=args.release_wall_step, band=args.dtw_band, release_lift_m=args.release_lift_m,
                             release_hold_s=args.release_hold_s) for _ in range(repeats)]
        row = task_row(label, start, hand, [result for result, _ in runs])
        rows.append(row)
        for result, _ in runs:
            print(f"-- {label}: {task_line(result)}", flush=True)
        if not args.no_video:
            from bimanual_training.video import drawn_object, write_rollout_video

            result, trace = runs[0]
            stem = f"task_{label.replace(' ', '_')}"
            row["video"] = f"{stem}.mp4"
            write_rollout_video(str(out / row["video"]), trace, env.reference,
                                f"{short_name(run_dir.name)} / {checkpoint.stem}, task {label}", result,
                                object_name=drawn_object(env.cfg))
    (out / "task.json").write_text(json.dumps(rows, indent=2))

    def cell(value, fmt):
        return "-" if value is None else f"{value:{fmt}}"

    from bimanual_training import task_evaluation as te

    lift_m = te.RELEASE_HEIGHT_M if args.release_lift_m is None else args.release_lift_m
    hold_s = te.RELEASE_HOLD_S if args.release_hold_s is None else args.release_hold_s
    trigger = (f"at episode step {args.release_wall_step}" if args.release_wall_step is not None
               else f"when the basin has been {100 * lift_m:.0f} cm up for {hold_s:.2f} s")
    lines = [f"# {run_dir.name} / {checkpoint.name}: Task evaluation", "",
             *([f"Settings: {', '.join(args.set)}", ""] if args.set else []),
             f"Each row: {repeats} deterministic rollouts. Success: the basin grasped by both Hands (Grip points within",
             "5 cm), lifted 12 cm for 1 s, then set down (resting within 2 cm of its rest height, 10 cm from the",
             "Reference's final pose) within 1.5x the Reference's length; terminations: tilted > 60 deg or off the",
             f"Table. Release rows: a Forced release {trigger}; recovered: regrasped by both Hands,",
             f"re-lifted 12 cm for {te.RECOVERY_HOLD_S} s and set down after it. Times: medians [s] from the start, xRef "
             "against the",
             "Reference's lift-off / down (last frame 2 cm up). DTW: palms (both, 6-D) against the Reference's,",
             "per step of the warping path. Warped: the worst Limb's palm error and the worst Hand's joint RMS",
             "error against the Reference frame the palms' DTW path matches each step with (the imitation",
             "without the pace); aligned: the same against the frame the Phase points at (information only).", "",
             "| rollouts | successes | recovered | terminations | lift-off [s] (xRef) | down [s] (xRef) | set down [s] "
             "| peak [cm] | DTW palms [cm] | palm warped [cm] | hand RMS warped [rad] | palm aligned [cm] "
             "| hand RMS aligned [rad] | arm / hand accel. xRef | video |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        recovered = "-" if r["release"] is None else (
            f"{r['recoveries']}/{r['repeats']} ({r['releases']} released; regrasp after "
            f"{cell(r['regrasp_after_s'], '.1f')} s, then 12 cm up {cell(r['lifted_after_regrasp_s'], '.1f')} s)")
        lines.append(
            f"| {r['label']} | {r['successes']}/{r['repeats']} | {recovered} | {'; '.join(r['terminations']) or '-'} | "
            f"{cell(r['lift_off_s'], '.1f')} (x{cell(r['lift_off_ratio'], '.2f')}) | "
            f"{cell(r['down_s'], '.1f')} (x{cell(r['down_ratio'], '.2f')}) | {cell(r['set_down_s'], '.1f')} | "
            f"{cell(r['max_height_cm'], '.1f')} | {cell(r['dtw_palm_cm'], '.1f')} | {cell(r['palm_warped_cm'], '.1f')} | "
            f"{cell(r['hand_rms_warped_rad'], '.3f')} | {cell(r['palm_mean_cm'], '.1f')} | "
            f"{cell(r['hand_rms_mean_rad'], '.3f')} | {r['arm_target_acc_ratio']:.2f} / {r['hand_target_acc_ratio']:.2f} | "
            + (f"[{r['video']}]({r['video']})" if r.get("video") else "-") + " |")
    (out / "task.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_env_arguments(parser)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--starts", type=int, nargs="+", default=None,
                        help="start frames (default 0 300 500 700; 0 with --task)")
    parser.add_argument("--checkpoint", default=None, help="checkpoint file name inside each run (default: newest)")
    parser.add_argument("--repeats", type=int, default=None,
                        help="rollouts per start frame (default 5; 3 per placement in stage 3)")
    parser.add_argument("--placements", type=int, default=6,
                        help="stage 3: bank entries spread over the bank, besides the Demonstration's")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--forced-release", type=int, nargs="+", default=None, metavar="FRAME",
                        help="grasp recovery: also sweep a Forced release of each Hand at these frames (e.g. 720 800 900)")
    parser.add_argument("--release-lead", type=int, default=100,
                        help="--forced-release (--cube-removal) rollouts start this many frames before the release "
                             "(removal)")
    parser.add_argument("--forced-release-only", action="store_true",
                        help="skip the --starts rollouts, only the --forced-release sweep")
    parser.add_argument("--cube-removal", type=int, nargs="+", default=None, metavar="FRAME",
                        help="Step rewind: also sweep a cube removal at these frames (e.g. 2000 2100), each from "
                             "--release-lead frames before it")
    parser.add_argument("--cube-removal-only", action="store_true",
                        help="skip the --starts rollouts, only the --cube-removal sweep")
    parser.add_argument("--restart-start", action="store_true",
                        help="Restart initialization: also --repeats rollouts each begun as a Step rewind's exit "
                             "leaves an episode (frame 0, the cube displaced on the Table)")
    parser.add_argument("--restart-start-only", action="store_true",
                        help="skip the --starts rollouts, only the --restart-start rollouts")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override an environment setting over the run's, e.g. --set recovery_release_steps=30 "
                             "(repeatable)")
    parser.add_argument("--tag", default=None,
                        help="write the --forced-release sweep to eval/<checkpoint stem>/forced_<TAG>/ (--cube-removal: "
                             "removal_<TAG>/, --restart-start: restart_<TAG>/)")
    parser.add_argument("--task", action="store_true",
                        help="Task evaluation of the basin instead of the tracking rollouts (scripts/evaluate.py --task)")
    parser.add_argument("--task-release", nargs="+", default=None, choices=("left", "right", "random"),
                        help="--task: also --repeats rollouts per Hand with a state-triggered Forced release")
    parser.add_argument("--release-wall-step", type=int, default=None, metavar="N",
                        help="--task-release: release at episode step N instead of by the basin's state")
    parser.add_argument("--release-lift-m", type=float, default=None,
                        help="--task-release: the basin this far above its rest triggers the release (0.08)")
    parser.add_argument("--release-hold-s", type=float, default=None,
                        help="--task-release: ... for this long (0.3 s)")
    parser.add_argument("--dtw-band", type=int, default=None, metavar="STEPS",
                        help="--task: Sakoe-Chiba band of the palm DTW (default none)")
    args = parser.parse_args()
    args.num_envs = 1
    if args.starts is None:
        args.starts = [0] if args.task else [0, 300, 500, 700]
    if args.reference is None:
        # The Reference the runs were trained on (all runs of one call must share it).
        references = {run_reference(run) for run in args.runs}
        if len(references) > 1:
            raise SystemExit(f"runs trained on different References {references}: evaluate them separately")
        args.reference = references.pop()
    stages = {run_stage(run) for run in args.runs}
    if len(stages) > 1:
        raise SystemExit(f"runs of different Training stages {stages}: evaluate them separately")
    args.stage = stages.pop()

    terminations = {json.dumps(run_terminations(run), sort_keys=True) for run in args.runs}
    if len(terminations) > 1:
        raise SystemExit(f"runs with different termination settings {terminations}: evaluate them separately")
    terminations = json.loads(terminations.pop())
    print(f"termination settings as trained: {terminations}", flush=True)
    recoveries = {json.dumps(run_recovery(run), sort_keys=True) for run in args.runs}
    if len(recoveries) > 1:
        raise SystemExit(f"runs with different grasp recovery settings {recoveries}: evaluate them separately")
    recovery = json.loads(recoveries.pop())
    if args.forced_release or args.task_release:
        recovery.update(recovery_enabled=True, recovery_recover_any_loss=True)
    if recovery.get("recovery_enabled"):
        print(f"grasp recovery settings: {recovery}", flush=True)
        terminations.update(recovery)
    rewinds = {json.dumps(run_rewind(run), sort_keys=True) for run in args.runs}
    if len(rewinds) > 1:
        raise SystemExit(f"runs with different Step rewind settings {rewinds}: evaluate them separately")
    rewind = json.loads(rewinds.pop())
    if args.cube_removal:
        rewind.update(rewind_enabled=True, rewind_any_removal=True, rewind_removal_frame=None)
    args.restart_start = args.restart_start or args.restart_start_only
    if args.restart_start:
        rewind.update(rewind_enabled=True, rewind_restart_start=False)
    if rewind.get("rewind_enabled"):
        print(f"Step rewind settings: {rewind}", flush=True)
        terminations.update(rewind)
    students = {json.dumps(run_student(run), sort_keys=True) for run in args.runs}
    if len(students) > 1:
        raise SystemExit("distilled Students and other policies: evaluate them separately")
    terminations.update(json.loads(students.pop()))
    if args.set:
        overrides = parse_settings(args.set)
        print(f"overrides: {overrides}", flush=True)
        terminations.update(overrides)
    if args.stage == 3:
        settings = {(cfg.get("bank"), bool(cfg.get("observe_placement", False)), bool(cfg.get("canonical_frame", False)))
                    for cfg in (json.loads((run / "config.json").read_text())["env"] for run in args.runs)}
        if len(settings) > 1:
            raise SystemExit(f"runs with different banks / observations {settings}: evaluate them separately")
        bank, observe_placement, canonical_frame = settings.pop()
        env, stack = make_env(args, rsi_start_index=0, bank=bank, placement_index=0,
                              observe_placement=observe_placement, canonical_frame=canonical_frame, **terminations)
    else:
        objects = {run_object(run) for run in args.runs}
        if len(objects) > 1:
            raise SystemExit(f"runs with different Objects {objects}: evaluate them separately")
        settings = {"object": objects.pop()} if args.stage == 2 else {}
        env, stack = make_env(args, rsi_start_index=0, **settings, **terminations)
    repeats = args.repeats or (3 if args.stage == 3 else 5)
    try:
        for run_dir in args.runs:
            checkpoint = run_dir / args.checkpoint if args.checkpoint else newest_checkpoint(run_dir)
            out = run_dir / "eval" / checkpoint.stem
            out.mkdir(parents=True, exist_ok=True)
            print(f"== {run_dir.name} / {checkpoint.name}", flush=True)
            policy = load_policy(env, str(checkpoint), args.device)
            aggregates = []
            if args.task:
                sweep = out / f"task_{args.tag}" if args.tag else out
                sweep.mkdir(parents=True, exist_ok=True)
                evaluate_task(env, policy, run_dir, checkpoint, sweep, args, repeats)
            elif args.stage == 3:
                aggregates = evaluate_placements(env, policy, run_dir, checkpoint, out, args, repeats)
            elif not (args.forced_release_only or args.cube_removal_only or args.restart_start_only):
                for start in args.starts:
                    aggregates.append(evaluate_start(env, policy, run_dir, checkpoint, out, args, repeats, start))
            if aggregates:
                (out / "summary.md").write_text(summary_table(run_dir, checkpoint, aggregates))
            if args.forced_release:
                sweep = out / f"forced_{args.tag}" if args.tag else out
                sweep.mkdir(parents=True, exist_ok=True)
                evaluate_forced_releases(env, policy, run_dir, checkpoint, sweep, args, repeats)
            if args.cube_removal:
                sweep = out / f"removal_{args.tag}" if args.tag else out
                sweep.mkdir(parents=True, exist_ok=True)
                evaluate_cube_removals(env, policy, run_dir, checkpoint, sweep, args, repeats)
            if args.restart_start:
                sweep = out / f"restart_{args.tag}" if args.tag else out
                sweep.mkdir(parents=True, exist_ok=True)
                evaluate_restart_starts(env, policy, run_dir, checkpoint, sweep, args, repeats)
            print(f"results: {out}", flush=True)
    finally:
        env.close()
        stack.close()


if __name__ == "__main__":
    main()
