"""Step rewind for basin_cube in Training stage 2 (docs/adr/0004-step-rewind-reward-set-down.md).

CONTEXT.md's vocabulary: Step, Step rewind, Set-down, Failure-state initialization, Object symmetry.
The basin-and-cube Reference has two Steps: step 1 puts the cube into the basin, step 2 lifts the
basin. When the cube is taken out of the basin and comes to rest on the Table:

* Cube out, on geometry alone, while the Reference has the cube in the basin (the last run of
  frames with the Reference's cube inside the basin's inner radius and below its rim): the cube's
  centre, in the basin's frame, below the basin's bottom or farther from its axis than the basin's
  inner radius at that height (the rim's above the rim), for grace_steps steps.
* GR1 guard (as grasp recovery's, ADR 0003): a cube out the environment did not cause ends the
  episode (cube_lost); so does any cube out after a Step rewind began (one per episode). An
  environment-made removal -- a Failure-state initialization (the episode starts at a lifted frame
  with the cube on the Table) or a mid-episode removal (the cube teleported onto the Table at a
  lifted frame) -- sets the env's ``allowed`` flag, and the cube is awaited at rest; with
  rewind_any_removal (evaluation) any cube out is.
* At rest: the cube's centre within rest_height_tolerance of a cube lying on the Table, slower than
  rest_speed, for rest_steps steps. Inside the reachable box (rewind_cube_box_m about the
  Reference's cube start) and not under the basin's first-frame footprint, the Set-down starts;
  otherwise the episode ends (cube_lost); so it does when the cube never rests within
  rewind_setdown_steps.
* Set-down: the Phase is frozen (and observed frozen), every Reference read is its first frame (the
  basin, the Hands; the environment's object, palm and hand rewards then aim there), the cube is not
  tracked, the palm, hand-joint and Object terminations are off; it ends with setdown_timeout after
  rewind_setdown_steps, or cube_lost when the cube leaves the box. The policy observes one bit.
* Set-down rewards (all optional, off by default): wider Gaussians for the palm and the basin
  (rewind_setdown_*_std*) and a dense, linear term on the mean distance to the first frame
  (rewind_setdown_progress_weight).
* Staged exit (rewind_staged_exit): stage A, the basin down (as below, and within rewind_exit_height_m
  of its first-frame height) and both Hands released (hand joints near the first frame, or every
  fingertip away from its grip bar); stage B, A still holding and both Hands home: the exit. Optional
  release term, Set-down hand-joint width, hand term in the progress, exit bonus and timeout penalty,
  stage-A bonus (once, when A latches). With rewind_exit_from_latch stage B needs A latched once (not
  still holding), the basin down, both Hands home and each Hand's mean fingertip distance to its grip
  bar over rewind_exit_bar_clear_m (the Hands off the bars, whatever their joints).
* Exit: the basin within rewind_exit_object_m (None: object_position_threshold_m) of its first-frame
  pose, tilted less than rewind_exit_tilt_rad, slower than rest_speed, and both Hands' palm keypoints (RMS) within
  rewind_exit_palm_m of their first-frame poses: the Phase returns to 0 and the Reference is read
  re-anchored (planar: horizontal translation and yaw about the vertical): step 1 to the cube where
  it rests (its yaw folded into [-45, 45] degrees by its symmetry), step 2 to the basin where it was
  set down. The basin's track follows the basin's anchor throughout (it stands still in step 1);
  the Hands' and the cube's tracks follow the cube's from the grasp (both Hands' fingertips within
  GRASP_DISTANCE_M of the cube) to the cube's lift-off in the Reference and the basin's from the
  cube's release (it settles in the basin), blended in between, and for the Hands the cube's anchor
  is ramped in from none at frame 0 (where the exit left them) to the grasp (rewind_blend_anchors; without
  it the cube's anchor holds from frame 0 and jumps to the basin's at the release, so the targets
  jump at the exit by the cube's displacement and at the release by the anchors' difference).
  With rewind_exit_grace_frames, for that many frames after the exit the palm-keypoint and hand-joint
  terminations are suspended and the hand-joint targets blend from the Hands' joints at the exit to
  the Reference's (the Object and cube terminations stay).

The windows (cube in the basin, its lift-off and release, the basin's lift) are found once from
the Reference.

rewind_mode "reverse" (docs/adr/0006-step-rewind-reversed-phase.md; CONTEXT.md: Reversal, Return home)
replaces the Set-down, from the same removal, rest and box, by two parts:

* Reversal: the Phase runs backward by rewind_reverse_speed frames per step from the frame at which the
  cube came to rest down to the stop frame (reverse_stop_frame: the first frame of the approach to the
  basin's handles, less a margin); every Reference read is the Reference's own frame, the velocities
  (hand joints, the Objects) negated and scaled by the speed; the cube is untracked (its rewards and
  termination off); the rewards and the palm, hand-joint and Object terminations are the nominal ones
  against the reversed targets. The policy observes the reversing bit.
* Return home: from the step after the stop frame the Phase stands at it and every Reference read is
  its first frame, the velocities zero; the palm keypoint and hand joint Gaussians take the
  rewind_home_* widths, a linear term rewards the Hands' approach to the first frame
  (home_progress), the Object terms are off; the palm, hand-joint and Object terminations are off,
  cube_lost stays (the cube leaving the box). Both Hands' palm keypoints within rewind_home_palm_m and
  hand joints within rewind_home_hand_rad (RMS) of the first frame (with rewind_home_still_m_s, both Hands'
  palm speed under it too: palm_speed, the palm keypoints' RMS displacement over the last step): the exit, as
  a Set-down's (Phase 0, re-anchored). rewind_home_steps steps without it: home_timeout. The policy observes
  the returning bit. The exit's state (the larger Hand's palm error, palm speed, hand-joint error) is logged.

Restart initialization (CONTEXT.md; docs/adr/0006, its last section), in either mode: a share of the training
resets at frame 0 (rewind_restart_start_fraction; every reset with rewind_restart_start, the evaluation's)
starts as an exit leaves an episode: Phase 0, the Limbs and the basin at the first frame, the cube teleported
onto the Table as a removal teleports it (_sample_cube_pose: the Gaussian offset in the box, clear of the
basin and the Hand bases, a uniform yaw, flat, at rest), the Reference re-anchored as the exit re-anchors it
(_reanchor: the cube where it now rests, the basin at its first frame) with the Hands' joints at the "exit"
the first frame's (the hand-joint blend of rewind_exit_grace_frames is a no-op; its suspended terminations
apply as after an exit). The episode is rewound (and restart_start) but not removed, entered or exited: as in
a post-exit episode the GR1 guard allows no further removal (a cube out ends it, cube_lost) and no
mid-episode removal fires; the bits are 0. With rewind_restart_arm_noise_rad, rewind_restart_hand_noise_rad or
rewind_restart_joint_velocity_std (initial_joints, docs/adr/0006 "Exit state") the joints start perturbed off the
first frame, as a real exit leaves them, the drive targets and the exit's hand-joint blend at the perturbed
joints; the start state (the larger Hand's palm keypoint and hand-joint errors) is logged.
"""
from __future__ import annotations

import math

import torch

from bimanual_dg5fs import scene
from bimanual_training import limbs
from bimanual_training.placement import fold_yaw, yaw_quaternion
from bimanual_training.recovery import (
    FAILURE_START_MARGIN_FRAMES,
    LIFT_HEIGHT_M,
    _run_around,
    lift_window,
    longest_run,
    yaw_of,
)
from bimanual_training.reference import palm_keypoints
from bimanual_training.rotations import normalize_canonical_quaternion, quat_multiply, quat_rotate, quat_rotate_inverse

CUBE_HALF_M = scene.OBJECT_SIZE / 2.0
CUBE_REST_Z = scene.TABLE_TOP_Z + CUBE_HALF_M          # a cube lying on the Table
# A teleported cube keeps this clear of the basin's rim (its corner, at any yaw) and of the Hand bases.
BASIN_CLEARANCE_M = scene.BASIN_TOP_RADIUS + CUBE_HALF_M * math.sqrt(2.0) + 0.01
HAND_CLEARANCE_M = 0.12 + CUBE_HALF_M * math.sqrt(2.0)
TELEPORT_TRIES = 32
# The Reference's grasp of the cube: both Hands' fingertips, on average, this close to its centre.
GRASP_DISTANCE_M = 0.12
# Reference keys moved by the re-anchoring: points, poses, orientations, velocities.
POINT_KEYS = ("palm_position", "palm_keypoints", "fingertips")
POSE_KEYS = ("object_pose", "cube_pose")
VELOCITY_KEYS = ("object_velocity", "cube_velocity")
HAND_KEYS = POINT_KEYS + ("palm_quat",)
# Reference velocities: negated and scaled by the speed in a Reversal, zero in a Return home.
REVERSED_KEYS = ("dq", "object_velocity", "cube_velocity", "object_joint_dq")


# ---------------------------------------------------------------- geometry


def basin_inner_radius(height):
    """``(...)`` the basin's inner radius [m] at ``height`` above its body frame's origin (its bottom),
    clamped to the bottom and the rim."""
    height = torch.as_tensor(height).clamp(0.0, scene.BASIN_HEIGHT)
    bottom = scene.BASIN_BOTTOM_RADIUS - scene.BASIN_WALL
    return bottom + (scene.BASIN_TOP_RADIUS - scene.BASIN_BOTTOM_RADIUS) * height / scene.BASIN_HEIGHT


def cube_in_basin_frame(cube_position, basin_position, basin_quat):
    """``(..., 3)`` the cube's centre in the basin's body frame."""
    return quat_rotate_inverse(normalize_canonical_quaternion(basin_quat), cube_position - basin_position)


def cube_out(relative):
    """``(...)`` bool: the cube's centre ``relative`` (in the basin's frame) below the basin's bottom or
    outside its inner radius at its height (above the rim: the rim's radius)."""
    return (relative[..., 2] < 0.0) | (relative[..., :2].norm(dim=-1) > basin_inner_radius(relative[..., 2]))


def cube_in_basin(relative):
    """``(...)`` bool: not out, and its centre below the rim (a cube carried above the basin is not in it)."""
    return ~cube_out(relative) & (relative[..., 2] < scene.BASIN_HEIGHT)


def resting_on_table(position, speed, height_tolerance_m, speed_m_s):
    """``(N,)`` bool: a cube lying on the Table (its centre within ``height_tolerance_m`` of CUBE_REST_Z)
    and slower than ``speed_m_s`` (``position`` ``(N, 3)``, ``speed`` ``(N,)``)."""
    return ((position[:, 2] - CUBE_REST_Z).abs() < height_tolerance_m) & (speed < speed_m_s)


def in_box(xy, centre_xy, half_m):
    """``(N,)`` bool: ``xy`` ``(N, 2)`` within ``half_m`` of ``centre_xy`` ``(2,)`` along x and y."""
    return ((xy - centre_xy).abs() <= half_m).all(dim=-1)


def under_basin(xy, basin_xy):
    """``(N,)`` bool: ``xy`` ``(N, 2)`` within the basin's rim radius of its centre ``basin_xy`` ``(N or 1, 2)``."""
    return (xy - basin_xy).norm(dim=-1) < scene.BASIN_TOP_RADIUS


def wrap_angle(angle):
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


# The basin's grip bars (scene.py): along y at the rim's height, x = +-BAR_X, the left Hand's (+x) first.
BAR_X = scene.BASIN_TOP_RADIUS + scene.BASIN_LIP_RADIUS + scene.BASIN_HANDLE_GAP + scene.BASIN_HANDLE_RADIUS
BAR_HALF_LENGTH = scene.BASIN_HANDLE_LENGTH / 2.0


def fingertip_bar_distance(fingertips, basin_position, basin_quat):
    """``(N, 2, F)``: each fingertip's distance [m] to its Hand's grip bar's axis (the segment), the
    fingertips ``(N, 2, F, 3)`` of the left Hand (its bar at +x) and the right one, the basin at
    ``basin_position`` ``(N, 3)``, ``basin_quat`` ``(N, 4)``."""
    count, hands, tips = fingertips.shape[:3]
    quat = normalize_canonical_quaternion(basin_quat)[:, None, None, :].expand(count, hands, tips, 4)
    local = quat_rotate_inverse(quat, fingertips - basin_position[:, None, None, :])
    centre = torch.tensor([[BAR_X, 0.0, scene.BASIN_HEIGHT], [-BAR_X, 0.0, scene.BASIN_HEIGHT]],
                          dtype=local.dtype, device=local.device)
    offset = local - centre[None, :, None, :]
    along = (offset[..., 1].abs() - BAR_HALF_LENGTH).clamp(min=0.0)
    return torch.stack((offset[..., 0], along, offset[..., 2]), dim=-1).norm(dim=-1)


def sample_cube_xy(count, centre_xy, std_m, half_m, exclusions, device="cpu", generator=None):
    """``(count, 2)``: cube positions on the Table, Gaussian (``std_m``) about ``centre_xy`` ``(2,)``, inside
    the box (``half_m`` about it) and clear of each ``(xy (count, 2), radius)`` in ``exclusions``; the
    first of TELEPORT_TRIES draws that qualifies, else ``centre_xy`` itself."""
    draws = centre_xy + std_m * torch.randn((count, TELEPORT_TRIES, 2), device=device, generator=generator)
    valid = ((draws - centre_xy).abs() <= half_m).all(dim=-1)
    for xy, radius in exclusions:
        valid &= (draws - xy.unsqueeze(1)).norm(dim=-1) >= radius
    first = valid.long().argmax(dim=1)
    chosen = draws[torch.arange(count, device=device), first]
    return torch.where(valid.any(dim=1, keepdim=True), chosen, centre_xy.expand(count, 2))


# ---------------------------------------------------------------- the Reference's windows


def settle_frame(relative, dt, begin, speed_m_s, steps):
    """The first frame from ``begin`` on after which the cube's speed relative to the basin (``relative``
    ``(T, 3)``, its centre in the basin's frame) stays under ``speed_m_s`` for ``steps`` frames: the
    cube released into the basin and settled."""
    speed = torch.gradient(relative, spacing=float(dt), dim=0)[0].norm(dim=-1)
    slow = (speed < speed_m_s).tolist()
    for frame in range(int(begin), len(slow) - steps + 1):
        if all(slow[frame:frame + steps]):
            return frame
    raise ValueError("the cube never settles in the basin in the Reference")


# ---------------------------------------------------------------- the Reversal's stop frame


def reference_grip_distance(reference, lift):
    """``(T, 2)`` each Hand's grip reference to its Grip point [m] in the Reference, as grasp recovery
    measures it (recovery.py: the Grip point in the Hand-base frame, against its mean over the lift
    ``(start, end)``), the basin's Grip points the middles of its grip bars (the left Hand's, +x, first)."""
    frames = reference.frames
    quat = normalize_canonical_quaternion(reference.object_pose[:, 3:7])
    grip_in_body = torch.tensor([[BAR_X, 0.0, scene.BASIN_HEIGHT], [-BAR_X, 0.0, scene.BASIN_HEIGHT]],
                                dtype=quat.dtype, device=quat.device)
    grip = (reference.object_pose[:, None, :3]
            + quat_rotate(quat.unsqueeze(1).expand(-1, 2, -1), grip_in_body.expand(frames, -1, -1)))
    grip_in_palm = quat_rotate_inverse(reference.palm_quat, grip - reference.palm_position)
    grip_reference = grip_in_palm[lift[0]:lift[1] + 1].mean(dim=0)
    return (grip_in_palm - grip_reference).norm(dim=-1)


def handle_approach_frames(distance, lift_off, near_m):
    """``[left, right]``: per Hand, the first frame of the run of frames holding ``lift_off`` in which its
    grip distance (``distance`` ``(T, 2)``) is under ``near_m``: where its approach to its handle ends."""
    frames = []
    for limb in range(distance.shape[1]):
        near = distance[:, limb] < near_m
        if not bool(near[lift_off]):
            raise ValueError(f"Hand {limb}'s Grip point is not within {near_m} m at the basin's lift-off {lift_off}")
        frames.append(_run_around(near, lift_off)[0])
    return frames


def reverse_index(index, speed, stop):
    """``(N,)`` one Reversal step: ``index`` back by ``speed`` frames, not below ``stop`` (an index already
    below it stays)."""
    return torch.maximum(index - int(speed), torch.minimum(index, torch.as_tensor(stop, device=index.device)))


# ---------------------------------------------------------------- re-anchoring


def blend_weight(index, carry_start, release, blend=True):
    """``(...)`` float: 0 where the Reference is anchored to the cube (up to its lift-off), 1 to the basin
    (from its release), linear in between (``blend``; else a step after the release)."""
    index = index.float()
    if not blend:
        return (index > release).float()
    return ((index - carry_start) / max(release - carry_start, 1)).clamp(0.0, 1.0)


def approach_weight(index, grasp, blend=True):
    """``(...)`` float: how much of the cube's anchor applies, 0 at frame 0 (the Hands where the exit left
    them) to 1 at the grasp, linear (``blend``; else 1 throughout)."""
    index = index.float()
    if not blend:
        return torch.ones_like(index)
    return (index / max(grasp, 1)).clamp(0.0, 1.0)


def move_points(points, pivot_from, pivot_to, yaw):
    """``points`` ``(M, ..., 3)`` turned by ``yaw`` ``(M,)`` about the vertical through ``pivot_from``
    ``(M, 3)`` and carried onto ``pivot_to`` ``(M, 3)``."""
    shape = (points.shape[0],) + (1,) * (points.dim() - 2) + (3,)
    quat = yaw_quaternion(yaw).view(points.shape[0], *(1,) * (points.dim() - 2), 4).expand(*points.shape[:-1], 4)
    return quat_rotate(quat, points - pivot_from.view(shape)) + pivot_to.view(shape)


def move_quats(quats, yaw):
    """``quats`` ``(M, ..., 4)`` turned by ``yaw`` ``(M,)`` about the vertical (q' = q_yaw q)."""
    quat = yaw_quaternion(yaw).view(quats.shape[0], *(1,) * (quats.dim() - 2), 4).expand_as(quats)
    return normalize_canonical_quaternion(quat_multiply(quat, quats))


def anchor(weight, cube_from, cube_to, cube_yaw, basin_from, basin_to, basin_yaw, approach=None):
    """``(pivot_from, pivot_to, yaw)`` of the re-anchoring at blend ``weight`` ``(M,)`` between the cube's
    anchor and the basin's (each pivot ``(M, 3)``, yaw ``(M,)``), the cube's anchor itself taken
    ``approach`` ``(M,)`` of the way from none (None: all the way)."""
    if approach is not None:
        cube_to = torch.lerp(cube_from, cube_to, approach.unsqueeze(-1))
        cube_yaw = cube_yaw * approach
    w = weight.unsqueeze(-1)
    return (torch.lerp(cube_from, basin_from, w), torch.lerp(cube_to, basin_to, w),
            torch.lerp(cube_yaw, basin_yaw, weight))


# ---------------------------------------------------------------- the environment's state


REVERSE_FLAGS = ("reversing", "returning", "reversal_done", "home_timed_out", "home_timeout_terminated")
REVERSE_COUNTERS = ("reverse_steps", "home_steps")


class StepRewind:
    """The per-env state of the Step rewind for a BimanualObjectImitationEnv with basin_cube; the
    environment calls it from its Phase hooks and its ``ref`` (object_imitation_env.py)."""

    def __init__(self, env):
        cfg, reference, device = env.cfg, env.reference, env.device
        self.env, self.cfg, self.reference = env, cfg, reference
        basin, cube = reference.object_pose, reference.cube_pose
        relative = cube_in_basin_frame(cube[:, :3], basin[:, :3], basin[:, 3:7])
        inside = cube_in_basin(relative)
        # The cube in the basin: the run of frames that reaches the Reference's end (else the longest).
        window = longest_run(inside)
        if window is None:
            raise ValueError("the cube is never in the basin in the Reference")
        start = int(window[0])
        if bool(inside[-1]):
            start = int(reference.last_index)
            while start > 0 and bool(inside[start - 1]):
                start -= 1
            window = (start, int(reference.last_index))
        self.detect_start = window[0] if cfg.rewind_detect_start_frame is None else int(cfg.rewind_detect_start_frame)
        self.detect_end = window[1] if cfg.rewind_detect_end_frame is None else int(cfg.rewind_detect_end_frame)
        self.release = (settle_frame(relative, reference.dt, window[0], cfg.rewind_rest_speed_m_s, cfg.rewind_rest_steps)
                        if cfg.rewind_release_frame is None else int(cfg.rewind_release_frame))
        lifted = (cube[:, 2] - cube[0, 2] > LIFT_HEIGHT_M).nonzero()
        self.carry_start = int(lifted[0]) if len(lifted) else 0
        tips = (reference.fingertips - cube[:, None, None, :3]).norm(dim=-1).mean(dim=-1)        # (T, 2)
        grasped = (tips < GRASP_DISTANCE_M).all(dim=1).nonzero()
        self.grasp = min(int(grasped[0]) if len(grasped) else self.carry_start, self.carry_start)
        if not 0 < self.grasp <= self.carry_start < self.release:
            raise ValueError(f"the cube's grasp {self.grasp}, lift-off {self.carry_start} and release {self.release} "
                             "are not in order")
        self.lift = lift_window(basin[:, 2])
        self.peak = int(torch.argmax(basin[:, 2]))
        self.removal_min = self.lift[0] + FAILURE_START_MARGIN_FRAMES
        self.removal_max = self.peak
        if self.removal_min > self.removal_max:
            raise ValueError(f"empty removal window [{self.removal_min}, {self.removal_max}]")
        # The first frame's targets and the re-anchoring's pivots in the Reference.
        self.box_centre = cube[0, :2].clone()
        self.cube_start = cube[0, :3].clone()
        self.cube_start_yaw = float(yaw_of(normalize_canonical_quaternion(cube[0, 3:7])))
        self.basin_start = basin[0, :3].clone()
        self.basin_start_yaw = float(yaw_of(normalize_canonical_quaternion(basin[0, 3:7])))
        self.start_keypoints = reference.palm_keypoints[0]                                     # (2, 4, 3)
        # The return mode: the Set-down (ADR 0004) or the Reversal and the Return home (ADR 0006).
        if cfg.rewind_mode not in ("setdown", "reverse"):
            raise ValueError(f"rewind_mode {cfg.rewind_mode!r}: 'setdown' or 'reverse'")
        self.reverse = cfg.rewind_mode == "reverse"
        self.stop_frame = None
        if self.reverse:
            self.handle_frames = handle_approach_frames(reference_grip_distance(reference, self.lift), self.lift[0],
                                                        cfg.rewind_reverse_grip_distance_m)
            self.stop_frame = (min(self.handle_frames) - int(cfg.rewind_reverse_stop_margin_frames)
                               if cfg.rewind_reverse_stop_frame is None else int(cfg.rewind_reverse_stop_frame))
            if int(cfg.rewind_reverse_speed) < 1:
                raise ValueError(f"rewind_reverse_speed {cfg.rewind_reverse_speed}: at least 1 frame per step")
            if not 0 <= self.stop_frame < self.removal_min:
                raise ValueError(f"the Reversal's stop frame {self.stop_frame} is not before the removals "
                                 f"[{self.removal_min}, {self.removal_max}]")

        n = env.num_envs
        flags = ("allowed", "removed", "failure_start", "awaiting", "setdown", "rewound", "entered", "exited",
                 "cube_lost", "timed_out", "exited_now", "removed_now", "lost_terminated", "timeout_terminated",
                 "mid_removal", "stage_a", "stage_a_now", "restart_start")
        for name in flags:
            setattr(self, name, torch.zeros(n, dtype=torch.bool, device=device))
        for name in ("out_steps", "rest_steps", "awaiting_steps", "setdown_steps", "setdown_total", "stage_a_steps"):
            setattr(self, name, torch.zeros(n, dtype=torch.long, device=device))
        self.removal_frame = torch.full((n,), -1, dtype=torch.long, device=device)   # -1: none pending
        self.removed_at = torch.full((n,), -1, dtype=torch.long, device=device)      # the frame of the removal
        self.cube_rest = torch.zeros((n, 3), device=device)                          # where the cube came to rest
        # A Restart initialization's cube: x, y, z [m] and its (unfolded) yaw [rad].
        self.restart_cube = torch.zeros((n, 4), device=device)
        # The re-anchoring after the exit: the cube's (pivot from the Reference's start onto its rest
        # position, folded yaw) and the basin's (its first frame onto where it was set down, yaw).
        self.cube_to = self.cube_start.expand(n, 3).clone()
        self.cube_yaw = torch.zeros(n, device=device)
        self.basin_to = self.basin_start.expand(n, 3).clone()
        self.basin_yaw = torch.zeros(n, device=device)
        # The Hands' joints at the exit, the start of the hand targets' blend (rewind_exit_grace_frames).
        self.exit_hand_q = torch.zeros((n, 2, reference.q.shape[-1] - limbs.NUM_ARM), device=device)
        # rewind_mode "reverse": the Reversal and the Return home (all False / 0 in "setdown").
        for name in REVERSE_FLAGS:
            setattr(self, name, torch.zeros(n, dtype=torch.bool, device=device))
        for name in REVERSE_COUNTERS:
            setattr(self, name, torch.zeros(n, dtype=torch.long, device=device))
        self.reversal_start = torch.full((n,), -1, dtype=torch.long, device=device)   # the frame it began at
        # The Hands' palm speed (N, 2) [m/s]: the palm keypoints' RMS displacement since the previous step over
        # the step (inf on an episode's first step); the keypoints it was measured from.
        self.palm_speed = torch.full((n, 2), math.inf, device=device)
        self.previous_keypoints = torch.zeros((n, 2) + tuple(self.start_keypoints.shape[1:]), device=device)
        self.keypoints_valid = torch.zeros(n, dtype=torch.bool, device=device)
        # The state at the Return home's exit and at a Restart initialization (the larger Hand's): palm
        # keypoint RMS error [m] to the first frame, palm speed [m/s], hand-joint RMS error [rad].
        for name in ("home_exit_palm", "home_exit_speed", "home_exit_hand", "restart_palm", "restart_hand"):
            setattr(self, name, torch.zeros(n, device=device))
        print(f"[rewind] cube in the basin from frame {self.detect_start} to {self.detect_end}, its lift-off "
              f"{self.carry_start} (grasp {self.grasp}), release {self.release}; basin lift {self.lift[0]}-{self.lift[1]}, peak {self.peak}; "
              f"removals in [{self.removal_min}, {self.removal_max}]; box +-{cfg.rewind_cube_box_m} m about "
              f"{[round(v, 3) for v in self.box_centre.tolist()]}", flush=True)
        if self.reverse:
            print(f"[rewind] mode reverse: Reversal at {cfg.rewind_reverse_speed}x down to frame {self.stop_frame} "
                  f"(handles approached from {self.handle_frames} [left, right]), then a Return home of at most "
                  f"{cfg.rewind_home_steps} steps", flush=True)

    # ------------------------------------------------------------ helpers

    @property
    def training(self):
        """Training perturbations (Failure-state and Restart initializations, mid-episode removals) apply."""
        return self.cfg.rsi_start_index is None

    def cube_untracked(self):
        """``(N,)`` bool: the cube's rewards and termination are off (awaited at rest, in the Set-down, the
        Reversal or the Return home)."""
        if self.reverse:
            return self.awaiting | self.reversing | self.returning
        return self.awaiting | self.setdown

    def suspended(self):
        """``(N,)`` bool: the Reference is suspended (the Set-down; the Return home)."""
        if self.reverse:
            return self.returning
        return self.setdown

    def following(self):
        """``(N,)`` the frame the Reference's feed-forward actions aim at next (rewind_mode "reverse"): the
        Reversal's next frame, the stop frame in a Return home, else the next frame."""
        index = self.env.reference_index
        forward = (index + 1).clamp(max=self.reference.last_index)
        backward = reverse_index(index, self.cfg.rewind_reverse_speed, self.stop_frame)
        return torch.where(self.reversing, backward, torch.where(self.returning, index, forward))

    # ------------------------------------------------------------ the Reference as each env reads it

    def ref(self, key, index, env_ids=None):
        """The Reference's ``key`` at ``index`` for ``env_ids``: its first frame in a Set-down, re-anchored
        after the exit."""
        values = getattr(self.reference, key)
        index = torch.as_tensor(index, device=values.device)
        ids = slice(None) if env_ids is None else env_ids
        setdown, rewound = self.setdown[ids], self.rewound[ids]
        if index.dim() != 1 or index.shape[0] != setdown.shape[0]:
            return values[index]
        if self.reverse:
            # The Return home reads the first frame; the Reversal its own frame, its velocities reversed.
            returning, reversing = self.returning[ids], self.reversing[ids]
            index = torch.where(returning, torch.zeros_like(index), index)
            out = values[index]
            if key in REVERSED_KEYS and bool((returning | reversing).any()):
                scale = torch.where(reversing, -float(self.cfg.rewind_reverse_speed), 1.0)
                scale = torch.where(returning, 0.0, scale).to(out.dtype)
                out = out * scale.view(-1, *(1,) * (out.dim() - 1))
        else:
            index = torch.where(setdown, torch.zeros_like(index), index)
            out = values[index]
        if key == "q" and self.cfg.rewind_exit_grace_frames > 0 and bool(rewound.any()):
            # The hand-joint targets blend from the Hands' joints at the exit to the Reference's.
            weight = (index.float() / self.cfg.rewind_exit_grace_frames).clamp(0.0, 1.0).view(-1, 1, 1)
            hand = torch.lerp(self.exit_hand_q[ids], out[..., limbs.NUM_ARM:], weight)
            out = out.clone()
            out[..., limbs.NUM_ARM:] = torch.where(rewound.view(-1, 1, 1), hand, out[..., limbs.NUM_ARM:])
            return out
        if not (key in POINT_KEYS or key in POSE_KEYS or key in VELOCITY_KEYS or key == "palm_quat"):
            return out
        if not bool(rewound.any()):
            return out
        blend = self.cfg.rewind_blend_anchors
        if key in ("object_pose", "object_velocity"):
            weight = torch.ones_like(index, dtype=torch.float32)
        else:
            weight = blend_weight(index, self.carry_start, self.release, blend)
        cube_from = self.cube_start.expand(len(index), 3)
        basin_from = self.basin_start.expand(len(index), 3)
        pivot_from, pivot_to, yaw = anchor(weight, cube_from, self.cube_to[ids], self.cube_yaw[ids], basin_from,
                                           self.basin_to[ids], self.basin_yaw[ids],
                                           # The Hands start where the exit left them; the cube is where it rests.
                                           approach_weight(index, self.grasp, blend) if key in HAND_KEYS else None)
        if key in POINT_KEYS:
            moved = move_points(out, pivot_from, pivot_to, yaw)
        elif key in POSE_KEYS:
            moved = torch.cat((move_points(out[:, :3], pivot_from, pivot_to, yaw), move_quats(out[:, 3:7], yaw)), dim=-1)
        elif key == "palm_quat":
            moved = move_quats(out, yaw)
        else:
            quat = yaw_quaternion(yaw)
            moved = torch.cat((quat_rotate(quat, out[:, :3]), quat_rotate(quat, out[:, 3:6])), dim=-1)
        mask = rewound.view(-1, *(1,) * (out.dim() - 1))
        return torch.where(mask, moved, out)

    # ------------------------------------------------------------ reset

    def clear(self, env_ids):
        """Forget the previous episode of ``env_ids`` (before the reset reads the Reference)."""
        for name in ("allowed", "removed", "failure_start", "awaiting", "setdown", "rewound", "entered", "exited",
                     "cube_lost", "timed_out", "exited_now", "removed_now", "lost_terminated", "timeout_terminated",
                     "mid_removal", "stage_a", "stage_a_now", "out_steps", "rest_steps", "awaiting_steps", "setdown_steps",
                     "setdown_total", "stage_a_steps", "restart_start"):
            getattr(self, name)[env_ids] = 0
        self.restart_cube[env_ids] = 0.0
        self.removal_frame[env_ids] = -1
        self.removed_at[env_ids] = -1
        self.cube_rest[env_ids] = 0.0
        self.cube_to[env_ids] = self.cube_start
        self.cube_yaw[env_ids] = 0.0
        self.basin_to[env_ids] = self.basin_start
        self.basin_yaw[env_ids] = 0.0
        self.exit_hand_q[env_ids] = 0.0
        for name in REVERSE_FLAGS + REVERSE_COUNTERS:
            getattr(self, name)[env_ids] = 0
        self.reversal_start[env_ids] = -1
        self.palm_speed[env_ids] = math.inf
        self.keypoints_valid[env_ids] = False
        for name in ("home_exit_palm", "home_exit_speed", "home_exit_hand", "restart_palm", "restart_hand"):
            getattr(self, name)[env_ids] = 0.0

    def choose_start(self, env_ids, start):
        """Failure-state initialization: a share of the training resets starts at a lifted frame with the
        cube on the Table (teleported in reset()). Restart initialization: a share of the other resets at
        frame 0 (restart_choice) starts as an exit leaves an episode (_restart; the cube teleported in reset())."""
        self.clear(env_ids)
        count = len(env_ids)
        failure = torch.zeros(count, dtype=torch.bool, device=start.device)
        if self.training and self.cfg.rewind_failure_start_probability > 0.0:
            failure = torch.rand(count, device=start.device) < self.cfg.rewind_failure_start_probability
            frames = torch.randint(self.removal_min, self.removal_max + 1, (count,), device=start.device)
            start = torch.where(failure, frames, start)
        self.failure_start[env_ids] = failure
        restart = self.restart_choice(start, failure)
        if bool(restart.any()):
            start = torch.where(restart, torch.zeros_like(start), start)
            self._restart(env_ids[restart])
        return start

    def restart_choice(self, start, failure):
        """``(count,)`` bool: the resets starting at ``start`` (``failure``: Failure-state initializations)
        that become Restart initializations: every one but the Failure-state ones with rewind_restart_start
        (evaluation); in training, of those at frame 0 and not Failure-state ones, rewind_restart_start_fraction."""
        cfg = self.cfg
        if cfg.rewind_restart_start:
            return ~failure
        if not (self.training and cfg.rewind_restart_start_fraction > 0.0):
            return torch.zeros_like(failure)
        draw = torch.rand(len(start), device=start.device) < cfg.rewind_restart_start_fraction
        return (start == 0) & ~failure & draw

    def _restart(self, ids):
        """Restart initialization of envs ``ids`` (from choose_start, before the reset reads the Reference):
        the cube's pose drawn as a removal draws it (the basin and the Hand bases at the first frame), the
        Reference re-anchored as an exit re-anchors it (the basin at its first frame), the Hands' joints
        at the "exit" the first frame's. reset() puts the cube there."""
        count = len(ids)
        device = self.env.device
        palms = self.reference.palm_position[0, :, :2].to(device).expand(count, 2, 2)
        pose, yaw = self._sample_cube_pose(count, self.basin_start[:2].expand(count, 2), palms)
        self.restart_start[ids] = True
        self.restart_cube[ids] = torch.cat((pose[:, :3], yaw.unsqueeze(1)), dim=1)
        # The cube lies flat with this yaw: the Object symmetry closest to the Reference's first frame is
        # its yaw folded about the Reference's (what _exit reads from env.cube_pose()).
        hand_q = self.reference.q[0, :, limbs.NUM_ARM:].to(device).expand(count, -1, -1)
        self._reanchor(ids, pose[:, :3], fold_yaw(yaw - self.cube_start_yaw), self.basin_start.expand(count, 3),
                       torch.zeros(count, device=device), hand_q)

    def initial_joints(self, env_ids, q, dq):
        """The joints ``q`` and velocities ``dq`` ``(count, 2, 26)`` the episodes of ``env_ids`` start with (the
        Reference's at their start frames; the environment's reset starts the drive targets, the previous
        targets and the hand actions at them): a Restart initialization's perturbed when any of
        rewind_restart_arm_noise_rad, rewind_restart_hand_noise_rad, rewind_restart_joint_velocity_std is > 0
        (each arm and hand joint plus a Gaussian of that std, clipped to the joint limits; every velocity a
        Gaussian of the velocity std, 0: at rest), the exit's hand-joint blend starting at the perturbed
        Hands. Records the start state of every Restart initialization (restart_palm, restart_hand)."""
        restart = self.restart_start[env_ids]
        if not bool(restart.any()):
            return q, dq
        cfg, env = self.cfg, self.env
        ids = env_ids[restart]
        arm, hand = float(cfg.rewind_restart_arm_noise_rad), float(cfg.rewind_restart_hand_noise_rad)
        velocity = float(cfg.rewind_restart_joint_velocity_std)
        if arm > 0.0 or hand > 0.0 or velocity > 0.0:
            count, joints = len(ids), q.shape[-1]
            std = torch.full((joints,), hand, device=q.device)
            std[:limbs.NUM_ARM] = arm
            noisy = q[restart] + std * torch.randn((count, q.shape[1], joints), device=q.device)
            noisy = torch.maximum(torch.minimum(noisy, env.joint_upper), env.joint_lower)
            q, dq = q.clone(), dq.clone()
            q[restart] = noisy
            dq[restart] = velocity * torch.randn((count, q.shape[1], joints), device=q.device)
            self.exit_hand_q[ids] = noisy[..., limbs.NUM_ARM:].to(self.exit_hand_q.dtype)
        start = q[restart]
        position, quat = env.palm_pose_of(start[..., :limbs.NUM_ARM])
        keypoints = palm_keypoints(position, normalize_canonical_quaternion(quat))
        self.restart_palm[ids] = (keypoints - self.start_keypoints).square().sum(-1).mean(-1).sqrt().amax(dim=1)
        first = self.reference.q[0, :, limbs.NUM_ARM:].to(q.device)
        self.restart_hand[ids] = (start[..., limbs.NUM_ARM:] - first).square().mean(-1).sqrt().amax(dim=1)
        return q, dq

    def reset(self, env_ids, start):
        """After the environment put the Objects where the Reference has them at ``start``: the
        Failure-state and Restart initializations' cubes onto the Table, and the mid-episode removals
        scheduled (none after a Restart initialization)."""
        cfg, device = self.cfg, self.env.device
        count = len(env_ids)
        frame = torch.full((count,), -1, dtype=torch.long, device=device)
        if cfg.rewind_removal_frame is not None:
            frame.fill_(int(cfg.rewind_removal_frame))
        elif self.training and cfg.rewind_removal_probability > 0.0:
            uniform = torch.randint(self.removal_min, self.removal_max + 1, (count,), device=device)
            chosen = (start < self.lift[0]) & (torch.rand(count, device=device) < cfg.rewind_removal_probability)
            frame = torch.where(chosen & ~self.failure_start[env_ids], uniform, frame)
        # A Restart initialization is a post-exit episode: no removal (the GR1 guard's one per episode).
        frame = torch.where(self.restart_start[env_ids], -1, frame)
        self.removal_frame[env_ids] = frame
        failure = env_ids[self.failure_start[env_ids]]
        if len(failure):
            basin = self.env.ref("object_pose", start, env_ids)[self.failure_start[env_ids], :2]
            palms = self.env.ref("palm_position", start, env_ids)[self.failure_start[env_ids], :, :2]
            self._remove(failure, basin, palms, start[self.failure_start[env_ids]])
        restart = env_ids[self.restart_start[env_ids]]
        if len(restart):
            cube = self.restart_cube[restart]
            self.env.write_cube_pose(restart, torch.cat((cube[:, :3], yaw_quaternion(cube[:, 3])), dim=-1))

    def _sample_cube_pose(self, count, basin_xy, palm_xy):
        """``(pose (count, 7), yaw (count,))``: cube poses on the Table (resting flat, uniform yaw) about the
        Reference's cube start (rewind_cube_offset_std_m, inside rewind_cube_box_m) clear of the basin's
        first-frame footprint, the basin (``basin_xy`` ``(count, 2)``) and the Hand bases (``palm_xy``
        ``(count, 2, 2)``)."""
        cfg, device = self.cfg, self.env.device
        exclusions = [(self.basin_start[:2].expand(count, 2), BASIN_CLEARANCE_M), (basin_xy, BASIN_CLEARANCE_M),
                      (palm_xy[:, 0], HAND_CLEARANCE_M), (palm_xy[:, 1], HAND_CLEARANCE_M)]
        xy = sample_cube_xy(count, self.box_centre, cfg.rewind_cube_offset_std_m, cfg.rewind_cube_box_m, exclusions,
                            device=device)
        yaw = (torch.rand(count, device=device) * 2.0 - 1.0) * math.pi
        pose = torch.cat((xy, torch.full((count, 1), float(self.cube_start[2]), device=device), yaw_quaternion(yaw)),
                         dim=-1)
        return pose, yaw

    def _remove(self, ids, basin_xy, palm_xy, frames):
        """Teleport the cube of envs ``ids`` onto the Table (resting flat, random yaw, at rest) clear of the
        basin (``basin_xy`` ``(M, 2)``, where it is now) and the Hand bases (``palm_xy`` ``(M, 2, 2)``); the
        removal is the environment's, so a Step rewind may follow."""
        pose, _ = self._sample_cube_pose(len(ids), basin_xy, palm_xy)
        self.env.write_cube_pose(ids, pose)
        self.allowed[ids] = True
        self.removed[ids] = True
        self.removed_now[ids] = True
        self.awaiting[ids] = True
        self.awaiting_steps[ids] = 0
        self.rest_steps[ids] = 0
        self.removed_at[ids] = frames
        self.removal_frame[ids] = -1

    # ------------------------------------------------------------ one step

    def advance(self):
        """Advance the Phase one step (frozen in a Set-down), make the due removals, and update the cube
        out detector, the wait for the cube at rest, the Set-downs and their exits (at the top of the
        step's dones, before the rewards)."""
        env, cfg = self.env, self.cfg
        index = env.reference_index
        if self.reverse:
            # A Reversal at its stop frame becomes a Return home; then the Phase steps (back, held, on).
            stopped = self.reversing & (index <= self.stop_frame)
            self._begin_home(stopped)
            index.copy_(self.following())
        else:
            index.copy_(torch.where(self.setdown, index, (index + 1).clamp(max=env.reference.last_index)))
        self.removed_now.zero_()
        self.exited_now.zero_()
        self.stage_a_now.zero_()
        due = (self.removal_frame >= 0) & (index >= self.removal_frame) & ~self.removed & ~self.setdown \
            & ~self.rewound
        if bool(due.any()):
            ids = due.nonzero().squeeze(1)
            palm_position, _ = env.palm_pose()
            self._remove(ids, env.object_pose()[0][ids, :2], palm_position[ids, :, :2], index[ids])
            self.mid_removal[ids] = True

        cube_position, _, cube_velocity = env.cube_state()
        basin_position, basin_quat = env.object_pose()
        relative = cube_in_basin_frame(cube_position, basin_position, basin_quat)
        detecting = (index >= self.detect_start) & (index <= self.detect_end) & ~self.cube_untracked()
        self.out_steps = torch.where(detecting & cube_out(relative), self.out_steps + 1, 0)
        out = self.out_steps >= env.cfg.grace_steps
        # GR1: only an environment-made removal (or any, in evaluation) may be awaited, once per episode.
        used = self.entered | self.rewound | self.removed
        may_rewind = (self.allowed | cfg.rewind_any_removal) & ~used
        self.cube_lost = out & ~may_rewind
        begin = out & may_rewind
        self.awaiting |= begin
        self.awaiting_steps = torch.where(begin, 0, self.awaiting_steps)
        self.removed |= begin
        self.removed_at = torch.where(begin, index, self.removed_at)
        self.out_steps = torch.where(begin, 0, self.out_steps)

        # The awaited cube at rest: the Set-down starts inside the box, the episode ends outside it.
        resting = resting_on_table(cube_position, cube_velocity.norm(dim=-1), cfg.rewind_rest_height_tolerance_m,
                                   cfg.rewind_rest_speed_m_s)
        self.rest_steps = torch.where(self.awaiting & resting, self.rest_steps + 1, 0)
        self.awaiting_steps += self.awaiting.long()
        at_rest = self.awaiting & (self.rest_steps >= cfg.rewind_rest_steps)
        reachable = in_box(cube_position[:, :2], self.box_centre, cfg.rewind_cube_box_m) \
            & ~under_basin(cube_position[:, :2], self.basin_start[:2].unsqueeze(0))
        enter = at_rest & reachable
        never = self.awaiting & ~at_rest & (self.awaiting_steps >= cfg.rewind_setdown_steps)
        self.cube_lost = self.cube_lost | (at_rest & ~reachable) | never
        self.awaiting &= ~at_rest
        self.cube_rest = torch.where(at_rest.unsqueeze(1), cube_position, self.cube_rest)
        if self.reverse:
            self._advance_reverse(enter, cube_position, basin_position, basin_quat)
            return
        self.setdown |= enter
        self.entered |= enter
        self.setdown_steps = torch.where(enter, 0, self.setdown_steps)
        if bool(enter.any()):
            self._reset_violations(enter)

        # The Set-down: its exit, its time limit, and the cube leaving the box.
        in_setdown = self.setdown & ~enter
        self.setdown_steps += in_setdown.long()
        self.setdown_total += self.setdown.long()
        left_box = self.setdown & ~in_box(cube_position[:, :2], self.box_centre, cfg.rewind_cube_box_m)
        self.cube_lost = self.cube_lost | left_box
        if cfg.rewind_staged_exit:
            # Stage A (basin down and released) is recorded once; stage B (A still holding, Hands home) exits.
            stage_a = in_setdown & ~left_box & self.stage_a_condition(basin_position, basin_quat)
            first = stage_a & ~self.stage_a
            self.stage_a |= stage_a
            self.stage_a_now = first
            self.stage_a_steps = torch.where(first, self.setdown_total, self.stage_a_steps)
            if cfg.rewind_exit_from_latch:
                # B from A's latch: the basin still placed, the Hands home and off the bars.
                exit_ = in_setdown & ~left_box & self.stage_a & self.basin_placed(basin_position, basin_quat) \
                    & self.hands_home() & self.bars_clear(basin_position, basin_quat)
            else:
                exit_ = stage_a & self.hands_home()
        else:
            exit_ = in_setdown & ~left_box & self.exit_condition(basin_position, basin_quat)
        self.timed_out = in_setdown & ~exit_ & (self.setdown_steps >= cfg.rewind_setdown_steps)
        if bool(exit_.any()):
            self._exit(exit_, cube_position, basin_position, basin_quat)
        self.lost_terminated |= self.cube_lost
        self.timeout_terminated |= self.timed_out

    def _begin_home(self, mask):
        """The Reversal of ``mask`` reached its stop frame: the Return home begins."""
        self.reversing &= ~mask
        self.returning |= mask
        self.reversal_done |= mask
        self.home_steps = torch.where(mask, 0, self.home_steps)
        if bool(mask.any()):
            # Its targets jump to the first frame and its palm, hand-joint and Object terminations are off.
            self._reset_violations(mask)

    def _advance_reverse(self, enter, cube_position, basin_position, basin_quat):
        """rewind_mode "reverse": the Reversal starts where the cube came to rest (``enter``), at the
        Phase's frame (a Return home at once when it is not after the stop frame); the Return home's exit,
        its time limit, and the cube leaving the box."""
        cfg, index = self.cfg, self.env.reference_index
        keypoints = self._update_palm_speed()
        self.entered |= enter
        self.reversal_start = torch.where(enter, index, self.reversal_start)
        self.reversing |= enter & (index > self.stop_frame)
        self._begin_home(enter & (index <= self.stop_frame))
        if bool(enter.any()):
            self._reset_violations(enter)
        self.reverse_steps += self.reversing.long()
        self.home_steps += self.returning.long()
        left_box = (self.reversing | self.returning) & ~in_box(cube_position[:, :2], self.box_centre,
                                                               cfg.rewind_cube_box_m)
        self.cube_lost = self.cube_lost | left_box
        palm_error, hand_error = self.palm_errors(keypoints), self.hand_errors()
        exit_ = self.returning & ~left_box & self.home_reached(palm_error, hand_error)
        self.home_timed_out = self.returning & ~exit_ & (self.home_steps >= cfg.rewind_home_steps)
        if bool(exit_.any()):
            self.home_exit_palm = torch.where(exit_, palm_error.amax(dim=1), self.home_exit_palm)
            self.home_exit_speed = torch.where(exit_, self.palm_speed.amax(dim=1), self.home_exit_speed)
            self.home_exit_hand = torch.where(exit_, hand_error.amax(dim=1), self.home_exit_hand)
            self._exit(exit_, cube_position, basin_position, basin_quat)
        self.lost_terminated |= self.cube_lost
        self.home_timeout_terminated |= self.home_timed_out

    def home_reached(self, palm_error=None, hand_error=None):
        """``(N,)`` bool: both Hands' palm keypoints (RMS, ``palm_error`` ``(N, 2)``) within rewind_home_palm_m and
        hand joints (RMS, ``hand_error`` ``(N, 2)``) within rewind_home_hand_rad of the first frame (None: measured
        now); with rewind_home_still_m_s, both Hands' palm_speed under it too."""
        cfg = self.cfg
        palm_error = self.palm_errors() if palm_error is None else palm_error
        hand_error = self.hand_errors() if hand_error is None else hand_error
        reached = (palm_error < cfg.rewind_home_palm_m).all(dim=1) & (hand_error < cfg.rewind_home_hand_rad).all(dim=1)
        if cfg.rewind_home_still_m_s is not None:
            reached &= (self.palm_speed < float(cfg.rewind_home_still_m_s)).all(dim=1)
        return reached

    def palm_keypoints_now(self):
        """``(N, 2, 4, 3)`` both Hands' palm keypoints where the Hands are now."""
        palm_position, palm_quat = self.env.palm_pose()
        return palm_keypoints(palm_position, palm_quat)

    def _update_palm_speed(self):
        """Measure palm_speed from the palm keypoints now and at the previous step (inf on an episode's first
        step, whose previous keypoints are the last episode's); returns the keypoints now."""
        keypoints = self.palm_keypoints_now()
        moved = (keypoints - self.previous_keypoints).square().sum(-1).mean(-1).sqrt()          # (N, 2)
        self.palm_speed = torch.where(self.keypoints_valid.unsqueeze(1), moved / float(self.reference.dt),
                                      torch.full_like(moved, math.inf))
        self.previous_keypoints = keypoints.clone()
        self.keypoints_valid.fill_(True)
        return keypoints

    def exit_condition(self, basin_position, basin_quat):
        """``(N,)`` bool: the basin back at its first-frame pose at rest, both Hands at their first-frame poses
        (with the staged exit: stage A's conditions and both Hands home; from A's latch: stage A latched,
        the basin placed, both Hands home and off the bars)."""
        if self.cfg.rewind_staged_exit:
            if self.cfg.rewind_exit_from_latch:
                return self.stage_a & self.basin_placed(basin_position, basin_quat) & self.hands_home() \
                    & self.bars_clear(basin_position, basin_quat)
            return self.stage_a_condition(basin_position, basin_quat) & self.hands_home()
        return self.basin_down(basin_position, basin_quat) & self.hands_home()

    def basin_down(self, basin_position, basin_quat):
        """``(N,)`` bool: the basin within the exit's tolerance of its first-frame position, tilted less than
        rewind_exit_tilt_rad from it, slower than rewind_exit_still_m_s."""
        cfg, env = self.cfg, self.env
        tolerance = cfg.object_position_threshold_m if cfg.rewind_exit_object_m is None else cfg.rewind_exit_object_m
        near = (basin_position - self.basin_start).norm(dim=-1) < tolerance
        up = torch.zeros_like(basin_position)
        up[:, 2] = 1.0
        start_up = quat_rotate(normalize_canonical_quaternion(self.reference.object_pose[0, 3:7]).expand_as(basin_quat), up)
        tilt = torch.acos((quat_rotate(basin_quat, up) * start_up).sum(-1).clamp(-1.0, 1.0))
        still = env.object_linear_velocity().norm(dim=-1) < cfg.rewind_exit_still_m_s
        return near & (tilt < cfg.rewind_exit_tilt_rad) & still

    def palm_errors(self, keypoints=None):
        """``(N, 2)`` each Hand's palm keypoint RMS distance [m] to its first-frame keypoints (``keypoints``
        ``(N, 2, 4, 3)``; None: where the Hands are now)."""
        keypoints = self.palm_keypoints_now() if keypoints is None else keypoints
        return (keypoints - self.start_keypoints).square().sum(-1).mean(-1).sqrt()

    def hands_home(self):
        """``(N,)`` bool: both Hands' palm keypoints within rewind_exit_palm_m of their first-frame poses."""
        return (self.palm_errors() < self.cfg.rewind_exit_palm_m).all(dim=1)

    def hand_errors(self):
        """``(N, 2)`` each Hand's hand-joint RMS error [rad] to the first frame."""
        q = self.env.q[..., limbs.NUM_ARM:]
        return (q - self.reference.q[0, :, limbs.NUM_ARM:].to(q.device)).square().mean(-1).sqrt()

    def bar_distances(self, basin_position=None, basin_quat=None):
        """``(N, 2, F)`` each fingertip's distance [m] to its Hand's grip bar (the basin where it is now)."""
        if basin_position is None:
            basin_position, basin_quat = self.env.object_pose()
        return fingertip_bar_distance(self.env.fingertips(), basin_position, basin_quat)

    def released(self, basin_position=None, basin_quat=None):
        """``(N, 2)`` bool: each Hand's hand joints within rewind_exit_hand_rad (RMS) of the first frame, or
        every fingertip of it farther than rewind_exit_release_m from its grip bar."""
        cfg = self.cfg
        open_ = self.hand_errors() < cfg.rewind_exit_hand_rad
        away = (self.bar_distances(basin_position, basin_quat) > cfg.rewind_exit_release_m).all(dim=-1)
        return open_ | away

    def bars_clear(self, basin_position=None, basin_quat=None):
        """``(N,)`` bool: each Hand's mean fingertip distance to its grip bar over rewind_exit_bar_clear_m."""
        distance = self.bar_distances(basin_position, basin_quat).mean(dim=-1)                 # (N, 2)
        return (distance > self.cfg.rewind_exit_bar_clear_m).all(dim=1)

    def basin_placed(self, basin_position, basin_quat):
        """``(N,)`` bool: the basin down (basin_down) with its origin within rewind_exit_height_m of its
        first-frame height."""
        low = (basin_position[:, 2] - self.basin_start[2]).abs() < self.cfg.rewind_exit_height_m
        return self.basin_down(basin_position, basin_quat) & low

    def stage_a_condition(self, basin_position, basin_quat):
        """``(N,)`` bool, the staged exit's stage A: the basin placed (basin_placed), and both Hands
        released."""
        return self.basin_placed(basin_position, basin_quat) & self.released(basin_position, basin_quat).all(dim=1)

    def _exit(self, mask, cube_position, basin_position, basin_quat):
        """Back to Phase 0, the Reference re-anchored to the cube's and the basin's poses now."""
        env = self.env
        self.setdown &= ~mask
        self.returning &= ~mask
        self.rewound |= mask
        self.exited |= mask
        self.exited_now = mask.clone()
        env.reference_index.copy_(torch.where(mask, torch.zeros_like(env.reference_index), env.reference_index))
        # The cube's orientation is the symmetry closest to the Reference's at frame 0 (cube_pose(), now
        # that the Phase is 0 and the Reference not yet re-anchored): its yaw, folded.
        _, cube_quat = env.cube_pose()
        ids = mask.nonzero().squeeze(1)
        cube_yaw = fold_yaw(yaw_of(cube_quat[ids]) - self.cube_start_yaw)
        basin_yaw = wrap_angle(yaw_of(basin_quat[ids]) - self.basin_start_yaw)
        self._reanchor(ids, cube_position[ids], cube_yaw, basin_position[ids], basin_yaw,
                       env.q[ids][..., limbs.NUM_ARM:])
        self._reset_violations(mask)

    def _reanchor(self, ids, cube_position, cube_yaw, basin_position, basin_yaw, hand_q):
        """The Reference of envs ``ids`` read re-anchored from now on (planar): step 1 to the cube at
        ``cube_position`` ``(M, 3)`` turned by ``cube_yaw`` ``(M,)`` (folded) from the Reference's first frame,
        step 2 to the basin at ``basin_position`` turned by ``basin_yaw``; the hand-joint targets blend
        (rewind_exit_grace_frames) from ``hand_q`` ``(M, 2, H)``. Shared by the exit and the Restart
        initialization."""
        planar = torch.tensor([1.0, 1.0, 0.0], device=cube_position.device)
        self.rewound[ids] = True
        self.cube_to[ids] = self.cube_start + (cube_position - self.cube_start) * planar
        self.cube_yaw[ids] = cube_yaw.to(self.cube_yaw.dtype)
        self.basin_to[ids] = self.basin_start + (basin_position - self.basin_start) * planar
        self.basin_yaw[ids] = basin_yaw.to(self.basin_yaw.dtype)
        self.exit_hand_q[ids] = hand_q.to(self.exit_hand_q.dtype)

    def _reset_violations(self, mask):
        env = self.env
        for counter in (env.palm_violation_steps, env.hand_violation_steps, env.extra_violation_steps):
            counter.copy_(torch.where(mask, torch.zeros_like(counter), counter))

    # ------------------------------------------------------------ rewards, terminations, observations

    def setdown_std(self, nominal, setdown):
        """A reward Gaussian's width: ``nominal`` (returned as is) when ``setdown`` is None, else ``(N,)`` with
        ``setdown`` in the envs in a Set-down."""
        if setdown is None:
            return nominal
        return torch.where(self.setdown, float(setdown), float(nominal))

    def setdown_progress(self, basin_error, palm_error):
        """``(N,)`` the dense Set-down term (unweighted): 1 - clip(d / rewind_setdown_progress_scale_m, 0, 1), d
        the mean of the basin's position error ``(N,)`` and both Hands' palm keypoint errors ``(N, 2)`` to
        the first frame; 0 outside a Set-down. None when rewind_setdown_progress_weight is 0."""
        cfg = self.cfg
        if cfg.rewind_setdown_progress_weight <= 0.0:
            return None
        terms = [basin_error.unsqueeze(1), palm_error]
        if cfg.rewind_setdown_progress_hand:
            # The Hands' mean hand-joint RMS error, rewind_setdown_progress_hand_scale_rad of it counting as
            # rewind_setdown_progress_scale_m.
            hand = self.hand_errors().mean(dim=1, keepdim=True)
            terms.append(hand * (cfg.rewind_setdown_progress_scale_m / cfg.rewind_setdown_progress_hand_scale_rad))
        distance = torch.cat(terms, dim=1).mean(dim=1)
        progress = 1.0 - (distance / cfg.rewind_setdown_progress_scale_m).clamp(0.0, 1.0)
        return torch.where(self.setdown, progress, torch.zeros_like(progress))

    def setdown_release(self):
        """``(N,)`` the Set-down release term (unweighted): the Hands' mean (rewind_setdown_release_reduce
        "min": minimum) of clip(mean fingertip distance to the Hand's grip bar / rewind_exit_release_m, 0, 1),
        1 once released; 0 outside a Set-down and, rewind_setdown_release_gated, while the basin is farther
        than rewind_exit_object_m from its first-frame position. None when rewind_setdown_release_weight is 0."""
        cfg = self.cfg
        if cfg.rewind_setdown_release_weight <= 0.0:
            return None
        basin_position, basin_quat = self.env.object_pose()
        distance = self.bar_distances(basin_position, basin_quat).mean(dim=-1)                 # (N, 2)
        per_hand = (distance / cfg.rewind_exit_release_m).clamp(0.0, 1.0)
        if cfg.rewind_setdown_release_reduce == "min":
            release = per_hand.amin(dim=1)
        elif cfg.rewind_setdown_release_reduce == "mean":
            release = per_hand.mean(dim=1)
        else:
            raise ValueError(f"rewind_setdown_release_reduce {cfg.rewind_setdown_release_reduce!r}: 'mean' or 'min'")
        paid = self.setdown
        if cfg.rewind_setdown_release_gated:
            tolerance = cfg.object_position_threshold_m if cfg.rewind_exit_object_m is None else cfg.rewind_exit_object_m
            paid = paid & ((basin_position - self.basin_start).norm(dim=-1) < tolerance)
        return torch.where(paid, release, torch.zeros_like(release))

    def home_std(self, nominal, home):
        """A reward Gaussian's width ``(N,)``: ``home`` in a Return home, ``nominal`` elsewhere."""
        return torch.where(self.returning, float(home), float(nominal))

    def home_progress(self):
        """``(N,)`` the dense Return-home term (unweighted): 1 - clip(d / rewind_home_progress_scale_m, 0, 1),
        d the mean of both Hands' palm keypoint RMS errors to the first frame and the Hands' mean
        hand-joint RMS error times rewind_home_hand_scale_m_per_rad; 0 outside a Return home. None when
        rewind_home_progress_weight is 0."""
        cfg = self.cfg
        if cfg.rewind_home_progress_weight <= 0.0:
            return None
        hand = self.hand_errors().mean(dim=1, keepdim=True) * cfg.rewind_home_hand_scale_m_per_rad
        distance = torch.cat((self.palm_errors(), hand), dim=1).mean(dim=1)
        progress = 1.0 - (distance / cfg.rewind_home_progress_scale_m).clamp(0.0, 1.0)
        return torch.where(self.returning, progress, torch.zeros_like(progress))

    def event_reward(self):
        """``(N,)`` the one-time rewards this step: + rewind_exit_bonus where the exit fired, +
        rewind_stage_a_bonus where stage A latched, - rewind_timeout_penalty where the Set-down timed out;
        None when all three are 0."""
        cfg = self.cfg
        if cfg.rewind_exit_bonus == 0.0 and cfg.rewind_timeout_penalty == 0.0 and cfg.rewind_stage_a_bonus == 0.0:
            return None
        return (cfg.rewind_exit_bonus * self.exited_now.float() + cfg.rewind_stage_a_bonus * self.stage_a_now.float()
                - cfg.rewind_timeout_penalty * self.timed_out.float())

    def in_exit_grace(self):
        """``(N,)`` bool: within rewind_exit_grace_frames frames of a Step-rewind exit (the Phase restarted at 0)."""
        grace = self.cfg.rewind_exit_grace_frames
        if grace <= 0:
            return torch.zeros_like(self.rewound)
        return self.rewound & (self.env.reference_index < grace)

    def limb_violations(self, palm_violation, hand_violation):
        """``(N,)`` each: no palm or hand joint termination in a Set-down, a Return home or the exit's grace."""
        suspended = self.setdown | self.returning | self.in_exit_grace()
        return palm_violation & ~suspended, hand_violation & ~suspended

    def termination(self):
        if self.reverse:
            return self.cube_lost | self.home_timed_out
        return self.cube_lost | self.timed_out

    def observations(self):
        """``(N, 1)``: the Set-down bit; rewind_mode "reverse": ``(N, 2)``, the reversing and returning bits."""
        if self.reverse:
            return torch.stack((self.reversing.float(), self.returning.float()), dim=1)
        return self.setdown.float().unsqueeze(1)

    def metrics(self):
        if self.reverse:
            return {"rewind_reversing": self.reversing.float(), "rewind_returning": self.returning.float()}
        return {"rewind_setdown_active": self.setdown.float()}

    def extras(self):
        """Per-step state for the evaluation (scripts/evaluate.py) and its video."""
        return {"setdown": self.setdown.clone(), "awaiting": self.awaiting.clone(), "rewound": self.rewound.clone(),
                "setdown_steps": self.setdown_total.clone(), "cube_rest": self.cube_rest.clone(),
                "cube_lost": self.cube_lost.clone(), "setdown_timeout": self.timed_out.clone(),
                "removed_now": self.removed_now.clone(), "removed_at": self.removed_at.clone(),
                "exited_now": self.exited_now.clone(), "entered": self.entered.clone(), "stage_a": self.stage_a.clone(),
                # rewind_mode "reverse" (all False / 0 / -1 in "setdown").
                "reversing": self.reversing.clone(), "returning": self.returning.clone(),
                "reversal_done": self.reversal_done.clone(), "reverse_steps": self.reverse_steps.clone(),
                "home_steps": self.home_steps.clone(), "reversal_start": self.reversal_start.clone(),
                "home_timeout": self.home_timed_out.clone(),
                # Restart initialization: the episode began as an exit leaves one; its cube (x, y, z, yaw).
                "restart_start": self.restart_start.clone(), "restart_cube": self.restart_cube.clone(),
                # The state at the Return home's exit and at the Restart initialization (the larger Hand's).
                "palm_speed": self.palm_speed.clone(), "home_exit_palm": self.home_exit_palm.clone(),
                "home_exit_speed": self.home_exit_speed.clone(), "home_exit_hand": self.home_exit_hand.clone(),
                "restart_palm": self.restart_palm.clone(), "restart_hand": self.restart_hand.clone()}

    def log_episodes(self, done, early, log):
        if self.reverse:
            self._log_reverse(done, early, log)
            return
        log["Episode/rewind_entered_fraction"] = self.entered[done].float().mean()
        log["Episode/rewind_setdown_success_fraction"] = self.exited[done].float().mean()
        self._log_success(done, early, log)
        log["Episode/setdown_timeout_fraction"] = self.timeout_terminated[done].float().mean()
        log["Episode/cube_lost_termination_fraction"] = self.lost_terminated[done].float().mean()
        log["Episode/rewind_removal_fraction"] = self.mid_removal[done].float().mean()
        log["Episode/rewind_failure_start_fraction"] = self.failure_start[done].float().mean()
        exited = self.exited[done]
        if bool(exited.any()):
            log["Episode/rewind_setdown_steps"] = self.setdown_total[done][exited].float().mean()
        if self.cfg.rewind_staged_exit:
            stage_a = self.stage_a[done]
            log["Episode/rewind_stage_a_fraction"] = stage_a.float().mean()
            log["Episode/rewind_stage_b_fraction"] = exited.float().mean()
            if bool(stage_a.any()):
                log["Episode/rewind_stage_a_steps"] = self.stage_a_steps[done][stage_a].float().mean()
            if bool(exited.any()):
                log["Episode/rewind_stage_b_steps"] = self.setdown_total[done][exited].float().mean()

    def _log_success(self, done, early, log):
        """Of the episodes ending (``done``; ``early``: early terminations): rewound by an exit (removal,
        rewind, exit) then the (truncated) Reference's end reached; begun with a Restart initialization; begun
        with one and the Reference's end reached."""
        rewound, restart, finished = self.rewound[done], self.restart_start[done], ~early[done]
        log["Episode/rewind_success_fraction"] = (rewound & ~restart & finished).float().mean()
        log["Episode/rewind_restart_start_fraction"] = restart.float().mean()
        log["Episode/rewind_restart_success_fraction"] = (restart & finished).float().mean()
        if bool(restart.any()):
            # The state the Restart initializations started in (the larger Hand's errors to the first frame).
            log["Episode/rewind_restart_palm_m"] = self.restart_palm[done][restart].mean()
            log["Episode/rewind_restart_hand_rad"] = self.restart_hand[done][restart].mean()

    def _log_reverse(self, done, early, log):
        entered, reversal_done, exited = self.entered[done], self.reversal_done[done], self.exited[done]
        log["Episode/rewind_entered_fraction"] = entered.float().mean()
        log["Episode/rewind_reversal_done_fraction"] = reversal_done.float().mean()
        log["Episode/rewind_home_success_fraction"] = exited.float().mean()
        self._log_success(done, early, log)
        log["Episode/home_timeout_fraction"] = self.home_timeout_terminated[done].float().mean()
        log["Episode/cube_lost_termination_fraction"] = self.lost_terminated[done].float().mean()
        log["Episode/rewind_removal_fraction"] = self.mid_removal[done].float().mean()
        log["Episode/rewind_failure_start_fraction"] = self.failure_start[done].float().mean()
        if bool(entered.any()):
            log["Episode/rewind_reversal_steps"] = self.reverse_steps[done][entered].float().mean()
        if bool(reversal_done.any()):
            log["Episode/rewind_home_steps"] = self.home_steps[done][reversal_done].float().mean()
        if bool(exited.any()):
            # The state the Return home's exits left (the larger Hand's): what the restarted Reference starts from.
            log["Episode/rewind_home_exit_palm_m"] = self.home_exit_palm[done][exited].mean()
            log["Episode/rewind_home_exit_speed_m_s"] = self.home_exit_speed[done][exited].mean()
            log["Episode/rewind_home_exit_hand_rad"] = self.home_exit_hand[done][exited].mean()
