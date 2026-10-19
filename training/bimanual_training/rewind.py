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

The windows (cube in the basin, its lift-off and release, the basin's lift) are found once from
the Reference.
"""
from __future__ import annotations

import math

import torch

from bimanual_dg5fs import scene
from bimanual_training.placement import fold_yaw, yaw_quaternion
from bimanual_training.recovery import FAILURE_START_MARGIN_FRAMES, LIFT_HEIGHT_M, lift_window, longest_run, yaw_of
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

        n = env.num_envs
        flags = ("allowed", "removed", "failure_start", "awaiting", "setdown", "rewound", "entered", "exited",
                 "cube_lost", "timed_out", "exited_now", "removed_now", "lost_terminated", "timeout_terminated",
                 "mid_removal")
        for name in flags:
            setattr(self, name, torch.zeros(n, dtype=torch.bool, device=device))
        for name in ("out_steps", "rest_steps", "awaiting_steps", "setdown_steps", "setdown_total"):
            setattr(self, name, torch.zeros(n, dtype=torch.long, device=device))
        self.removal_frame = torch.full((n,), -1, dtype=torch.long, device=device)   # -1: none pending
        self.removed_at = torch.full((n,), -1, dtype=torch.long, device=device)      # the frame of the removal
        self.cube_rest = torch.zeros((n, 3), device=device)                          # where the cube came to rest
        # The re-anchoring after the exit: the cube's (pivot from the Reference's start onto its rest
        # position, folded yaw) and the basin's (its first frame onto where it was set down, yaw).
        self.cube_to = self.cube_start.expand(n, 3).clone()
        self.cube_yaw = torch.zeros(n, device=device)
        self.basin_to = self.basin_start.expand(n, 3).clone()
        self.basin_yaw = torch.zeros(n, device=device)
        print(f"[rewind] cube in the basin from frame {self.detect_start} to {self.detect_end}, its lift-off "
              f"{self.carry_start} (grasp {self.grasp}), release {self.release}; basin lift {self.lift[0]}-{self.lift[1]}, peak {self.peak}; "
              f"removals in [{self.removal_min}, {self.removal_max}]; box +-{cfg.rewind_cube_box_m} m about "
              f"{[round(v, 3) for v in self.box_centre.tolist()]}", flush=True)

    # ------------------------------------------------------------ helpers

    @property
    def training(self):
        """Training perturbations (Failure-state initializations, mid-episode removals) apply."""
        return self.cfg.rsi_start_index is None

    def cube_untracked(self):
        """``(N,)`` bool: the cube's rewards and termination are off (awaited at rest, or in the Set-down)."""
        return self.awaiting | self.setdown

    def suspended(self):
        """``(N,)`` bool: the Reference is suspended (the Set-down)."""
        return self.setdown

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
        index = torch.where(setdown, torch.zeros_like(index), index)
        out = values[index]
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
                     "mid_removal", "out_steps", "rest_steps", "awaiting_steps", "setdown_steps", "setdown_total"):
            getattr(self, name)[env_ids] = 0
        self.removal_frame[env_ids] = -1
        self.removed_at[env_ids] = -1
        self.cube_rest[env_ids] = 0.0
        self.cube_to[env_ids] = self.cube_start
        self.cube_yaw[env_ids] = 0.0
        self.basin_to[env_ids] = self.basin_start
        self.basin_yaw[env_ids] = 0.0

    def choose_start(self, env_ids, start):
        """Failure-state initialization: a share of the training resets starts at a lifted frame with the
        cube on the Table (teleported in reset())."""
        self.clear(env_ids)
        count = len(env_ids)
        failure = torch.zeros(count, dtype=torch.bool, device=start.device)
        if self.training and self.cfg.rewind_failure_start_probability > 0.0:
            failure = torch.rand(count, device=start.device) < self.cfg.rewind_failure_start_probability
            frames = torch.randint(self.removal_min, self.removal_max + 1, (count,), device=start.device)
            start = torch.where(failure, frames, start)
        self.failure_start[env_ids] = failure
        return start

    def reset(self, env_ids, start):
        """After the environment put the Objects where the Reference has them at ``start``: the
        Failure-state initializations' cubes onto the Table, and the mid-episode removals scheduled."""
        cfg, device = self.cfg, self.env.device
        count = len(env_ids)
        frame = torch.full((count,), -1, dtype=torch.long, device=device)
        if cfg.rewind_removal_frame is not None:
            frame.fill_(int(cfg.rewind_removal_frame))
        elif self.training and cfg.rewind_removal_probability > 0.0:
            uniform = torch.randint(self.removal_min, self.removal_max + 1, (count,), device=device)
            chosen = (start < self.lift[0]) & (torch.rand(count, device=device) < cfg.rewind_removal_probability)
            frame = torch.where(chosen & ~self.failure_start[env_ids], uniform, frame)
        self.removal_frame[env_ids] = frame
        failure = env_ids[self.failure_start[env_ids]]
        if len(failure):
            basin = self.env.ref("object_pose", start, env_ids)[self.failure_start[env_ids], :2]
            palms = self.env.ref("palm_position", start, env_ids)[self.failure_start[env_ids], :, :2]
            self._remove(failure, basin, palms, start[self.failure_start[env_ids]])

    def _remove(self, ids, basin_xy, palm_xy, frames):
        """Teleport the cube of envs ``ids`` onto the Table (resting flat, random yaw, at rest) clear of the
        basin (``basin_xy`` ``(M, 2)``, where it is now) and the Hand bases (``palm_xy`` ``(M, 2, 2)``); the
        removal is the environment's, so a Step rewind may follow."""
        cfg, device = self.cfg, self.env.device
        count = len(ids)
        exclusions = [(self.basin_start[:2].expand(count, 2), BASIN_CLEARANCE_M), (basin_xy, BASIN_CLEARANCE_M),
                      (palm_xy[:, 0], HAND_CLEARANCE_M), (palm_xy[:, 1], HAND_CLEARANCE_M)]
        xy = sample_cube_xy(count, self.box_centre, cfg.rewind_cube_offset_std_m, cfg.rewind_cube_box_m, exclusions,
                            device=device)
        yaw = (torch.rand(count, device=device) * 2.0 - 1.0) * math.pi
        pose = torch.cat((xy, torch.full((count, 1), float(self.cube_start[2]), device=device), yaw_quaternion(yaw)),
                         dim=-1)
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
        index.copy_(torch.where(self.setdown, index, (index + 1).clamp(max=env.reference.last_index)))
        self.removed_now.zero_()
        self.exited_now.zero_()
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
        exit_ = in_setdown & ~left_box & self.exit_condition(basin_position, basin_quat)
        self.timed_out = in_setdown & ~exit_ & (self.setdown_steps >= cfg.rewind_setdown_steps)
        if bool(exit_.any()):
            self._exit(exit_, cube_position, basin_position, basin_quat)
        self.lost_terminated |= self.cube_lost
        self.timeout_terminated |= self.timed_out

    def exit_condition(self, basin_position, basin_quat):
        """``(N,)`` bool: the basin back at its first-frame pose at rest, both Hands at their first-frame poses."""
        cfg, env = self.cfg, self.env
        tolerance = cfg.object_position_threshold_m if cfg.rewind_exit_object_m is None else cfg.rewind_exit_object_m
        near = (basin_position - self.basin_start).norm(dim=-1) < tolerance
        up = torch.zeros_like(basin_position)
        up[:, 2] = 1.0
        start_up = quat_rotate(normalize_canonical_quaternion(self.reference.object_pose[0, 3:7]).expand_as(basin_quat), up)
        tilt = torch.acos((quat_rotate(basin_quat, up) * start_up).sum(-1).clamp(-1.0, 1.0))
        still = env.object_linear_velocity().norm(dim=-1) < cfg.rewind_rest_speed_m_s
        palm_position, palm_quat = env.palm_pose()
        keypoints = palm_keypoints(palm_position, palm_quat)                                    # (N, 2, 4, 3)
        palm_error = (keypoints - self.start_keypoints).square().sum(-1).mean(-1).sqrt()       # (N, 2)
        hands = (palm_error < cfg.rewind_exit_palm_m).all(dim=1)
        return near & (tilt < cfg.rewind_exit_tilt_rad) & still & hands

    def _exit(self, mask, cube_position, basin_position, basin_quat):
        """Back to Phase 0, the Reference re-anchored to the cube's and the basin's poses now."""
        env = self.env
        self.setdown &= ~mask
        self.rewound |= mask
        self.exited |= mask
        self.exited_now = mask.clone()
        env.reference_index.copy_(torch.where(mask, torch.zeros_like(env.reference_index), env.reference_index))
        planar = torch.tensor([1.0, 1.0, 0.0], device=cube_position.device)
        # The cube's orientation is the symmetry closest to the Reference's at frame 0 (cube_pose(), now
        # that the Phase is 0 and the Reference not yet re-anchored): its yaw, folded.
        _, cube_quat = env.cube_pose()
        cube_yaw = fold_yaw(yaw_of(cube_quat) - self.cube_start_yaw)
        basin_yaw = wrap_angle(yaw_of(basin_quat) - self.basin_start_yaw)
        m = mask.unsqueeze(1)
        self.cube_to = torch.where(m, self.cube_start + (cube_position - self.cube_start) * planar, self.cube_to)
        self.cube_yaw = torch.where(mask, cube_yaw, self.cube_yaw)
        self.basin_to = torch.where(m, self.basin_start + (basin_position - self.basin_start) * planar, self.basin_to)
        self.basin_yaw = torch.where(mask, basin_yaw, self.basin_yaw)
        self._reset_violations(mask)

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
        distance = torch.cat((basin_error.unsqueeze(1), palm_error), dim=1).mean(dim=1)
        progress = 1.0 - (distance / cfg.rewind_setdown_progress_scale_m).clamp(0.0, 1.0)
        return torch.where(self.setdown, progress, torch.zeros_like(progress))

    def limb_violations(self, palm_violation, hand_violation):
        """``(N,)`` each: no palm or hand joint termination in a Set-down."""
        return palm_violation & ~self.setdown, hand_violation & ~self.setdown

    def termination(self):
        return self.cube_lost | self.timed_out

    def observations(self):
        """``(N, 1)``: the Set-down bit."""
        return self.setdown.float().unsqueeze(1)

    def metrics(self):
        return {"rewind_setdown_active": self.setdown.float()}

    def extras(self):
        """Per-step state for the evaluation (scripts/evaluate.py) and its video."""
        return {"setdown": self.setdown.clone(), "awaiting": self.awaiting.clone(), "rewound": self.rewound.clone(),
                "setdown_steps": self.setdown_total.clone(), "cube_rest": self.cube_rest.clone(),
                "cube_lost": self.cube_lost.clone(), "setdown_timeout": self.timed_out.clone(),
                "removed_now": self.removed_now.clone(), "removed_at": self.removed_at.clone(),
                "exited_now": self.exited_now.clone(), "entered": self.entered.clone()}

    def log_episodes(self, done, early, log):
        log["Episode/rewind_entered_fraction"] = self.entered[done].float().mean()
        log["Episode/rewind_setdown_success_fraction"] = self.exited[done].float().mean()
        # Rewound, then reached the (truncated) Reference's end.
        log["Episode/rewind_success_fraction"] = (self.rewound[done] & ~early[done]).float().mean()
        log["Episode/setdown_timeout_fraction"] = self.timeout_terminated[done].float().mean()
        log["Episode/cube_lost_termination_fraction"] = self.lost_terminated[done].float().mean()
        log["Episode/rewind_removal_fraction"] = self.mid_removal[done].float().mean()
        log["Episode/rewind_failure_start_fraction"] = self.failure_start[done].float().mean()
        exited = self.exited[done]
        if bool(exited.any()):
            log["Episode/rewind_setdown_steps"] = self.setdown_total[done][exited].float().mean()
