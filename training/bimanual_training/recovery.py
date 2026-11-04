"""Grasp recovery for the basin in Training stage 2 (docs/adr/0003-recovery-per-hand-phase.md).

CONTEXT.md's vocabulary: Grip point, Hand loss, Forced release, Failure-state initialization,
Recovery, Re-entry frame, Phase. Each Hand has its own Phase (``limb_index``), equal to the
episode's Phase (the environment's ``reference_index``, which the Object and the observed Phase
follow) except for the lost Hand of a Recovery:

* Hand loss, per Hand, on geometry alone: the distance from the Hand's grip reference (a fixed
  point in its Hand-base frame, where its Grip point sits on average while the Reference lifts
  the basin: about 8.5 cm in front of the Hand-base origin, between palm and fingers; the origin
  itself is 8-10 cm from the bar in basin_3) to its Grip point. Lost after lost_steps steps beyond
  lost_distance_m while the Hand's Phase is in its hold window; back after regained_steps steps
  within regained_distance_m.
* A Forced release (and so a Failure-state initialization) always ends in a loss of its Hand:
  when its override ends the Hand is lost, whatever its distance (a policy trained with the
  distance test learned to keep the open Hand within reach and never enter a Recovery). A
  loss during the release or within recovery_loss_window_steps after it (any loss, with
  recover_any_loss) starts a Recovery too; any other loss, a loss of the holding Hand during a
  Recovery or both Hands at once end the episode (hand_lost).
* In a Recovery the episode's Phase is frozen, and with it the holding Hand's and the Object's;
  the holding Hand's Object target becomes its own Grip point kept where it was at the loss. The
  lost Hand's Phase rewinds to its Re-entry frame and advances to the frozen frame, its Hand-base
  targets moved with its Grip point (translation, and the basin's yaw about the vertical through
  the Grip point); its hand joint targets are the Reference's.
* Both Phases resume when the lost Hand is back and the basin is within the Object thresholds of
  the frozen frame; the episode ends (recovery_timeout) recovery_budget_steps after the loss
  otherwise.
* With recovery_table_clearance_m the Table is forbidden during a Recovery: the episode ends
  (table) when the basin's bottom rim (lowest_rim_height) is closer to the Table top than that,
  once it has been at least that high since the Forced release (or the loss) began: a release near
  lift-off starts lower (basin_3's rim is 0.6 cm up at lift-off, 3 cm from frame 710 on), and the
  Reference itself sets the basin down after frame 910; a policy lowering the basin during the
  release (before its loss) does not escape it.

The windows (lift-off, each Hand's hold, Forced releases) are found once from the Reference.
"""
from __future__ import annotations

import torch

from bimanual_dg5fs import scene
from bimanual_training import limbs
from bimanual_training.placement import yaw_matrix
from bimanual_training.reference import PALM_LEVER_ARM_M, palm_keypoints
from bimanual_training.rotations import normalize_canonical_quaternion, quat_rotate, quat_rotate_inverse

NA = limbs.NUM_ARM
LIFT_HEIGHT_M = 0.02                # the Object counts as lifted this far above its first frame
RELEASE_MARGIN_FRAMES = 50          # Forced releases end this many frames before the Hands open
FAILURE_START_MARGIN_FRAMES = 20    # Failure-state initializations start this long after lift-off


# ---------------------------------------------------------------- Reference windows


def _run_around(mask, frame):
    """``(start, end)`` inclusive of the run of True in the 1-D bool tensor ``mask`` holding ``frame``."""
    start = end = int(frame)
    while start > 0 and bool(mask[start - 1]):
        start -= 1
    while end < len(mask) - 1 and bool(mask[end + 1]):
        end += 1
    return start, end


def longest_run(mask):
    """``(start, end)`` inclusive of the longest run of True in the 1-D bool tensor ``mask``, or None."""
    best, start = None, None
    values = mask.tolist() + [False]
    for frame, value in enumerate(values):
        if value and start is None:
            start = frame
        elif not value and start is not None:
            if best is None or frame - start > best[1] - best[0] + 1:
                best = (start, frame - 1)
            start = None
    return best


def lift_window(height, threshold_m=LIFT_HEIGHT_M):
    """``(lift-off, set-down)`` frames: the run of frames with the Object more than ``threshold_m``
    above its first frame that holds its highest frame (``height`` ``(T,)``)."""
    above = height - height[0] > threshold_m
    peak = int(torch.argmax(height))
    if not bool(above[peak]):
        raise ValueError(f"the Object never rises {threshold_m} m above its start in the Reference")
    return _run_around(above, peak)


def hold_window(closure, grip_distance, near_m):
    """``(start, end)``: the frames a Hand holds the Object in the Reference, the longest run with
    the Hand more than half closed (``closure`` ``(T,)``, its mean |joint|, above the midpoint
    between its first frame and its most closed) and its Grip point within ``near_m`` of its grip
    reference (``grip_distance`` ``(T,)``)."""
    half_closed = closure > 0.5 * (closure[0] + closure.max())
    window = longest_run(half_closed & (grip_distance < near_m))
    if window is None:
        raise ValueError("the Hand never holds the Object in the Reference")
    return window


# ---------------------------------------------------------------- geometry


def yaw_of(quat):
    """``(...)`` the heading [rad] of a body's y axis (the basin's grip bars) about the vertical, from
    xyzw ``quat`` ``(..., 4)``: 0 for the identity. A basin hanging from one bar swings about it, so
    its bars stay level and their heading stays defined at any tilt."""
    axis = torch.zeros((*quat.shape[:-1], 3), dtype=quat.dtype, device=quat.device)
    axis[..., 1] = 1.0
    y = quat_rotate(quat, axis)
    return torch.atan2(-y[..., 0], y[..., 1])


def reanchor(points, reference_grip, reference_yaw, grip, yaw):
    """Reference ``points`` ``(..., P, 3)`` moved with a Grip point: rotated by ``yaw - reference_yaw``
    about the vertical through ``reference_grip`` ``(..., 3)`` and translated onto ``grip`` ``(..., 3)``."""
    rotation = yaw_matrix(yaw - reference_yaw).unsqueeze(-3)                                   # (..., 1, 3, 3)
    relative = (points - reference_grip.unsqueeze(-2)).unsqueeze(-1)
    return (rotation @ relative).squeeze(-1) + grip.unsqueeze(-2)


def reentry_frame(keypoints, grip, yaw, reference_keypoints, reference_grip, reference_yaw, end, begin=None):
    """``(M,)`` Re-entry frames: per lost Hand, the frame in ``[begin, end)`` whose Reference palm keypoints,
    seen from the Hand's Grip point (and turned by the basin's yaw against the Reference's), are
    nearest (RMS) the Hand's current ones seen from its Grip point now.

    ``keypoints`` ``(M, 4, 3)``, ``grip`` ``(M, 3)``, ``yaw`` ``(M,)``: now. ``reference_keypoints``
    ``(M or 1, F, 4, 3)``, ``reference_grip`` ``(M or 1, F, 3)``, ``reference_yaw`` ``(F,)``: the
    Reference's. ``end`` ``(M,)``: each Hand's closure frame (its hold window's start); ``begin``
    ``(M,)``: the first frame searched (None: 0).
    """
    candidates = reanchor(reference_keypoints, reference_grip, reference_yaw.unsqueeze(0),
                          torch.zeros_like(reference_grip), yaw.unsqueeze(1))                  # (M, F, 4, 3)
    now = (keypoints - grip.unsqueeze(1)).unsqueeze(1)                                         # (M, 1, 4, 3)
    cost = (candidates - now).square().sum(-1).mean(-1)                                        # (M, F)
    frames = torch.arange(cost.shape[1], device=cost.device)
    window = frames.unsqueeze(0) < end.unsqueeze(1)
    if begin is not None:
        window &= frames.unsqueeze(0) >= begin.unsqueeze(1)
    cost = torch.where(window, cost, torch.full_like(cost, float("inf")))
    return cost.argmin(dim=1)


def lowest_rim_height(position, quat, radius=scene.BASIN_BOTTOM_RADIUS):
    """``(...)`` the height of the lowest point of the basin's bottom rim, the circle of ``radius``
    about its body frame's origin in the frame's z = 0 plane, for the basin at ``position``
    ``(..., 3)`` with xyzw ``quat`` ``(..., 4)``: exactly, the origin's height less ``radius`` times
    the sine of the basin's tilt (the horizontal length of its z axis)."""
    axis = torch.zeros_like(position)
    axis[..., 2] = 1.0
    normal = quat_rotate(quat, axis)
    return position[..., 2] - radius * normal[..., :2].norm(dim=-1)


def detect(distance, holding, lost, far_steps, near_steps, lost_distance_m, lost_steps, regained_distance_m,
           regained_steps):
    """One step of the per-Hand Hand loss detector, every tensor ``(N, 2)``.

    ``far_steps`` counts the consecutive steps a Hand not yet lost is beyond ``lost_distance_m``
    while it holds, ``near_steps`` those a lost Hand is within ``regained_distance_m``. Returns
    ``(far_steps, near_steps, newly_lost, regained)``: a loss after ``lost_steps`` steps, back after
    ``regained_steps`` (and for as long as the Hand stays within reach).
    """
    far_steps = torch.where(holding & ~lost & (distance > lost_distance_m), far_steps + 1, 0)
    near_steps = torch.where(lost & (distance < regained_distance_m), near_steps + 1, 0)
    return far_steps, near_steps, far_steps >= lost_steps, near_steps >= regained_steps


# ---------------------------------------------------------------- the environment's state


class GraspRecovery:
    """The per-env state of grasp recovery for a BimanualObjectImitationEnv with the basin; the
    environment calls it from its per-Hand Phase hooks (motion_imitation_env.py)."""

    def __init__(self, env):
        cfg, reference, device = env.cfg, env.reference, env.device
        self.env, self.cfg = env, cfg
        frames = reference.frames
        quat = normalize_canonical_quaternion(reference.object_pose[:, 3:7])
        grip_in_body = env.grip_in_body                                                        # (2, 3)
        # The Reference's Grip points (T, 2, 3), its basin yaw (T,) and palm keypoints (T, 2, 4, 3).
        self.reference_grip = (reference.object_pose[:, None, :3]
                               + quat_rotate(quat.unsqueeze(1).expand(-1, 2, -1), grip_in_body.expand(frames, -1, -1)))
        self.reference_yaw = yaw_of(quat)
        self.reference_keypoints = reference.palm_keypoints
        grip_in_palm = quat_rotate_inverse(reference.palm_quat, self.reference_grip - reference.palm_position)
        self.lift = lift_window(reference.object_pose[:, 2])
        # Each Hand's grip reference: its Grip point in its Hand-base frame, averaged over the lift.
        self.grip_reference = grip_in_palm[self.lift[0]:self.lift[1] + 1].mean(dim=0)          # (2, 3)
        distance = (grip_in_palm - self.grip_reference).norm(dim=-1)                          # (T, 2)
        closure = reference.q[..., NA:].abs().mean(dim=-1)                                     # (T, 2)
        windows = []
        for limb, side in enumerate(limbs.SIDES):
            start, end = hold_window(closure[:, limb], distance[:, limb], cfg.recovery_regained_distance_m)
            given_start = getattr(cfg, f"recovery_{side}_hold_start_frame")
            given_end = getattr(cfg, f"recovery_{side}_hold_end_frame")
            # By default a Hand holds at most until the basin is back down (the end of the lift).
            windows.append((start if given_start is None else int(given_start),
                            min(end, self.lift[1]) if given_end is None else int(given_end)))
        self.hold_start = torch.tensor([w[0] for w in windows], dtype=torch.long, device=device)     # (2,)
        self.hold_end = torch.tensor([w[1] for w in windows], dtype=torch.long, device=device)
        # The Hands open when the first of them stops holding.
        opened = min(w[1] for w in windows)
        self.release_min = self.lift[0] if cfg.recovery_release_min_frame is None else int(cfg.recovery_release_min_frame)
        self.release_max = (opened - RELEASE_MARGIN_FRAMES if cfg.recovery_release_max_frame is None
                            else int(cfg.recovery_release_max_frame))
        self.failure_min = self.lift[0] + FAILURE_START_MARGIN_FRAMES
        self.failure_max = opened - RELEASE_MARGIN_FRAMES
        if self.release_min > self.release_max or self.failure_min > self.failure_max:
            raise ValueError(f"empty Forced release window [{self.release_min}, {self.release_max}] or Failure-state "
                             f"initialization window [{self.failure_min}, {self.failure_max}]")
        # A released Hand opens to its Home pose (CONTEXT.md: both Hands fully open), within its limits.
        self.open_hand = torch.zeros_like(env.default_hand).clamp(env.joint_lower[:, NA:], env.joint_upper[:, NA:])

        n = env.num_envs
        self.limb_index = torch.zeros((n, 2), dtype=torch.long, device=device)
        self.lost = torch.zeros((n, 2), dtype=torch.bool, device=device)
        self.far_steps = torch.zeros((n, 2), dtype=torch.long, device=device)
        self.near_steps = torch.zeros((n, 2), dtype=torch.long, device=device)
        self.in_recovery = torch.zeros(n, dtype=torch.bool, device=device)
        self.lost_limb = torch.zeros(n, dtype=torch.long, device=device)
        self.recovery_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.held_grip = torch.zeros((n, 3), device=device)               # the holding Hand's Grip point target
        self.release_frame = torch.full((n,), -1, dtype=torch.long, device=device)   # -1: none pending
        self.release_hand = torch.zeros(n, dtype=torch.long, device=device)
        self.release_left = torch.zeros(n, dtype=torch.long, device=device)          # steps the Hand stays open
        self.loss_window = torch.zeros(n, dtype=torch.long, device=device)           # > 0: a loss may recover
        self.release_done = torch.zeros(n, dtype=torch.bool, device=device)          # the override just ended
        # The released Hand's grip distance when its loss was declared [m] (-1: none), for the evaluation.
        self.release_end_distance = torch.full((n,), -1.0, device=device)
        # This step's state (advance()) and outcomes; per episode, for the logs.
        self.grip = torch.zeros((n, 2, 3), device=device)
        self.yaw = torch.zeros(n, device=device)
        self.hand_lost = torch.zeros(n, dtype=torch.bool, device=device)
        self.timed_out = torch.zeros(n, dtype=torch.bool, device=device)
        self.resumed_now = torch.zeros(n, dtype=torch.bool, device=device)
        self.entered = torch.zeros(n, dtype=torch.bool, device=device)
        self.resumed = torch.zeros(n, dtype=torch.bool, device=device)
        self.reentry = torch.full((n,), -1, dtype=torch.long, device=device)
        self.released = torch.zeros(n, dtype=torch.bool, device=device)
        self.failure_start = torch.zeros(n, dtype=torch.bool, device=device)
        self.lost_terminated = torch.zeros(n, dtype=torch.bool, device=device)
        self.timeout_terminated = torch.zeros(n, dtype=torch.bool, device=device)
        # The basin's bottom rim above the Table top [m] this step, and the Table termination
        # (recovery_table_clearance_m) this step and per episode.
        self.rim_clearance = torch.zeros(n, device=device)
        self.on_table = torch.zeros(n, dtype=torch.bool, device=device)
        self.table_armed = torch.zeros(n, dtype=torch.bool, device=device)   # the rim was above it since the release
        self.table_terminated = torch.zeros(n, dtype=torch.bool, device=device)
        hold = ", ".join(f"{side} {int(s)}-{int(e)}" for side, s, e in zip(limbs.SIDES, self.hold_start, self.hold_end))
        print(f"[recovery] lift {self.lift[0]}-{self.lift[1]}, hold {hold}, Forced releases in "
              f"[{self.release_min}, {self.release_max}], Failure-state starts in [{self.failure_min}, "
              f"{self.failure_max}], grip reference in the Hand-base frame "
              f"{[[round(v, 3) for v in p] for p in self.grip_reference.tolist()]} m", flush=True)

    # ------------------------------------------------------------ helpers

    @property
    def training(self):
        """Training perturbations (Forced releases, Failure-state initializations) apply: no fixed start frame."""
        return self.cfg.rsi_start_index is None

    def loss_allowed(self):
        """``(N,)`` bool: a Hand loss now follows a Forced release (or a Failure-state initialization)."""
        return self.loss_window > 0

    def lost_limb_mask(self):
        """``(N, 2)`` bool: the lost Hand of each env in a Recovery."""
        return self.in_recovery.unsqueeze(1) & (self.lost_limb.unsqueeze(1) == torch.arange(2, device=self.env.device))

    def grip_distance(self, palm_position, palm_quat, grip):
        """``(N, 2)`` each Hand's grip reference to its Grip point [m]."""
        return (quat_rotate_inverse(palm_quat, grip - palm_position) - self.grip_reference).norm(dim=-1)

    def held_grip_error(self):
        """``(N,)`` the holding Hand's Grip point from where it was at the loss [m]."""
        holder = 1 - self.lost_limb
        grip = self.grip[torch.arange(len(holder), device=holder.device), holder]
        return (grip - self.held_grip).norm(dim=-1)

    # ------------------------------------------------------------ reset

    def choose_start(self, env_ids, start):
        """Failure-state initialization: a share of the training resets starts at a lifted frame (its
        Forced release follows at once, reset())."""
        count = len(env_ids)
        failure = torch.zeros(count, dtype=torch.bool, device=start.device)
        if self.training and self.cfg.recovery_failure_start_probability > 0.0:
            failure = torch.rand(count, device=start.device) < self.cfg.recovery_failure_start_probability
            frames = torch.randint(self.failure_min, self.failure_max + 1, (count,), device=start.device)
            start = torch.where(failure, frames, start)
            # TODO: the full drop (the basin back on the Table, both Hands lost) is not a start state yet.
        self.failure_start[env_ids] = failure
        return start

    def reset(self, env_ids, start):
        cfg, device = self.cfg, self.env.device
        self.limb_index[env_ids] = start.unsqueeze(1)
        for buffer in (self.lost, self.far_steps, self.near_steps, self.in_recovery, self.lost_limb,
                       self.recovery_steps, self.held_grip, self.release_left, self.loss_window, self.release_done,
                       self.entered,
                       self.resumed, self.released, self.lost_terminated, self.timeout_terminated,
                       self.table_terminated, self.table_armed):
            buffer[env_ids] = 0
        self.reentry[env_ids] = -1
        self.release_end_distance[env_ids] = -1.0
        count = len(env_ids)
        hand = torch.randint(0, 2, (count,), device=device)
        frame = torch.full((count,), -1, dtype=torch.long, device=device)
        if cfg.recovery_forced_release_frame is not None:
            frame.fill_(int(cfg.recovery_forced_release_frame))
            if cfg.recovery_forced_release_hand is not None:
                hand.fill_(limbs.SIDES.index(cfg.recovery_forced_release_hand))
        elif self.training:
            first = (start + 1).clamp(min=self.release_min)
            uniform = first + (torch.rand(count, device=device) * (self.release_max - first + 1)).long()
            forced = (start < self.release_max) & (torch.rand(count, device=device)
                                                   < cfg.recovery_forced_release_probability)
            frame = torch.where(forced, uniform, frame)
            frame = torch.where(self.failure_start[env_ids], start, frame)
        self.release_frame[env_ids] = frame
        self.release_hand[env_ids] = hand
        # A release at the start frame (Failure-state initialization) opens the Hand from the first step.
        self._trigger_releases()

    def force_release(self, env_ids, hand):
        """Schedule a Forced release of Hand ``hand`` (0 left, 1 right; ``(M,)`` or a number) in envs
        ``env_ids`` at their current frame: it starts with the next step (Task evaluation triggers it
        from the state of the basin rather than at a frame)."""
        self.release_frame[env_ids] = self.env.reference_index[env_ids]
        self.release_hand[env_ids] = torch.as_tensor(hand, dtype=torch.long, device=self.env.device)

    def _trigger_releases(self):
        due = (self.release_frame >= 0) & (self.env.reference_index >= self.release_frame)
        cfg = self.cfg
        self.release_left = torch.where(due, cfg.recovery_release_steps, self.release_left)
        self.loss_window = torch.where(due, cfg.recovery_release_steps + cfg.recovery_loss_window_steps,
                                       self.loss_window)
        self.released |= due
        self.release_frame = torch.where(due, -1, self.release_frame)

    # ------------------------------------------------------------ control

    def override_twist(self, twist):
        """A Forced release: the released Limb's world twist ``(N, 2, 6)`` (actions) becomes a retreat of its
        Hand base from the basin, horizontally along the basin's x axis outward from its bar, and down
        (off the fingertip hook under the bar). With recovery_release_hold_other_arm the other Limb's
        twist is zero meanwhile (its arm holds its targets, so it cannot push the basin after the Hand)."""
        env = self.env
        releasing = (self.release_left > 0).unsqueeze(1)
        released_limb = self.release_hand.unsqueeze(1) == torch.arange(2, device=twist.device)
        mask = releasing & released_limb
        if self.cfg.recovery_release_hold_other_arm:
            twist = torch.where((releasing & ~released_limb).unsqueeze(-1), torch.zeros_like(twist), twist)
        quat = env.object_pose()[1]
        axis = torch.zeros_like(quat[:, :3])
        axis[:, 0] = 1.0
        outward = quat_rotate(quat, axis)
        outward[:, 2] = 0.0
        outward = torch.nn.functional.normalize(outward, dim=-1)
        side = torch.tensor([1.0, -1.0], device=twist.device)                                  # left bar +x, right -x
        retreat = torch.zeros_like(twist)
        retreat[..., 0:3] = (outward.unsqueeze(1) * side.view(1, 2, 1)
                             * (self.cfg.recovery_release_retreat_speed_m_s / env.cfg.arm_translation_speed_m_per_s))
        retreat[..., 2] = -self.cfg.recovery_release_retreat_down_speed_m_s / env.cfg.arm_translation_speed_m_per_s
        return torch.where(mask.unsqueeze(-1), retreat, twist)

    def override_targets(self):
        """A Forced release: the released Hand's targets are its open pose, whatever the policy commands."""
        targets = self.env.position_targets
        mask = (self.release_left > 0).unsqueeze(1) & (self.release_hand.unsqueeze(1)
                                                       == torch.arange(2, device=targets.device))
        targets[..., NA:] = torch.where(mask.unsqueeze(-1), self.open_hand.expand_as(targets[..., NA:]),
                                        targets[..., NA:])
        # Its last step: the Hand is declared lost after this step's physics (advance()).
        self.release_done |= self.release_left == 1
        self.release_left = (self.release_left - 1).clamp(min=0)

    # ------------------------------------------------------------ one step

    def advance(self):
        """Advance the Phases one step and update the Hand loss detector and the Recoveries (at the top of
        the step's dones, before the rewards)."""
        env, cfg = self.env, self.cfg
        index = env.reference_index
        recovering = self.in_recovery
        index.copy_(torch.where(recovering, index, (index + 1).clamp(max=env.reference.last_index)))
        # The lost Hand replays its approach up to the frozen frame, then holds there.
        replayed = torch.minimum(self.limb_index + 1, index.unsqueeze(1))
        self.limb_index = torch.where(self.lost_limb_mask(), replayed, index.unsqueeze(1).expand(-1, 2))
        self.loss_window = (self.loss_window - 1).clamp(min=0)
        self.recovery_steps += recovering.long()
        self._trigger_releases()

        palm_position, palm_quat = env.palm_pose()
        self.grip = env.grip_points()                                                          # (N, 2, 3)
        object_position, object_quat = env.object_pose()
        self.yaw = yaw_of(object_quat)
        distance = self.grip_distance(palm_position, palm_quat, self.grip)
        holding = (self.limb_index >= self.hold_start) & (self.limb_index <= self.hold_end)
        self.far_steps, self.near_steps, newly_lost, regained = detect(
            distance, holding, self.lost, self.far_steps, self.near_steps, cfg.recovery_lost_distance_m,
            cfg.recovery_lost_steps, cfg.recovery_regained_distance_m, cfg.recovery_regained_steps)

        # A Forced release ends in a loss of its Hand, unconditionally (unless a Recovery already runs).
        released = self.release_done.unsqueeze(1) & (self.release_hand.unsqueeze(1)
                                                     == torch.arange(2, device=env.device))
        newly_lost = newly_lost | (released & ~recovering.unsqueeze(1))
        rows = torch.arange(len(distance), device=env.device)
        self.release_end_distance = torch.where(self.release_done, distance[rows, self.release_hand],
                                                self.release_end_distance)
        self.release_done.zero_()
        losses = newly_lost.sum(dim=1)
        allowed = self.loss_allowed() | cfg.recovery_recover_any_loss
        enter = ~recovering & (losses == 1) & allowed
        # A loss the policy caused, the holding Hand's during a Recovery, or both Hands at once.
        self.hand_lost = (losses > 0) & ~enter
        if bool(enter.any()):
            self._enter(enter.nonzero().squeeze(1), newly_lost, palm_position, palm_quat)

        # Resume: the lost Hand back, the basin within the Object thresholds of the frozen frame.
        reference = env.ref("object_pose", index)
        near = (object_position - reference[:, :3]).norm(dim=-1) < cfg.object_position_threshold_m
        up = torch.zeros_like(object_position)
        up[:, 2] = 1.0
        tilt = torch.acos((quat_rotate(object_quat, up) * quat_rotate(normalize_canonical_quaternion(reference[:, 3:7]),
                                                                      up)).sum(-1).clamp(-1.0, 1.0))
        back = (regained & self.lost_limb_mask()).any(dim=1)
        resume = self.in_recovery & back & near & (tilt < cfg.recovery_resume_tilt_rad)
        self.in_recovery &= ~resume
        self.lost &= ~resume.unsqueeze(1)
        self.near_steps = torch.where(resume.unsqueeze(1), 0, self.near_steps)
        self.limb_index = torch.where(resume.unsqueeze(1), index.unsqueeze(1), self.limb_index)
        self.loss_window = torch.where(resume, 0, self.loss_window)
        self.resumed |= resume
        self.resumed_now = resume
        self.timed_out = self.in_recovery & (self.recovery_steps >= cfg.recovery_budget_steps)
        # The Table during a Recovery (from the loss until the resume), when forbidden: once the rim has
        # been at least the clearance above it since the Forced release (its loss window) or the loss began.
        self.rim_clearance = lowest_rim_height(object_position, object_quat) - scene.TABLE_TOP_Z
        clearance = cfg.recovery_table_clearance_m
        if clearance is not None:
            # Kept from the release through its loss window and the Recovery (a resume ends both).
            self.table_armed = ((self.loss_allowed() | self.in_recovery)
                                & (self.table_armed | (self.rim_clearance >= clearance)))
            self.on_table = self.in_recovery & self.table_armed & (self.rim_clearance < clearance)
        self.lost_terminated |= self.hand_lost
        self.timeout_terminated |= self.timed_out
        self.table_terminated |= self.on_table

    def _enter(self, ids, newly_lost, palm_position, palm_quat):
        """Start a Recovery in envs ``ids``, each with one Hand just lost."""
        limb = newly_lost[ids].long().argmax(dim=1)
        holder = 1 - limb
        self.in_recovery[ids] = True
        self.lost_limb[ids] = limb
        self.lost[ids, limb] = True
        self.near_steps[ids] = 0
        self.recovery_steps[ids] = 0
        self.entered[ids] = True
        self.held_grip[ids] = self.grip[ids, holder]
        keypoints = palm_keypoints(palm_position[ids, limb], palm_quat[ids, limb], PALM_LEVER_ARM_M)
        end = self.hold_start[limb]
        window = self.cfg.recovery_reentry_window_frames
        begin = None if window is None else (end - int(window)).clamp(min=0)
        frame = reentry_frame(keypoints, self.grip[ids, limb], self.yaw[ids],
                              self.reference_keypoints[:, limb].transpose(0, 1),
                              self.reference_grip[:, limb].transpose(0, 1), self.reference_yaw, end, begin)
        self.limb_index[ids, limb] = frame
        self.reentry[ids] = frame

    # ------------------------------------------------------------ rewards, terminations, observations

    def limb_ref(self, key):
        """The Reference's per-Limb ``key`` at each Hand's own Phase; the lost Hand's Hand-base targets
        (palm_position, palm_keypoints, fingertips) moved with its Grip point."""
        env = self.env
        values = torch.stack([env.ref(key, self.limb_index[:, limb])[:, limb] for limb in range(2)], dim=1)
        if key not in ("palm_position", "palm_keypoints", "fingertips"):
            return values
        points = values.unsqueeze(-2) if key == "palm_position" else values
        limbs_axis = torch.arange(2, device=env.device)
        moved = reanchor(points, self.reference_grip[self.limb_index, limbs_axis], self.reference_yaw[self.limb_index],
                         self.grip, self.yaw.unsqueeze(1).expand(-1, 2))
        if key == "palm_position":
            moved = moved.squeeze(-2)
        mask = self.lost_limb_mask().view(*mask_shape(values))
        return torch.where(mask, moved, values)

    def limb_violations(self, palm_violation, hand_violation):
        """Per-Limb violations ``(N, 2)`` without the lost Hand's palm during its grace steps, and the
        released Hand's joints while its loss may still recover."""
        cfg = self.cfg
        grace = self.lost_limb_mask() & (self.recovery_steps < cfg.recovery_grace_steps).unsqueeze(1)
        released = self.loss_allowed().unsqueeze(1) & (self.release_hand.unsqueeze(1)
                                                       == torch.arange(2, device=self.env.device))
        return palm_violation & ~grace, hand_violation & ~released

    def termination(self):
        return self.hand_lost | self.timed_out | self.on_table

    def observations(self):
        """``(N, 2 * 5)``: per Limb its own Grip point in its Hand-base frame, its lost bit and its own Phase."""
        env = self.env
        palm_position, palm_quat = env.palm_pose()
        grip = quat_rotate_inverse(palm_quat, env.grip_points() - palm_position)                # (N, 2, 3)
        phase = self.limb_index.float() / getattr(env, "phase_last_index", env.reference.last_index)
        per_limb = torch.cat((grip, self.lost.float().unsqueeze(-1), phase.unsqueeze(-1)), dim=-1)
        return per_limb.flatten(1)

    def metrics(self):
        return {"recovery_active": self.in_recovery.float(),
                "grip_distance_m": self.grip_distance(*self.env.palm_pose(), self.grip).amax(dim=1)}

    def extras(self):
        """Per-step state for the evaluation (scripts/evaluate.py) and its video."""
        return {"lost": self.lost.clone(), "limb_index": self.limb_index.clone(), "in_recovery": self.in_recovery.clone(),
                "grip_points": self.grip.clone(), "hand_lost": self.hand_lost.clone(),
                "recovery_timeout": self.timed_out.clone(), "table": self.on_table.clone(),
                "rim_clearance": self.rim_clearance.clone(), "resumed": self.resumed_now.clone(),
                "releasing": (self.release_left > 0).clone(), "release_hand": self.release_hand.clone(),
                "regained": (self.lost & (self.near_steps >= self.cfg.recovery_regained_steps)).clone(),
                "release_end_distance": self.release_end_distance.clone()}

    def log_episodes(self, done, early, log):
        entered = self.entered[done]
        log["Episode/recovery_entered_fraction"] = entered.float().mean()
        # Resumed, then reached the Reference's end.
        log["Episode/recovery_success_fraction"] = (self.resumed[done] & ~early[done]).float().mean()
        log["Episode/hand_lost_termination_fraction"] = self.lost_terminated[done].float().mean()
        log["Episode/recovery_timeout_fraction"] = self.timeout_terminated[done].float().mean()
        if self.cfg.recovery_table_clearance_m is not None:
            log["Episode/recovery_table_termination_fraction"] = self.table_terminated[done].float().mean()
        log["Episode/forced_release_fraction"] = self.released[done].float().mean()
        log["Episode/failure_start_fraction"] = self.failure_start[done].float().mean()
        if bool(entered.any()):
            log["Episode/recovery_reentry_frame"] = self.reentry[done][entered].float().mean()


def mask_shape(values):
    """The ``(N, 2, 1, ...)`` shape a per-Limb mask broadcasts against ``values`` ``(N, 2, ...)`` with."""
    return (*values.shape[:2],) + (1,) * (values.dim() - 2)
