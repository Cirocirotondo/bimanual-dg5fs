"""Task evaluation (CONTEXT.md) of the basin: what happened to the Object and when, not the
frame-by-frame agreement with the Reference (docs/adr/0005-recurrent-student-distilled-without-phase.md).

The pieces here are plain numpy on per-step values, so they are tested on synthetic traces;
scripts/evaluate.py --task feeds them from the simulation.

* Terminations, physical only: the basin tilted more than TILT_LIMIT_RAD from its rest orientation,
  or off the Table (its centre beyond the Table top's edges, or OFF_TABLE_DROP_M below its top).
  The time budget is BUDGET_FACTOR x the Reference's length from the start frame.
* Success (TaskMonitor), in this order: the basin grasped by both Hands (both Grip points within
  GRASP_M of their grip references in the Hand-base frames, as recovery.py measures a Hand loss),
  then lifted LIFT_M above its rest for HOLD_S, then set down: resting (within SET_DOWN_HEIGHT_M of
  its rest height, slower than REST_SPEED_M_S, for REST_STEPS steps) within SET_DOWN_NEAR_M of the
  Reference's final basin position; all before a termination and within the budget.
* Recovery success: a second TaskMonitor started when a Forced release ends: regrasped by both
  Hands, re-lifted LIFT_M for RECOVERY_HOLD_S (shorter than the nominal HOLD_S: the Reference lowers
  the basin soon after its peak, and the Recovery resumes it there) and set down as above. In task
  evaluation the release is triggered by state (ReleaseTrigger: the basin RELEASE_HEIGHT_M up for
  RELEASE_HOLD_S, early in the lift: basin_3's Teacher around frame 720-740), not at a Reference frame.
* Timing (timing): lift-off (first step LIFT_OFF_M above rest), peak, down (last step above
  LIFT_OFF_M before the set-down), next to the Reference's own (basin_3: 684, 810, 1028).
* Resemblance (dtw): the dynamic-time-warping distance between the policy's two palm positions and
  the Reference's, per step of the warping path [m]; along that path (path_errors) the palm and hand
  joint errors against the matched Reference frames ("warped": the imitation without the pace), next to
  the frame-aligned ones; information only.
"""
from __future__ import annotations

import math

import numpy as np

GRASP_M = 0.05                  # recovery_regained_distance_m: a Hand back on its Grip point
LIFT_M = 0.12
HOLD_S = 1.0
RECOVERY_HOLD_S = 0.5           # the re-lift after a Forced release
RELEASE_HEIGHT_M = 0.08         # the state-triggered Forced release: this high for RELEASE_HOLD_S
RELEASE_HOLD_S = 0.3
SET_DOWN_HEIGHT_M = 0.02
SET_DOWN_NEAR_M = 0.10
REST_SPEED_M_S = 0.05
REST_STEPS = 10
LIFT_OFF_M = 0.02               # recovery.LIFT_HEIGHT_M
TILT_LIMIT_RAD = math.radians(60.0)
OFF_TABLE_DROP_M = 0.05
BUDGET_FACTOR = 1.5


def budget_steps(span):
    """The time budget [steps] of an episode whose Reference has ``span`` frames left."""
    return int(math.ceil(BUDGET_FACTOR * span))


class TaskMonitor:
    """Grasp, then lift, then set-down, fed one step at a time (``update``); steps count from 0 at the
    first update. ``grasp_step``: the first step both Hands hold; ``lift_step``: the first step of the
    first run of ``hold_steps`` steps at least LIFT_M up that starts at or after the grasp (``lifted_step``
    its last); ``set_down_step``: the last step of the first run of REST_STEPS resting steps near the final
    pose after the lift. None until reached."""

    def __init__(self, dt, hold_s=HOLD_S, rest_steps=REST_STEPS):
        self.hold_steps = int(round(hold_s / dt))
        self.rest_steps = rest_steps
        self.step = -1
        self.grasp_step = self.lift_step = self.lifted_step = self.set_down_step = None
        self._run = 0

    @property
    def success(self):
        return self.set_down_step is not None

    def update(self, height, grasped, distance_to_final, speed):
        """``height`` above rest [m], ``grasped`` (both Hands), ``distance_to_final`` from the Reference's
        final basin position [m], ``speed`` [m/s] of the basin this step."""
        self.step += 1
        if self.grasp_step is None:
            if not grasped:
                return
            self.grasp_step = self.step
        if self.lifted_step is None:
            self._run = self._run + 1 if height >= LIFT_M else 0
            if self._run >= self.hold_steps:
                self.lifted_step = self.step
                self.lift_step = self.step - self.hold_steps + 1
                self._run = 0
            return
        if self.set_down_step is None:
            resting = (abs(height) <= SET_DOWN_HEIGHT_M and speed < REST_SPEED_M_S
                       and distance_to_final <= SET_DOWN_NEAR_M)
            self._run = self._run + 1 if resting else 0
            if self._run >= self.rest_steps:
                self.set_down_step = self.step

    def as_dict(self, dt, offset=0):
        """The steps (shifted by ``offset``) and their times [s] (step + 1 steps after the start)."""
        out = {}
        for name in ("grasp", "lift", "lifted", "set_down"):
            step = getattr(self, f"{name}_step")
            out[f"{name}_step"] = None if step is None else step + offset
            out[f"{name}_time_s"] = None if step is None else (step + offset + 1) * dt
        out["success"] = self.success
        return out


def task_outcome(height, grasped, distance_to_final, speed, dt, begin=0, hold_s=HOLD_S):
    """TaskMonitor over whole per-step arrays from step ``begin`` on (steps reported in the arrays' indices)."""
    monitor = TaskMonitor(dt, hold_s=hold_s)
    for t in range(begin, len(height)):
        monitor.update(float(height[t]), bool(grasped[t]), float(distance_to_final[t]), float(speed[t]))
    return monitor.as_dict(dt, offset=begin)


class ReleaseTrigger:
    """The state-triggered Forced release: fires once, the step the basin has been ``height_m`` above its
    rest for ``hold_s`` (RELEASE_HEIGHT_M, RELEASE_HOLD_S by default)."""

    def __init__(self, dt, hold_s=RELEASE_HOLD_S, height_m=RELEASE_HEIGHT_M):
        self.hold_steps = int(round(hold_s / dt))
        self.height_m = height_m
        self.run = 0
        self.fired = False

    def update(self, height):
        if self.fired:
            return False
        self.run = self.run + 1 if height >= self.height_m else 0
        self.fired = self.run >= self.hold_steps
        return self.fired


def tilt(up, rest_up):
    """Angle [rad] between the basin's up axis ``up`` and its rest up axis ``rest_up`` (unit vectors)."""
    return float(np.arccos(np.clip(np.dot(up, rest_up), -1.0, 1.0)))


def physical_termination(position, up, rest_up, table_center_xy, table_size, table_top_z):
    """Why the episode ends now ("tilted", "off the Table") or None, from the basin's centre ``position``
    (env frame) and up axis."""
    if tilt(up, rest_up) > TILT_LIMIT_RAD:
        return "tilted"
    half = np.asarray(table_size[:2]) / 2.0
    offset = np.abs(np.asarray(position[:2]) - np.asarray(table_center_xy))
    if np.any(offset > half) or position[2] < table_top_z - OFF_TABLE_DROP_M:
        return "off the Table"
    return None


def timing(height, until=None):
    """``{lift_off, peak, down}`` step indices of a height-above-rest track: the first above LIFT_OFF_M,
    the highest, and the last above LIFT_OFF_M before ``until`` (exclusive; the whole track when None).
    None where the basin never rises."""
    height = np.asarray(height, dtype=float)
    end = len(height) if until is None else min(int(until), len(height))
    above = np.nonzero(height[:end] > LIFT_OFF_M)[0]
    if not len(above):
        return {"lift_off": None, "peak": None, "down": None}
    return {"lift_off": int(above[0]), "peak": int(np.argmax(height[:end])), "down": int(above[-1])}


def longest_run(values, threshold):
    """The length [steps] of the longest run of ``values`` at least ``threshold``."""
    best = run = 0
    for value in values:
        run = run + 1 if value >= threshold else 0
        best = max(best, run)
    return best


def dtw(a, b, band=None, return_path=False):
    """Dynamic time warping of ``a`` ``(N, D)`` and ``b`` ``(M, D)`` with Euclidean step costs:
    ``(mean, length, total)``, ``total`` the cost of the optimal warping path, ``length`` its number of
    steps and ``mean = total / length`` (the distance per step of the path, in the units of the
    inputs); with ``return_path`` also the path, ``(length, 2)`` index pairs (into ``a``, into ``b``) from
    (0, 0) to (N - 1, M - 1). ``band``: a Sakoe-Chiba window [steps] about the diagonal scaled to the two
    lengths, None for none. Vectorised over anti-diagonals; the path comes from backtracking."""
    a = np.asarray(a, dtype=float).reshape(len(a), -1)
    b = np.asarray(b, dtype=float).reshape(len(b), -1)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("dtw of an empty sequence")
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))                              # (n, m)
    if band is not None:
        i = np.arange(n)[:, None] * (m - 1) / max(n - 1, 1)
        j = np.arange(m)[None, :]
        cost = np.where(np.abs(i - j) <= band + 1e-9, cost, np.inf)
    total = np.full((n + 1, m + 1), np.inf)
    total[0, 0] = 0.0
    for k in range(2, n + m + 1):
        rows = np.arange(max(1, k - m), min(n, k - 1) + 1)
        cols = k - rows
        best = np.minimum(np.minimum(total[rows - 1, cols - 1], total[rows - 1, cols]), total[rows, cols - 1])
        total[rows, cols] = cost[rows - 1, cols - 1] + best
    if not np.isfinite(total[n, m]):
        raise ValueError("no warping path inside the band")
    # Backtrack for the path length (the diagonal first among equal predecessors).
    i, j, path = n, m, [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        candidates = ((total[i - 1, j - 1], i - 1, j - 1), (total[i - 1, j], i - 1, j), (total[i, j - 1], i, j - 1))
        _, i, j = min(candidates, key=lambda c: c[0])
        path.append((i - 1, j - 1))
    length = len(path)
    out = (float(total[n, m] / length), length, float(total[n, m]))
    return out + (np.array(path[::-1]),) if return_path else out


def path_errors(palm, hand, reference_palm, reference_hand, path):
    """``(palm, hand)``: the policy against the Reference frame each step is matched with along ``path``
    (index pairs into the policy's and the Reference's steps, e.g. dtw's on the palms), with the
    environment's frame-aligned definitions: the mean over the path of the worst Limb's Hand-base
    position error [m] (``palm`` ``(T, 2, 3)``) and of the worst Hand's joint RMS error [rad] (``hand``
    ``(T, 2, J)``). The diagonal path ``(t, t)`` gives the frame-aligned errors."""
    path = np.asarray(path)
    i, j = path[:, 0], path[:, 1]
    palm_error = np.linalg.norm(np.asarray(palm)[i] - np.asarray(reference_palm)[j], axis=-1).max(axis=-1)
    hand_error = np.sqrt(((np.asarray(hand)[i] - np.asarray(reference_hand)[j]) ** 2).mean(axis=-1)).max(axis=-1)
    return float(palm_error.mean()), float(hand_error.mean())
