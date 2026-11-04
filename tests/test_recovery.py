"""Grasp recovery's pieces on the CPU (training/bimanual_training/recovery.py, docs/adr/0003):
the Hand loss detector's hysteresis, the Re-entry frame, the re-anchoring of the lost Hand's
targets, the observation sizes, the windows found in basin_3, and a whole Recovery (loss,
frozen and rewound Phases, regrasp, resume) on a stand-in environment."""
import math
from types import SimpleNamespace

import pytest
import torch

from bimanual_training.motion_imitation_cfg import (
    RECOVERY_OBSERVATIONS_PER_LIMB,
    BimanualObjectImitationEnvCfg,
    object_observation_space,
)
from bimanual_training.placement import yaw_matrix
from bimanual_training.recovery import (
    GraspRecovery,
    detect,
    hold_window,
    lift_window,
    lowest_rim_height,
    reanchor,
    reentry_frame,
    yaw_of,
)
from bimanual_training.reference import Reference, palm_keypoints
from bimanual_training.rotations import quat_rotate

LOST_M, LOST_STEPS, REGAINED_M, REGAINED_STEPS = 0.08, 5, 0.05, 5


def _run_detector(distances, holding=True):
    """Feed one Hand's distances through the detector; ``lost`` after each step, as the environment keeps it."""
    lost = torch.zeros((1, 2), dtype=torch.bool)
    far = torch.zeros((1, 2), dtype=torch.long)
    near = torch.zeros((1, 2), dtype=torch.long)
    states = []
    for d in distances:
        distance = torch.tensor([[d, 0.0]])
        far, near, newly_lost, regained = detect(distance, torch.full((1, 2), holding), lost, far, near,
                                                 LOST_M, LOST_STEPS, REGAINED_M, REGAINED_STEPS)
        lost = (lost | newly_lost) & ~regained
        states.append(bool(lost[0, 0]))
    return states


def test_detector_needs_consecutive_steps_to_lose():
    # Four steps out, one back in, four out: never five in a row.
    assert not any(_run_detector([0.1] * 4 + [0.01] + [0.1] * 4))
    assert _run_detector([0.1] * 5) == [False] * 4 + [True]


def test_detector_only_while_the_hand_holds():
    assert not any(_run_detector([0.2] * 10, holding=False))


def test_detector_hysteresis():
    # Lost after 5 steps beyond 8 cm; 6 cm is neither lost nor regained: it stays lost.
    states = _run_detector([0.1] * 5 + [0.06] * 10)
    assert all(states[4:])
    # Regained after 5 steps within 5 cm, not 4.
    states = _run_detector([0.1] * 5 + [0.03] * 4 + [0.06] + [0.03] * 5)
    assert all(states[4:14]) and not states[14]


def test_reanchor_translates_and_turns_about_the_grip_point():
    points = torch.tensor([[[1.0, 0.0, 0.5], [0.0, 2.0, 0.0]]])                        # (1, 2, 3)
    reference_grip = torch.tensor([[1.0, 1.0, 0.0]])
    grip = torch.tensor([[0.0, 0.0, 1.0]])
    # Pure translation.
    moved = reanchor(points, reference_grip, torch.zeros(1), grip, torch.zeros(1))
    torch.testing.assert_close(moved, points - reference_grip + grip)
    # 90 degrees: (0, -1, 0.5) from the grip turns to (1, 0, 0.5); heights are kept.
    moved = reanchor(points, reference_grip, torch.tensor([0.3]), grip, torch.tensor([0.3 + math.pi / 2]))
    torch.testing.assert_close(moved[0, 0], torch.tensor([1.0, 0.0, 1.5]))
    torch.testing.assert_close(moved[0, 1], torch.tensor([-1.0, -1.0, 1.0]))
    # The grip point itself maps onto the new grip point; distances to it are kept.
    moved = reanchor(reference_grip.unsqueeze(1), reference_grip, torch.zeros(1), grip, torch.tensor([1.0]))
    torch.testing.assert_close(moved[:, 0], grip)


def test_yaw_of_follows_the_bars_at_any_tilt():
    yaw = 0.7
    turn = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
    assert abs(float(yaw_of(turn)) - yaw) < 1e-6
    # Swinging 65 degrees about the bars (the body's y axis) after the yaw leaves the heading alone.
    swing = torch.tensor([0.0, math.sin(0.5 * math.radians(65)), 0.0, math.cos(0.5 * math.radians(65))])
    from bimanual_training.rotations import quat_multiply
    assert abs(float(yaw_of(quat_multiply(turn, swing))) - yaw) < 1e-6


def test_reentry_frame_picks_the_nearest_frame_seen_from_the_grip_point():
    torch.manual_seed(0)
    frames = 50
    position = torch.cumsum(torch.rand(frames, 3) * 0.02, dim=0)                         # a moving palm
    quat = torch.nn.functional.normalize(torch.randn(frames, 4), dim=-1)
    reference_keypoints = palm_keypoints(position, quat)                                  # (F, 4, 3)
    reference_grip = torch.tensor([0.3, 0.1, 0.2]).expand(frames, 3)
    reference_yaw = torch.full((frames,), 0.2)
    # Now: the basin moved and turned; the Hand is where frame 17 would put it relative to the grip.
    grip, yaw = torch.tensor([[1.0, -0.5, 0.4]]), torch.tensor([0.2 + 0.9])
    keypoints = reanchor(reference_keypoints[17:18], reference_grip[:1], reference_yaw[:1], grip, yaw)
    frame = reentry_frame(keypoints, grip, yaw, reference_keypoints.unsqueeze(0), reference_grip.unsqueeze(0),
                          reference_yaw, torch.tensor([40]))
    assert int(frame) == 17
    # Only frames before the Hand's closure (end) count.
    frame = reentry_frame(keypoints, grip, yaw, reference_keypoints.unsqueeze(0), reference_grip.unsqueeze(0),
                          reference_yaw, torch.tensor([10]))
    assert int(frame) < 10
    frame = reentry_frame(keypoints, grip, yaw, reference_keypoints.unsqueeze(0), reference_grip.unsqueeze(0),
                          reference_yaw, torch.tensor([40]), begin=torch.tensor([20]))
    assert 20 <= int(frame) < 40


def test_observation_sizes():
    assert [object_observation_space(name)
            for name in ("cube", "basin", "book", "basin_cube", "bag", "bag_sealed", "bag_original")] \
        == [223, 223, 231, 241, 255, 255, 255]
    assert RECOVERY_OBSERVATIONS_PER_LIMB == 5
    assert object_observation_space("basin", recovery_enabled=True) == 233
    assert BimanualObjectImitationEnvCfg().recovery_enabled is False


def test_windows_found_in_basin_3():
    reference = Reference.load("basin_3")
    lift = lift_window(reference.object_pose[:, 2])
    assert 670 <= lift[0] <= 700 and 900 <= lift[1] <= 960            # leaves the table ~684
    closure = reference.q[..., 6:].abs().mean(dim=-1)
    # Distances from a fixed point: the window follows the closure where the Grip point stays near.
    starts = [hold_window(closure[:, limb], torch.zeros(reference.frames), 0.05)[0] for limb in range(2)]
    assert 390 <= starts[0] <= 420 and 610 <= starts[1] <= 640          # left ~398, right ~625


# ---------------------------------------------------------------- a whole Recovery


class StandIn:
    """The parts of BimanualObjectImitationEnv that GraspRecovery reads, on the CPU: the basin at
    ``object_pose`` and the Hand bases at ``palm`` (both set by the test), basin_3 as the Reference."""

    def __init__(self, num_envs=2, **settings):
        from bimanual_training.basin import grip_points_in_body

        self.cfg = BimanualObjectImitationEnvCfg()
        self.cfg.recovery_enabled = True
        self.cfg.rsi_start_index = 0
        for key, value in settings.items():
            setattr(self.cfg, key, value)
        self.device = "cpu"
        self.num_envs = num_envs
        self.reference = Reference.load("basin_3")
        self.grip_in_body = torch.tensor(grip_points_in_body())
        self.default_hand = self.reference.q[:, :, 6:].mean(dim=0)
        self.joint_lower = torch.full((2, 26), -3.0)
        self.joint_upper = torch.full((2, 26), 3.0)
        self.reference_index = torch.zeros(num_envs, dtype=torch.long)
        self.position_targets = torch.zeros((num_envs, 2, 26))
        self.set_frame(torch.zeros(num_envs, dtype=torch.long))

    def set_frame(self, frame):
        """Basin and Hands exactly as the Reference has them at ``frame``."""
        self.object = self.reference.object_pose[frame].clone()
        self.palm = (self.reference.palm_position[frame].clone(), self.reference.palm_quat[frame].clone())

    def ref(self, key, index, env_ids=None):
        return getattr(self.reference, key)[index]

    def palm_pose(self):
        return self.palm

    def object_pose(self):
        return self.object[:, :3], self.object[:, 3:7]

    def grip_points(self):
        quat = self.object[:, 3:7].unsqueeze(1).expand(-1, 2, -1)
        return self.object[:, None, :3] + quat_rotate(quat, self.grip_in_body.expand(self.num_envs, -1, -1))


def _step(env, recovery, frames=1):
    for _ in range(frames):
        recovery.advance()


def test_recovery_freezes_rewinds_and_resumes():
    env = StandIn(recovery_recover_any_loss=True)
    recovery = GraspRecovery(env)
    start = torch.tensor([780, 780])
    env.reference_index[:] = start
    recovery.reset(torch.arange(2), start)
    # Env 0: its left Hand slides 15 cm off the bar; env 1 follows the Reference.
    for _ in range(5):
        index = env.reference_index + 1
        env.set_frame(index)
        position, quat = env.palm
        position[0, 0] += torch.tensor([0.15, 0.0, 0.0])
        recovery.advance()
    assert recovery.in_recovery.tolist() == [True, False]
    assert recovery.lost[0].tolist() == [True, False] and not recovery.hand_lost.any()
    frozen = int(env.reference_index[0])
    assert frozen == 785 and int(env.reference_index[1]) == 785
    reentry = int(recovery.limb_index[0, 0])
    assert reentry < int(recovery.hold_start[0]) and int(recovery.limb_index[0, 1]) == frozen
    assert int(recovery.reentry[0]) == reentry
    # The holding Hand's Grip point target is where it was at the loss.
    torch.testing.assert_close(recovery.held_grip[0], env.grip_points()[0, 1])

    # Frozen Phase, the lost Hand replaying: three more steps away from the bar.
    _step(env, recovery, 3)
    assert int(env.reference_index[0]) == frozen and int(env.reference_index[1]) == 788
    assert int(recovery.limb_index[0, 0]) == reentry + 3 and int(recovery.limb_index[0, 1]) == frozen
    # The lost Hand's palm targets are the Reference's at its own frame, moved with its Grip point.
    targets = recovery.limb_ref("palm_position")
    frame = reentry + 3
    turn = yaw_matrix(yaw_of(env.object[0, 3:7]) - yaw_of(env.reference.object_pose[frame, 3:7]))
    expected = turn @ (env.reference.palm_position[frame, 0] - recovery.reference_grip[frame, 0]) + env.grip_points()[0, 0]
    torch.testing.assert_close(targets[0, 0], expected)
    torch.testing.assert_close(targets[0, 1], env.reference.palm_position[frozen, 1])
    observation = recovery.observations().view(2, 2, RECOVERY_OBSERVATIONS_PER_LIMB)
    assert observation[0, :, 3].tolist() == [1.0, 0.0]                     # lost bits

    # The left Hand back on the bar with the basin at the frozen frame: resumed after 5 steps.
    env.object[0] = env.reference.object_pose[frozen]
    env.palm[0][0] = env.reference.palm_position[frozen].clone()
    env.palm[1][0] = env.reference.palm_quat[frozen].clone()
    _step(env, recovery, 4)
    assert bool(recovery.in_recovery[0])
    _step(env, recovery, 1)
    assert not bool(recovery.in_recovery[0]) and bool(recovery.resumed[0])
    assert recovery.limb_index[0].tolist() == [frozen, frozen] and not recovery.lost[0].any()
    _step(env, recovery, 1)
    assert recovery.limb_index[0].tolist() == [frozen + 1, frozen + 1]


def test_a_loss_the_policy_caused_ends_the_episode():
    env = StandIn()
    recovery = GraspRecovery(env)
    start = torch.tensor([780, 780])
    env.reference_index[:] = start
    recovery.reset(torch.arange(2), start)
    for _ in range(5):
        env.set_frame(env.reference_index + 1)
        env.palm[0][:, 1] += torch.tensor([-0.15, 0.0, 0.0])              # both envs' right Hands
        recovery.advance()
    assert recovery.hand_lost.tolist() == [True, True] and not recovery.in_recovery.any()


def test_forced_release_opens_the_hand_and_ends_in_a_recovery():
    env = StandIn(recovery_forced_release_frame=790, recovery_forced_release_hand="right")
    recovery = GraspRecovery(env)
    start = torch.tensor([785, 785])
    env.reference_index[:] = start
    recovery.reset(torch.arange(2), start)
    steps = env.cfg.recovery_release_steps
    for step in range(25):
        env.set_frame(env.reference_index + 1)
        recovery.advance()
        # The Hands never leave the bars here, yet the release's end is a loss of its Hand: a Recovery,
        # which resumes once the Hand has been back on its bar for 5 steps (a quick re-hook).
        ended = step >= 4 + steps
        assert recovery.entered.tolist() == [ended] * 2 and not recovery.lost[:, 0].any() and not recovery.hand_lost.any()
        if step == 4 + steps:
            assert recovery.in_recovery.all() and recovery.lost[:, 1].all()
            assert (recovery.limb_index[:, 1] < recovery.hold_start[1]).all()          # rewound to its Re-entry frame
            assert (recovery.release_end_distance >= 0).all()
        if step == 4 + steps + env.cfg.recovery_regained_steps:
            assert recovery.resumed.all() and not recovery.in_recovery.any()
        env.position_targets.fill_(0.5)
        recovery.override_targets()
        released = 4 <= step < 4 + steps
        assert torch.equal(env.position_targets[:, 1, 6:] == recovery.open_hand[1], torch.full((2, 20), released))
        assert (env.position_targets[:, 0, 6:] == 0.5).all() and (env.position_targets[:, :, :6] == 0.5).all()
        # From the release until the Recovery resumes.
        assert recovery.loss_allowed().tolist() == [4 <= step < 4 + steps + env.cfg.recovery_regained_steps] * 2
    assert recovery.released.all()


@pytest.mark.parametrize("yaw", [0.0, 0.8])
def test_reanchor_matches_yaw_matrix(yaw):
    points = torch.randn(3, 4, 3)
    moved = reanchor(points, torch.zeros(3, 3), torch.zeros(3), torch.zeros(3, 3), torch.full((3,), yaw))
    torch.testing.assert_close(moved, points @ yaw_matrix(torch.tensor(yaw)).T)


def test_forced_release_drives_the_hand_away_from_its_bar():
    env = StandIn(recovery_forced_release_frame=786)
    recovery = GraspRecovery(env)
    start = torch.tensor([785, 785])
    env.reference_index[:] = start
    recovery.reset(torch.arange(2), start)
    recovery.release_hand[:] = torch.tensor([0, 1])                     # env 0 the left Hand, env 1 the right
    env.set_frame(env.reference_index + 1)
    recovery.advance()
    twist = torch.full((2, 2, 6), 0.3)
    retreat = recovery.override_twist(twist)
    speed = env.cfg.recovery_release_retreat_speed_m_s / env.cfg.arm_translation_speed_m_per_s
    down = env.cfg.recovery_release_retreat_down_speed_m_s / env.cfg.arm_translation_speed_m_per_s
    # Away from the basin's centre along its x axis (nearly world x here) and down, no rotation.
    assert float(retreat[0, 0, 0]) > 0.95 * speed and float(retreat[1, 1, 0]) < -0.95 * speed
    torch.testing.assert_close(retreat[[0, 1], [0, 1], 0:2].norm(dim=-1), torch.full((2,), speed))
    torch.testing.assert_close(retreat[[0, 1], [0, 1], 2], torch.full((2,), -down))
    assert (retreat[[0, 1], [0, 1], 3:6] == 0).all()
    torch.testing.assert_close(retreat[[0, 1], [1, 0]], twist[[0, 1], [1, 0]])      # the other Limbs untouched


@pytest.mark.parametrize("hold", [False, True])
def test_hold_other_arm_zeroes_the_other_twist_only_during_the_release(hold):
    env = StandIn(recovery_forced_release_frame=786, recovery_release_hold_other_arm=hold)
    recovery = GraspRecovery(env)
    start = torch.tensor([785, 785])
    env.reference_index[:] = start
    recovery.reset(torch.arange(2), start)
    recovery.release_hand[:] = torch.tensor([0, 1])                     # env 0 the left Hand, env 1 the right
    twist = torch.full((2, 2, 6), 0.3)
    released, other = ([0, 1], [0, 1]), ([0, 1], [1, 0])
    steps = env.cfg.recovery_release_steps
    for step in range(steps + 2):
        env.set_frame(env.reference_index + 1)
        recovery.advance()
        executed = recovery.override_twist(twist)
        releasing = step < steps
        assert bool((recovery.release_left > 0).all()) == releasing
        # The released Limb retreats during the release, follows the policy after it.
        assert torch.equal(executed[released] == twist[released], torch.full((2, 6), not releasing))
        expected = torch.zeros(2, 6) if hold and releasing else twist[other]
        torch.testing.assert_close(executed[other], expected)
        recovery.override_targets()


# ---------------------------------------------------------------- the Table forbidden in a Recovery


def test_lowest_rim_height_is_the_lowest_point_of_the_bottom_circle():
    from bimanual_dg5fs import scene

    torch.manual_seed(0)
    quat = torch.nn.functional.normalize(torch.randn(64, 4), dim=-1)
    position = torch.randn(64, 3)
    angle = torch.linspace(0.0, 2.0 * math.pi, 3601)[:-1]
    radius = scene.BASIN_BOTTOM_RADIUS
    rim = torch.stack((radius * angle.cos(), radius * angle.sin(), torch.zeros_like(angle)), dim=-1)     # (P, 3)
    points = position.unsqueeze(1) + quat_rotate(quat.unsqueeze(1).expand(-1, len(rim), -1),
                                                 rim.unsqueeze(0).expand(len(quat), -1, -1))
    torch.testing.assert_close(lowest_rim_height(position, quat), points[..., 2].min(dim=1).values,
                               atol=1e-5, rtol=0.0)
    # Level: the origin's height; tilted 15 deg: radius * sin(15 deg) lower.
    tilt = math.radians(15.0)
    level = torch.tensor([[0.0, 0.0, 0.0, 1.0], [math.sin(tilt / 2), 0.0, 0.0, math.cos(tilt / 2)]])
    heights = lowest_rim_height(torch.tensor([[0.0, 0.0, 0.1]] * 2), level)
    torch.testing.assert_close(heights, torch.tensor([0.1, 0.1 - radius * math.sin(tilt)]))


def _released_into_a_recovery(clearance, release_frame=790, rim_from_step=None, rim=None):
    """basin_3 from 5 frames before ``release_frame``, the right Hand released there: both envs in a
    Recovery once the release ends; from step ``rim_from_step`` on the basin is kept with its rim
    ``rim`` above the Table. Returns the environment, the recovery and each step's on_table."""
    env = StandIn(recovery_forced_release_frame=release_frame, recovery_forced_release_hand="right",
                  recovery_table_clearance_m=clearance)
    recovery = GraspRecovery(env)
    start = torch.tensor([release_frame - 5] * 2)
    env.reference_index[:] = start
    recovery.reset(torch.arange(2), start)
    entry = 4 + env.cfg.recovery_release_steps
    on_table = []
    for step in range(entry + 1):
        env.set_frame(env.reference_index + 1)
        if rim_from_step is not None and step >= rim_from_step:
            _set_rim(env, rim)
        recovery.advance()
        on_table.append(recovery.on_table.tolist())
        recovery.override_targets()
    assert recovery.in_recovery.all() and recovery.entered.all()
    return env, recovery, on_table


def _set_rim(env, rim, envs=slice(None)):
    from bimanual_dg5fs import scene

    # The basin moved up or down with both Hand bases, so the Hands keep their Grip points.
    shift = rim - (lowest_rim_height(env.object[envs, :3], env.object[envs, 3:7]) - scene.TABLE_TOP_Z)
    env.object[envs, 2] += shift
    env.palm[0][envs, :, 2] += shift.unsqueeze(-1)


def test_the_table_ends_a_recovery_when_forbidden():
    env, recovery, on_table = _released_into_a_recovery(0.03)
    assert not any(any(row) for row in on_table)
    assert recovery.table_armed.all() and float(recovery.rim_clearance.min()) > 0.1     # lifted ~13 cm
    _set_rim(env, 0.02, envs=slice(0, 1))
    recovery.advance()
    assert recovery.on_table.tolist() == [True, False] and recovery.termination().tolist() == [True, False]
    torch.testing.assert_close(recovery.rim_clearance[0], torch.tensor(0.02))
    log = {}
    recovery.log_episodes(torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), log)
    assert float(log["Episode/recovery_table_termination_fraction"]) == 0.5


def test_lowering_the_basin_during_the_release_ends_the_recovery_at_once():
    # Lifted 13 cm at the release, set down before its end: the Recovery's first step ends it.
    _, recovery, on_table = _released_into_a_recovery(0.03, rim_from_step=10, rim=0.01)
    assert not any(any(row) for row in on_table[:-1]) and on_table[-1] == [True, True]


def test_a_release_near_lift_off_ends_only_after_the_rim_rose_above_the_clearance():
    # basin_3's rim is 0.6 cm above the Table at lift-off (684): released at 690 and kept low, no
    # Table termination at the Recovery's start; once 5 cm up, lowering it under 3 cm ends it.
    env, recovery, on_table = _released_into_a_recovery(0.03, release_frame=690, rim_from_step=0, rim=0.01)
    assert not any(any(row) for row in on_table) and not recovery.table_armed.any()
    # (The Hands stay on their bars: the Recovery resumes 5 steps after its start.)
    for _ in range(2):
        recovery.advance()
        assert not recovery.on_table.any() and not recovery.table_armed.any()
    _set_rim(env, 0.05)
    recovery.advance()
    assert recovery.table_armed.all() and not recovery.on_table.any()
    _set_rim(env, 0.029)
    recovery.advance()
    assert recovery.in_recovery.all() and recovery.on_table.all()


def test_the_table_is_allowed_by_default():
    env, recovery, on_table = _released_into_a_recovery(None, rim_from_step=10, rim=0.0)
    assert not any(any(row) for row in on_table)
    _set_rim(env, 0.0)
    recovery.advance()
    assert not recovery.on_table.any() and not recovery.termination().any()
    log = {}
    recovery.log_episodes(torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), log)
    assert "Episode/recovery_table_termination_fraction" not in log
    assert BimanualObjectImitationEnvCfg().recovery_table_clearance_m is None
