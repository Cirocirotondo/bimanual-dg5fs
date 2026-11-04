"""The Step rewind's pieces on the CPU (training/bimanual_training/rewind.py, docs/adr/0004): the cube
out and at-rest detector, the windows found in basin_cube_1_lift, the first-frame targets of a
Set-down, the re-anchoring after it (translation and folded yaw, both Steps), the exit condition,
the GR1 guard (a cube out the policy caused ends the episode, a removal the environment made starts
a Set-down), the teleport, and the observation sizes, on a stand-in environment."""
import math

import pytest
import torch

from bimanual_dg5fs import scene
from bimanual_training.motion_imitation_cfg import (
    REWIND_OBSERVATIONS,
    BimanualObjectImitationEnvCfg,
    object_observation_space,
)
from bimanual_training.placement import yaw_matrix, yaw_quaternion
from bimanual_training.reference import Reference, palm_keypoints
from bimanual_training.rewind import (
    CUBE_REST_Z,
    StepRewind,
    basin_inner_radius,
    blend_weight,
    cube_in_basin,
    cube_out,
    in_box,
    move_points,
    resting_on_table,
    sample_cube_xy,
)
from bimanual_training.rotations import quat_multiply, quat_rotate


# ---------------------------------------------------------------- detector


def test_cube_out_inside_outside_and_below():
    relative = torch.tensor([
        [0.036, 0.020, 0.082],        # resting in the basin (the Reference's)
        [0.0, 0.0, 0.30],             # held above the basin: not out (not in either)
        [0.30, 0.0, 0.05],            # beside the basin
        [0.0, 0.0, -0.01],            # below its bottom
        [0.0, 0.20, 0.10],            # outside the wall at that height
    ])
    assert cube_out(relative).tolist() == [False, False, True, True, True]
    assert cube_in_basin(relative).tolist() == [True, False, False, False, False]
    # The inner radius widens from the bottom to the rim and stays at the rim's above it.
    radius = basin_inner_radius(torch.tensor([0.0, scene.BASIN_HEIGHT, 1.0]))
    assert radius[0] == pytest.approx(scene.BASIN_BOTTOM_RADIUS - scene.BASIN_WALL)
    assert radius[1] == pytest.approx(radius[2]) and radius[1] > radius[0]


def test_resting_on_the_table():
    position = torch.tensor([[0.0, -0.3, CUBE_REST_Z + 0.005], [0.0, -0.3, CUBE_REST_Z + 0.02],
                             [0.0, -0.3, CUBE_REST_Z]])
    speed = torch.tensor([0.01, 0.01, 0.2])
    assert resting_on_table(position, speed, 0.01, 0.05).tolist() == [True, False, False]


def test_windows_found_in_basin_cube_1_lift():
    rewind = StepRewind(StandIn())
    assert 975 <= rewind.detect_start <= 1000 and rewind.detect_end == 2200
    assert 1000 <= rewind.release <= 1020                  # the cube settles in the basin ~1006-1012
    assert 590 <= rewind.carry_start <= 620                # the cube leaves the Table
    assert rewind.lift[0] == 1945 and rewind.peak == 2194
    assert (rewind.removal_min, rewind.removal_max) == (1965, 2194)
    assert 490 <= rewind.grasp <= 530                      # both Hands pinch the cube ~510


def test_the_truncated_reference_keeps_its_source_and_phase_mapping():
    from bimanual_training.reference import reference_info

    full, cut = Reference.load("basin_cube_1"), Reference.load("basin_cube_1_lift")
    assert cut.frames == 2201 and cut.extra_objects == ("cube",)
    for key in ("q", "palm_keypoints", "object_pose", "cube_pose", "fingertips"):
        torch.testing.assert_close(getattr(cut, key), getattr(full, key)[:2201], rtol=0, atol=0)
    info = reference_info("basin_cube_1_lift")
    assert info["phase_last_index_of_source"] == full.last_index == 2606
    assert info["truncated_from"] == {"reference": "basin_cube_1", "frames": 2607, "end_frame": 2200}
    assert BimanualObjectImitationEnvCfg().phase_last_index is None
    # The hand actions' default pose is the source's mean hand pose, not the cut's.
    torch.testing.assert_close(torch.tensor(info["default_hand_of_source"]), full.q[:, :, 6:].mean(dim=0))
    assert (cut.q[:, :, 6:].mean(dim=0) - full.q[:, :, 6:].mean(dim=0)).abs().max() > 0.01


def test_observation_sizes():
    assert REWIND_OBSERVATIONS == 1
    assert object_observation_space("basin_cube") == 241
    assert object_observation_space("basin_cube", rewind_enabled=True) == 242
    assert BimanualObjectImitationEnvCfg().rewind_enabled is False


# ---------------------------------------------------------------- a stand-in environment


class StandIn:
    """The parts of BimanualObjectImitationEnv that StepRewind reads, on the CPU: the basin, the cube
    and the Hand bases where the test puts them (set_frame: as the Reference has them), basin_cube_1_lift
    as the Reference."""

    def __init__(self, num_envs=2, **settings):
        self.cfg = BimanualObjectImitationEnvCfg()
        self.cfg.object = "basin_cube"
        self.cfg.rewind_enabled = True
        self.cfg.rsi_start_index = 0
        for key, value in settings.items():
            setattr(self.cfg, key, value)
        self.device = "cpu"
        self.num_envs = num_envs
        self.reference = Reference.load("basin_cube_1_lift")
        self.reference_index = torch.zeros(num_envs, dtype=torch.long)
        self.palm_violation_steps = torch.zeros(num_envs, dtype=torch.long)
        self.hand_violation_steps = torch.zeros(num_envs, dtype=torch.long)
        self.extra_violation_steps = torch.zeros(num_envs, dtype=torch.long)
        self.cube_velocity = torch.zeros((num_envs, 3))
        self.basin_velocity = torch.zeros((num_envs, 3))
        self.rewind = None
        self.set_frame(torch.zeros(num_envs, dtype=torch.long))

    def set_frame(self, frame):
        """Basin, cube and Hands exactly as the Reference has them at ``frame``."""
        self.object = self.reference.object_pose[frame].clone()
        self.cube = self.reference.cube_pose[frame].clone()
        self.palm = (self.reference.palm_position[frame].clone(), self.reference.palm_quat[frame].clone())
        self.q = self.reference.q[frame].clone()
        self.tips = self.reference.fingertips[frame].clone()

    def fingertips(self):
        return self.tips

    def ref(self, key, index, env_ids=None):
        if self.rewind is None:
            return getattr(self.reference, key)[index]
        return self.rewind.ref(key, index, env_ids)

    def palm_pose(self):
        return self.palm

    def object_pose(self):
        return self.object[:, :3], self.object[:, 3:7]

    def object_linear_velocity(self):
        return self.basin_velocity

    def cube_state(self):
        return self.cube[:, :3], self.cube[:, 3:7], self.cube_velocity

    def cube_pose(self):
        """The symmetry closest to the Reference's current orientation: here the yaw folded."""
        from bimanual_training.cuboid_symmetry import cuboid_rotation_symmetries

        symmetries = cuboid_rotation_symmetries((0.075,) * 3).to(torch.float32)
        reference = self.ref("cube_pose", self.reference_index)[:, 3:7]
        candidates = quat_multiply(self.cube[:, 3:7].unsqueeze(1).expand(-1, 24, -1),
                                   symmetries.unsqueeze(0).expand(self.num_envs, -1, -1))
        best = (candidates * reference.unsqueeze(1)).sum(-1).abs().argmax(dim=1)
        return self.cube[:, :3], candidates[torch.arange(self.num_envs), best]

    def write_cube_pose(self, env_ids, pose):
        self.cube[env_ids] = pose
        self.cube_velocity[env_ids] = 0.0


def _make(num_envs=2, start=2000, **settings):
    env = StandIn(num_envs, **settings)
    rewind = StepRewind(env)
    env.rewind = rewind
    ids = torch.arange(num_envs)
    begin = rewind.choose_start(ids, torch.full((num_envs,), start))
    env.reference_index[:] = begin
    env.set_frame(begin)
    rewind.reset(ids, begin)
    return env, rewind


def _follow(env, rewind, steps=1):
    """Steps with the basin and the Hands on the Reference (and the cube where it is)."""
    for _ in range(steps):
        cube = env.cube.clone()
        env.set_frame((env.reference_index + 1).clamp(max=env.reference.last_index))
        env.cube = cube
        rewind.advance()


def _on_table(xy, yaw=0.0):
    count = len(xy)
    quat = yaw_quaternion(torch.full((count,), float(yaw)))
    return torch.cat((torch.as_tensor(xy, dtype=torch.float32), torch.full((count, 1), CUBE_REST_Z), quat), dim=-1)


# ---------------------------------------------------------------- GR1 guard


def test_a_cube_out_the_policy_caused_ends_the_episode():
    env, rewind = _make(start=2000)
    # Env 0: the cube put on the Table by the policy (no removal): out after grace_steps steps, cube_lost.
    lost = []
    env.cube[0] = _on_table([[0.0, -0.25]])[0]
    for _ in range(env.cfg.grace_steps):
        _follow(env, rewind)
        lost.append(rewind.cube_lost.tolist())
    assert lost[-1] == [True, False] and not any(row[0] for row in lost[:-1])
    assert not rewind.awaiting.any() and not rewind.setdown.any()


def test_any_removal_lets_a_policy_caused_out_rewind_in_evaluation():
    env, rewind = _make(start=2000, rewind_any_removal=True)
    env.cube[0] = _on_table([[0.0, -0.25]])[0]
    _follow(env, rewind, env.cfg.grace_steps)
    assert not rewind.cube_lost.any() and rewind.awaiting.tolist() == [True, False]


def test_an_environment_removal_starts_a_setdown_once_the_cube_rests():
    env, rewind = _make(start=1990, rewind_removal_frame=2000)
    _follow(env, rewind, 10)                                  # frames 1991..2000: removed at 2000
    assert rewind.removed.all() and rewind.awaiting.all() and rewind.allowed.all()
    cube = env.cube[:, :3]
    assert torch.allclose(cube[:, 2], torch.full((2,), float(env.reference.cube_pose[0, 2])))
    assert in_box(cube[:, :2], rewind.box_centre, env.cfg.rewind_cube_box_m).all()
    # Clear of the basin (where it is, and its first frame) and of the Hands.
    assert ((cube[:, :2] - env.object[:, :2]).norm(dim=-1) > scene.BASIN_TOP_RADIUS + 0.075).all()
    # At rest for rewind_rest_steps steps: the Set-down, the Phase frozen from then on.
    _follow(env, rewind, env.cfg.rewind_rest_steps)
    assert rewind.setdown.all() and rewind.entered.all() and not rewind.cube_lost.any()
    frozen = env.reference_index.clone()
    _follow(env, rewind, 3)
    assert torch.equal(env.reference_index, frozen)
    assert rewind.observations().squeeze(1).tolist() == [1.0, 1.0]
    torch.testing.assert_close(rewind.cube_rest, cube)


def test_a_second_cube_out_after_the_rewind_ends_the_episode():
    env, rewind = _make(num_envs=1, start=1990, rewind_any_removal=True)
    rewind.rewound[:] = True
    rewind.removed[:] = True
    env.cube[0] = _on_table([[0.0, -0.25]])[0]
    _follow(env, rewind, env.cfg.grace_steps)
    assert rewind.cube_lost.tolist() == [True]


def test_failure_start_teleports_the_cube_at_a_lifted_frame():
    env = StandIn(4, rewind_failure_start_probability=1.0, rewind_removal_probability=0.0)
    env.cfg.rsi_start_index = None                          # training
    rewind = StepRewind(env)
    env.rewind = rewind
    ids = torch.arange(4)
    start = rewind.choose_start(ids, torch.zeros(4, dtype=torch.long))
    assert ((start >= rewind.removal_min) & (start <= rewind.removal_max)).all()
    env.reference_index[:] = start
    env.set_frame(start)
    rewind.reset(ids, start)
    assert rewind.failure_start.all() and rewind.awaiting.all() and rewind.allowed.all()
    assert (env.cube[:, 2] - CUBE_REST_Z).abs().max() < 0.01


def test_the_cube_at_rest_outside_the_box_or_under_the_basin_is_lost():
    env, rewind = _make(start=1990, rewind_any_removal=True)
    rewind.awaiting[:] = True
    rewind.removed[:] = True
    env.cube[:] = _on_table([[0.0, 0.2], [0.0, -0.58]])      # beyond the box; where the basin sets down
    _follow(env, rewind, env.cfg.rewind_rest_steps)
    assert rewind.cube_lost.tolist() == [True, True] and not rewind.setdown.any()


def test_teleport_samples_inside_the_box_clear_of_exclusions():
    torch.manual_seed(0)
    centre = torch.tensor([0.0, -0.265])
    basin = torch.tensor([[0.0, -0.58]]).expand(500, 2)
    xy = sample_cube_xy(500, centre, 0.10, 0.35, [(basin, 0.31)])
    assert in_box(xy, centre, 0.35).all()
    assert ((xy - basin).norm(dim=-1) >= 0.31).all()
    assert xy.std(dim=0).min() > 0.05                        # spread, not stuck at the centre


# ---------------------------------------------------------------- Set-down targets, exit, re-anchoring


def _in_setdown(start=2100, **settings):
    env, rewind = _make(start=start, rewind_any_removal=True, **settings)
    rewind.removed[:] = True
    rewind.entered[:] = True
    rewind.setdown[0] = True                                  # env 0 in a Set-down, env 1 nominal
    return env, rewind


def test_the_setdown_targets_are_the_first_frame():
    env, rewind = _in_setdown()
    index = env.reference_index
    for key in ("palm_keypoints", "q", "object_pose", "fingertips", "palm_position"):
        values = env.ref(key, index)
        torch.testing.assert_close(values[0], getattr(env.reference, key)[0])
        torch.testing.assert_close(values[1], getattr(env.reference, key)[2100])
    # With explicit env ids, as the evaluation reads env 0.
    torch.testing.assert_close(env.ref("object_pose", index[:1], env_ids=torch.tensor([0]))[0],
                               env.reference.object_pose[0])


def test_the_exit_needs_the_basin_down_at_rest_and_both_hands_home():
    env, rewind = _in_setdown()
    env.cube[0] = _on_table([[0.1, -0.2]], yaw=math.radians(100.0))[0]
    # Basin and Hands still at the lifted frame: no exit.
    rewind.advance()
    assert bool(rewind.setdown[0]) and int(env.reference_index[0]) == 2100
    # Basin back down, Hands home, but the basin still moving: no exit.
    env.object[0] = env.reference.object_pose[0]
    env.palm[0][0] = env.reference.palm_position[0]
    env.palm[1][0] = env.reference.palm_quat[0]
    env.basin_velocity[0] = torch.tensor([0.1, 0.0, 0.0])
    rewind.advance()
    assert bool(rewind.setdown[0])
    # One Hand 15 cm off: no exit.
    env.basin_velocity[0] = 0.0
    env.palm[0][0, 1] += torch.tensor([0.15, 0.0, 0.0])
    rewind.advance()
    assert bool(rewind.setdown[0])
    env.palm[0][0, 1] = env.reference.palm_position[0, 1]
    rewind.advance()
    assert not bool(rewind.setdown[0]) and bool(rewind.rewound[0]) and bool(rewind.exited_now[0])
    assert int(env.reference_index[0]) == 0 and int(env.reference_index[1]) == 2104
    assert rewind.observations()[0, 0] == 0.0
    # The cube's yaw (100 degrees) folded by its symmetry into [-45, 45]: 10 degrees.
    assert float(rewind.cube_yaw[0]) == pytest.approx(math.radians(10.0), abs=1e-4)


def test_the_setdown_times_out():
    env, rewind = _in_setdown(rewind_setdown_steps=3)
    env.cube[0] = _on_table([[0.1, -0.2]])[0]
    timed_out = []
    for _ in range(3):
        rewind.advance()
        timed_out.append(bool(rewind.timed_out[0]))
    assert timed_out == [False, False, True] and bool(rewind.termination()[0])


def _rewound(cube_xy=(0.10, -0.20), cube_yaw_deg=100.0, basin_shift=(0.03, -0.02), basin_yaw_deg=8.0, **settings):
    """An env that has just left its Set-down: the cube at ``cube_xy`` turned ``cube_yaw_deg``, the basin
    set down ``basin_shift`` from its first frame, turned ``basin_yaw_deg``."""
    env, rewind = _in_setdown(**settings)
    env.cube[0] = _on_table([cube_xy], yaw=math.radians(cube_yaw_deg))[0]
    basin = env.reference.object_pose[0].clone()
    basin[:2] += torch.tensor(basin_shift)
    basin[3:7] = quat_multiply(yaw_quaternion(torch.tensor(math.radians(basin_yaw_deg))), basin[3:7])
    env.object[0] = basin
    env.palm[0][0] = env.reference.palm_position[0]
    env.palm[1][0] = env.reference.palm_quat[0]
    rewind.advance()
    assert bool(rewind.rewound[0])
    return env, rewind


def _expected(env, points, pivot_from, pivot_to, yaw_deg):
    turn = yaw_matrix(torch.tensor(math.radians(yaw_deg)))
    return (turn @ (points - pivot_from).unsqueeze(-1)).squeeze(-1) + pivot_to


def test_step_1_is_reanchored_to_the_cube_with_its_folded_yaw():
    env, rewind = _rewound()
    reference = env.reference
    cube_from = reference.cube_pose[0, :3]
    cube_to = torch.tensor([0.10, -0.20, float(cube_from[2])])
    # The Hands' targets at frame 0 are where the exit left the Hands (no jump), the cube's anchor ramping
    # in to the grasp: a third of the way at a third of it.
    torch.testing.assert_close(env.ref("palm_keypoints", torch.tensor([0, 0]))[0], reference.palm_keypoints[0])
    third = rewind.grasp // 3
    share = third / rewind.grasp
    turned = _expected(env, reference.palm_position[third], cube_from, torch.lerp(cube_from, cube_to, share),
                       10.0 * share)
    torch.testing.assert_close(env.ref("palm_position", torch.tensor([third, third]))[0], turned)
    for frame in (rewind.grasp, 550, rewind.carry_start):
        index = torch.tensor([frame, frame])
        keypoints = env.ref("palm_keypoints", index)
        torch.testing.assert_close(keypoints[0], _expected(env, reference.palm_keypoints[frame], cube_from, cube_to, 10.0))
        torch.testing.assert_close(keypoints[1], reference.palm_keypoints[frame])          # env 1 not rewound
        position = env.ref("palm_position", index)[0]
        torch.testing.assert_close(position, _expected(env, reference.palm_position[frame], cube_from, cube_to, 10.0))
        cube = env.ref("cube_pose", index)[0]
        torch.testing.assert_close(cube[:3], _expected(env, reference.cube_pose[frame, :3], cube_from, cube_to, 10.0))
    # The cube's track at frame 0 is the cube where it rests, turned by the folded yaw.
    cube = env.ref("cube_pose", torch.tensor([0, 0]))[0]
    torch.testing.assert_close(cube[:3], cube_to)
    torch.testing.assert_close(quat_rotate(cube[3:7], torch.tensor([1.0, 0.0, 0.0])),
                               torch.tensor([math.cos(math.radians(10.0)), math.sin(math.radians(10.0)), 0.0]))
    # Hand joints are not moved.
    torch.testing.assert_close(env.ref("q", torch.tensor([300, 300]))[0], reference.q[300])


def test_step_2_is_reanchored_to_the_basin():
    env, rewind = _rewound()
    reference = env.reference
    basin_from = reference.object_pose[0, :3]
    basin_to = basin_from + torch.tensor([0.03, -0.02, 0.0])
    for frame in (rewind.release, 1500, 2200):
        index = torch.tensor([frame, frame])
        torch.testing.assert_close(env.ref("palm_keypoints", index)[0],
                                   _expected(env, reference.palm_keypoints[frame], basin_from, basin_to, 8.0))
        torch.testing.assert_close(env.ref("cube_pose", index)[0, :3],
                                   _expected(env, reference.cube_pose[frame, :3], basin_from, basin_to, 8.0))
    # The basin's track follows the basin's anchor at every frame (it stands still in step 1).
    for frame in (0, 500, 2200):
        pose = env.ref("object_pose", torch.tensor([frame, frame]))[0]
        torch.testing.assert_close(pose[:3], _expected(env, reference.object_pose[frame, :3], basin_from, basin_to, 8.0))
    torch.testing.assert_close(env.ref("object_pose", torch.tensor([0, 0]))[0], env.object[0], atol=1e-5, rtol=0)


def test_the_carry_blends_from_the_cube_to_the_basin():
    env, rewind = _rewound()
    middle = (rewind.carry_start + rewind.release) // 2
    weight = float(blend_weight(torch.tensor(middle), rewind.carry_start, rewind.release))
    assert 0.4 < weight < 0.6
    reference = env.reference
    cube_from, basin_from = reference.cube_pose[0, :3], reference.object_pose[0, :3]
    cube_to = torch.tensor([0.10, -0.20, float(cube_from[2])])
    basin_to = basin_from + torch.tensor([0.03, -0.02, 0.0])
    expected = move_points(reference.palm_position[middle].unsqueeze(0),
                           torch.lerp(cube_from, basin_from, weight).unsqueeze(0),
                           torch.lerp(cube_to, basin_to, weight).unsqueeze(0),
                           torch.tensor([math.radians(10.0 + (8.0 - 10.0) * weight)]))[0]
    torch.testing.assert_close(env.ref("palm_position", torch.tensor([middle, middle]))[0], expected)
    # Without the blend: the cube's anchor from frame 0 up to the release, the basin's after it.
    env, rewind = _rewound(rewind_blend_anchors=False)
    for frame in (0, rewind.release):
        moved = env.ref("palm_position", torch.tensor([frame, 0]))[0]
        torch.testing.assert_close(moved, _expected(env, reference.palm_position[frame], cube_from, cube_to, 10.0))


def test_the_exit_resets_the_violation_counters():
    env, rewind = _in_setdown()
    env.palm_violation_steps[:] = 3
    env.extra_violation_steps[:] = 4
    env.cube[0] = _on_table([[0.1, -0.2]])[0]
    env.object[0] = env.reference.object_pose[0]
    env.palm[0][0] = env.reference.palm_position[0]
    env.palm[1][0] = env.reference.palm_quat[0]
    rewind.advance()
    assert env.palm_violation_steps.tolist() == [0, 3] and env.extra_violation_steps.tolist() == [0, 4]


def test_no_palm_or_hand_termination_in_a_setdown():
    env, rewind = _in_setdown()
    palm, hand = rewind.limb_violations(torch.tensor([True, True]), torch.tensor([True, False]))
    assert palm.tolist() == [False, True] and hand.tolist() == [False, False]


def test_first_frame_keypoints_match_the_reference():
    reference = Reference.load("basin_cube_1_lift")
    torch.testing.assert_close(palm_keypoints(reference.palm_position[0], reference.palm_quat[0]),
                               reference.palm_keypoints[0])


# ---------------------------------------------------------------- Set-down rewards and exit tolerances


def test_setdown_widths_default_to_the_nominal_ones():
    env, rewind = _in_setdown()
    cfg = env.cfg
    assert cfg.rewind_setdown_palm_std_m is None and cfg.rewind_setdown_object_std_m is None
    assert cfg.rewind_setdown_object_orientation_std_rad is None
    # Unset: the nominal width itself (a number, so the Gaussian is computed exactly as before).
    assert rewind.setdown_std(cfg.object_position_std_m, None) is cfg.object_position_std_m
    assert rewind.setdown_progress(torch.zeros(2), torch.zeros(2, 2)) is None
    assert cfg.rewind_setdown_progress_weight == 0.0


def test_setdown_widths_apply_in_a_setdown_only():
    env, rewind = _in_setdown(rewind_setdown_object_std_m=0.15)
    std = rewind.setdown_std(env.cfg.object_position_std_m, env.cfg.rewind_setdown_object_std_m)
    assert std.tolist() == pytest.approx([0.15, env.cfg.object_position_std_m])   # env 0 in a Set-down
    # A basin 30 cm from its first frame: ~0 with the nominal width, informative with the Set-down's.
    error = torch.tensor([0.30, 0.30])
    reward = torch.exp(-error.square() / (2.0 * std.square()))
    assert reward[1] < 1e-7 and 0.1 < reward[0] < 0.2


def test_setdown_progress_is_linear_in_the_mean_distance():
    env, rewind = _in_setdown(rewind_setdown_progress_weight=1.0)
    basin = torch.tensor([0.30, 0.30])
    palms = torch.tensor([[0.15, 0.15], [0.15, 0.15]])
    progress = rewind.setdown_progress(basin, palms)
    assert progress.tolist() == pytest.approx([1.0 - 0.20 / 0.5, 0.0])               # env 1 nominal: 0
    far = rewind.setdown_progress(torch.tensor([2.0, 0.0]), torch.ones(2, 2))
    near = rewind.setdown_progress(torch.zeros(2), torch.zeros(2, 2))
    assert far[0] == 0.0 and near[0] == 1.0


def _home(env):
    env.object[0] = env.reference.object_pose[0]
    env.palm[0][0] = env.reference.palm_position[0]
    env.palm[1][0] = env.reference.palm_quat[0]


@pytest.mark.parametrize("settings, exits", [({}, False), ({"rewind_exit_palm_m": 0.20}, True)])
def test_the_exit_palm_tolerance(settings, exits):
    env, rewind = _in_setdown(**settings)
    env.cube[0] = _on_table([[0.1, -0.2]])[0]
    _home(env)
    env.palm[0][0, 1] += torch.tensor([0.15, 0.0, 0.0])                             # one Hand 15 cm off
    rewind.advance()
    assert bool(rewind.exited_now[0]) == exits


@pytest.mark.parametrize("settings, exits", [({}, False), ({"rewind_exit_object_m": 0.20}, True),
                                             ({"object_position_threshold_m": 0.20}, True)])
def test_the_exit_basin_tolerance(settings, exits):
    env, rewind = _in_setdown(**settings)
    env.cube[0] = _on_table([[0.1, -0.2]])[0]
    _home(env)
    env.object[0, 2] += 0.15                                                         # basin 15 cm up
    rewind.advance()
    assert bool(rewind.exited_now[0]) == exits


# ---------------------------------------------------------------- staged exit, release, one-time rewards

WAVE = {"rewind_staged_exit": True, "rewind_exit_palm_m": 0.15}


def _held_tips(env, frame=2100):
    """``(2, 5, 3)``: the fingertips as the Reference holds the grip bars at ``frame``, carried with the
    basin onto its first-frame pose."""
    from bimanual_training.rotations import normalize_canonical_quaternion, quat_rotate_inverse

    reference = env.reference
    q_then = normalize_canonical_quaternion(reference.object_pose[frame, 3:7]).expand(2, 5, 4)
    q_home = normalize_canonical_quaternion(reference.object_pose[0, 3:7]).expand(2, 5, 4)
    local = quat_rotate_inverse(q_then, reference.fingertips[frame] - reference.object_pose[frame, :3])
    return quat_rotate(q_home, local) + reference.object_pose[0, :3]


def _staged(**settings):
    env, rewind = _in_setdown(**{**WAVE, **settings})
    env.cube[0] = _on_table([[0.1, -0.2]])[0]
    _home(env)                                              # basin down at rest, palms home
    env.q[0] = env.reference.q[2100]                        # ... but the Hands clenched
    env.tips[0] = _held_tips(env)                           # ... on the grip bars
    return env, rewind


def test_the_staged_exit_settings_default_off():
    cfg = BimanualObjectImitationEnvCfg()
    assert cfg.rewind_staged_exit is False and cfg.rewind_setdown_hand_std_rad is None
    assert cfg.rewind_setdown_release_weight == 0.0 and cfg.rewind_setdown_progress_hand is False
    assert cfg.rewind_exit_bonus == 0.0 and cfg.rewind_timeout_penalty == 0.0
    env, rewind = _in_setdown()
    assert rewind.setdown_release() is None and rewind.event_reward() is None
    assert rewind.setdown_std(cfg.hand_position_std_rad, cfg.rewind_setdown_hand_std_rad) is cfg.hand_position_std_rad
    # The single exit ignores the Hands' grip: clenched on the bars with the palms home, it exits.
    env.cube[0] = _on_table([[0.1, -0.2]])[0]
    _home(env)
    env.q[0] = env.reference.q[2100]
    env.tips[0] = _held_tips(env)
    rewind.advance()
    assert bool(rewind.exited_now[0]) and not rewind.stage_a.any()
    log = {}
    rewind.log_episodes(torch.tensor([True, True]), torch.tensor([False, False]), log)
    assert not any("stage" in key for key in log)


def test_the_held_bars_measure_near_and_the_first_frame_far():
    env, rewind = _staged()
    basin = env.reference.object_pose[0].expand(2, 7)
    held = rewind.bar_distances(basin[:, :3], basin[:, 3:7])[0]
    assert held.max() < 0.12 and held.mean() < 0.08          # the Reference's grip, ~4-8 cm from the bar
    env.tips[0] = env.reference.fingertips[0]
    home = rewind.bar_distances(basin[:, :3], basin[:, 3:7])[0].mean(dim=-1)
    assert (home > 0.12).all()


def test_clenched_hands_block_stage_a_and_the_exit():
    env, rewind = _staged()
    rewind.advance()
    assert bool(rewind.setdown[0]) and not bool(rewind.stage_a[0]) and not bool(rewind.exited_now[0])
    assert rewind.released()[0].tolist() == [False, False]


def test_stage_a_then_stage_b():
    env, rewind = _staged()
    env.q[0] = env.reference.q[0]                           # Hands open (fingertips still by the bars) ...
    env.palm[0][0, 0] += torch.tensor([0.0, 0.0, 0.20])     # ... the left one 20 cm above home
    rewind.advance()
    rewind.advance()
    assert bool(rewind.stage_a[0]) and not bool(rewind.exited_now[0]) and bool(rewind.setdown[0])
    assert rewind.observations()[0, 0] == 1.0               # the Set-down bit stays until stage B
    assert int(rewind.stage_a_steps[0]) == 1 and not bool(rewind.stage_a[1])
    env.palm[0][0, 0] = env.reference.palm_position[0, 0] + torch.tensor([0.0, 0.0, 0.12])   # within 0.15
    rewind.advance()
    assert bool(rewind.exited_now[0]) and int(env.reference_index[0]) == 0
    log = {}
    rewind.log_episodes(torch.tensor([True, True]), torch.tensor([False, False]), log)
    assert log["Episode/rewind_stage_a_fraction"] == 0.5 and log["Episode/rewind_stage_b_fraction"] == 0.5
    assert log["Episode/rewind_stage_a_steps"] == 1.0 and log["Episode/rewind_stage_b_steps"] == 3.0


def test_fingertips_away_from_the_bars_release_a_clenched_hand():
    env, rewind = _staged()
    env.tips[0] = env.reference.fingertips[0] + torch.tensor([0.0, 0.0, 0.10])
    assert rewind.released()[0].tolist() == [True, True]
    rewind.advance()
    assert bool(rewind.exited_now[0])


def test_stage_a_needs_the_basin_on_the_table():
    env, rewind = _staged()
    env.q[0] = env.reference.q[0]
    env.object[0, 2] += 0.05                                # within the 12 cm tolerance, 5 cm up
    rewind.advance()
    assert not bool(rewind.stage_a[0]) and not bool(rewind.exited_now[0])
    env.object[0, 2] -= 0.04                                # 1 cm up
    rewind.advance()
    assert bool(rewind.exited_now[0])


def test_the_release_term():
    env, rewind = _staged(rewind_setdown_release_weight=0.5)
    held = rewind.setdown_release()
    assert 0.2 < float(held[0]) < 0.8 and float(held[1]) == 0.0            # env 1 not in a Set-down
    env.tips[0] = env.reference.fingertips[0] + torch.tensor([0.0, 0.0, 0.10])
    assert float(rewind.setdown_release()[0]) == pytest.approx(1.0)


def test_the_setdown_hand_width_applies_in_a_setdown_only():
    env, rewind = _in_setdown(rewind_setdown_hand_std_rad=0.7)
    std = rewind.setdown_std(env.cfg.hand_position_std_rad, env.cfg.rewind_setdown_hand_std_rad)
    assert std.tolist() == pytest.approx([0.7, env.cfg.hand_position_std_rad])
    # Clenched Hands ~0.7 rad RMS from the first frame: ~0 nominally, informative in the Set-down.
    reward = torch.exp(-torch.tensor(0.7 ** 2) / (2.0 * std.square()))
    assert reward[1] < 0.01 and 0.5 < reward[0] < 0.7


def test_the_object_env_hand_width_hook():
    from bimanual_training.object_imitation_env import BimanualObjectImitationEnv

    for settings, expected in (({}, None), ({"rewind_setdown_hand_std_rad": 0.7}, [0.7, 0.223607])):
        env, rewind = _in_setdown(**settings)
        fake = object.__new__(BimanualObjectImitationEnv)
        fake.__dict__.update(cfg=env.cfg, rewind=rewind)
        std = fake._hand_position_std()
        if expected is None:
            assert std is env.cfg.hand_position_std_rad
        else:
            assert std.shape == (2, 1) and std.squeeze(1).tolist() == pytest.approx(expected)


def test_the_progress_hand_term():
    basin, palms = torch.tensor([0.30, 0.30]), torch.tensor([[0.15, 0.15], [0.15, 0.15]])
    env, rewind = _in_setdown(rewind_setdown_progress_weight=1.0)
    env.q[0, :, 6:] = env.reference.q[0, :, 6:] + 0.6
    assert float(rewind.setdown_progress(basin, palms)[0]) == pytest.approx(1.0 - 0.20 / 0.5)
    env, rewind = _in_setdown(rewind_setdown_progress_weight=1.0, rewind_setdown_progress_hand=True)
    env.q[0, :, 6:] = env.reference.q[0, :, 6:] + 0.6        # 0.6 rad RMS: 0.3 m with the 1 rad scale
    expected = 1.0 - ((0.30 + 0.15 + 0.15 + 0.30) / 4) / 0.5
    assert float(rewind.setdown_progress(basin, palms)[0]) == pytest.approx(expected, abs=1e-5)


def test_the_exit_bonus_once():
    env, rewind = _staged(rewind_exit_bonus=100.0, rewind_timeout_penalty=50.0)
    env.q[0] = env.reference.q[0]
    events = []
    for _ in range(3):
        rewind.advance()
        events.append(rewind.event_reward().tolist())
    assert events == [[100.0, 0.0], [0.0, 0.0], [0.0, 0.0]]


def test_the_timeout_penalty_once():
    env, rewind = _staged(rewind_setdown_steps=3, rewind_exit_bonus=100.0, rewind_timeout_penalty=50.0)
    events = []
    for _ in range(3):
        rewind.advance()
        events.append(rewind.event_reward().tolist())
    assert events == [[0.0, 0.0], [0.0, 0.0], [-50.0, 0.0]] and bool(rewind.termination()[0])


# ---------------------------------------------------------------- stage B from A's latch, stage-A bonus


def test_the_latch_settings_default_off():
    cfg = BimanualObjectImitationEnvCfg()
    assert cfg.rewind_exit_from_latch is False and cfg.rewind_exit_bar_clear_m == 0.09
    assert cfg.rewind_stage_a_bonus == 0.0
    env, rewind = _staged()
    assert rewind.event_reward() is None


def _latched(**settings):
    """Stage A latched in env 0 (Hands open, the left one 20 cm above home), then the Hands clenched
    again with their palms home: fingertips of the held shape, 10 cm above the bars' grip (each Hand's mean
    distance to its bar ~9.5 cm, its nearest fingertip ~6 cm: not released for stage A)."""
    env, rewind = _staged(**settings)
    env.q[0] = env.reference.q[0]
    env.palm[0][0, 0] += torch.tensor([0.0, 0.0, 0.20])
    rewind.advance()
    assert bool(rewind.stage_a[0]) and not bool(rewind.exited_now[0])
    env.palm[0][0, 0] = env.reference.palm_position[0, 0]
    env.q[0] = env.reference.q[2100]
    env.tips[0] = _held_tips(env) + torch.tensor([0.0, 0.0, 0.10])
    assert rewind.released()[0].tolist() == [False, False]
    assert (rewind.bar_distances()[0].mean(dim=-1) > 0.09).all()
    return env, rewind


@pytest.mark.parametrize("settings, exits", [({}, False), ({"rewind_exit_from_latch": True}, True)])
def test_stage_b_from_the_latch_with_clenched_hands_off_the_bars(settings, exits):
    env, rewind = _latched(**settings)
    rewind.advance()
    assert bool(rewind.exited_now[0]) == exits
    if exits:
        log = {}
        rewind.log_episodes(torch.tensor([True, True]), torch.tensor([False, False]), log)
        assert log["Episode/rewind_stage_b_fraction"] == 0.5


def test_stage_b_from_the_latch_needs_each_hand_off_its_bar():
    env, rewind = _latched(rewind_exit_from_latch=True)
    env.tips[0, 1] = _held_tips(env)[1]                     # the right Hand back on its bar (~5.5 cm mean)
    rewind.advance()
    assert not bool(rewind.exited_now[0]) and bool(rewind.setdown[0])
    env.tips[0, 1] = _held_tips(env)[1] + torch.tensor([0.0, 0.0, 0.10])
    rewind.advance()
    assert bool(rewind.exited_now[0])


def test_stage_b_from_the_latch_needs_the_latch_the_basin_placed_and_the_hands_home():
    # No latch: Hands off the bars but clenched (never released), palms home: no exit.
    env, rewind = _staged(rewind_exit_from_latch=True)
    env.tips[0] = _held_tips(env) + torch.tensor([0.0, 0.0, 0.10])
    rewind.advance()
    assert not bool(rewind.stage_a[0]) and not bool(rewind.exited_now[0])
    # Latched, then the basin lifted 5 cm, or a palm 20 cm off: no exit.
    env, rewind = _latched(rewind_exit_from_latch=True)
    env.object[0, 2] += 0.05
    rewind.advance()
    assert not bool(rewind.exited_now[0])
    env.object[0, 2] -= 0.05
    env.palm[0][0, 1] += torch.tensor([0.20, 0.0, 0.0])
    rewind.advance()
    assert not bool(rewind.exited_now[0])
    env.palm[0][0, 1] = env.reference.palm_position[0, 1]
    rewind.advance()
    assert bool(rewind.exited_now[0])


def test_the_stage_a_bonus_once():
    env, rewind = _staged(rewind_stage_a_bonus=25.0)
    env.q[0] = env.reference.q[0]
    env.palm[0][0, 0] += torch.tensor([0.0, 0.0, 0.20])     # A, not B
    events = []
    for _ in range(3):
        rewind.advance()
        events.append(rewind.event_reward().tolist())
    assert events == [[25.0, 0.0], [0.0, 0.0], [0.0, 0.0]] and bool(rewind.stage_a[0])
    # With the exit bonus: A and B on the same step pay both.
    env, rewind = _staged(rewind_stage_a_bonus=25.0, rewind_exit_bonus=100.0)
    env.q[0] = env.reference.q[0]
    rewind.advance()
    assert rewind.event_reward().tolist() == [125.0, 0.0]


# ---------------------------------------------------------------- RW5: exit grace, release reduce and gate, still


def test_the_rw5_settings_default_to_rw4():
    cfg = BimanualObjectImitationEnvCfg()
    assert cfg.rewind_exit_grace_frames == 0 and cfg.rewind_setdown_release_reduce == "mean"
    assert cfg.rewind_setdown_release_gated is False and cfg.rewind_exit_still_m_s == cfg.rewind_rest_speed_m_s == 0.05


def test_the_exit_grace_suspends_the_limb_terminations_only_after_an_exit():
    violation = torch.tensor([True, True])
    # Without a grace the rewound env's palm and hand terminations apply from the exit on.
    env, rewind = _rewound()
    assert int(env.reference_index[0]) == 0
    palm, hand = rewind.limb_violations(violation, violation)
    assert palm.tolist() == [True, True] and hand.tolist() == [True, True]
    # With a 25-frame grace: suspended in env 0 (rewound) for frames 0..24, not in env 1 (nominal).
    env, rewind = _rewound(rewind_exit_grace_frames=25)
    assert env.palm_violation_steps[0] == 0 and env.hand_violation_steps[0] == 0      # reset at the exit
    for frame, suspended in ((0, True), (24, True), (25, False), (300, False)):
        env.reference_index[0] = frame
        palm, hand = rewind.limb_violations(violation, violation)
        assert palm.tolist() == [not suspended, True] and hand.tolist() == [not suspended, True]
    # Not before an exit: an env at an early frame that was never rewound keeps its terminations.
    env, rewind = _make(start=0, rewind_exit_grace_frames=25)
    palm, hand = rewind.limb_violations(violation, violation)
    assert palm.tolist() == [True, True] and hand.tolist() == [True, True]
    # The Object and cube terminations are not the rewind's: termination() is the cube lost or the timeout only.
    env, rewind = _rewound(rewind_exit_grace_frames=25)
    assert rewind.termination().tolist() == [False, False]


def test_the_exit_grace_blends_the_hand_targets_from_the_exit():
    from bimanual_training import limbs

    na = limbs.NUM_ARM
    reference = Reference.load("basin_cube_1_lift")
    exit_hand = reference.q[2100, :, na:]                    # the Hands as the Set-down left them
    env, rewind = _rewound(rewind_exit_grace_frames=25)
    torch.testing.assert_close(rewind.exit_hand_q[0], exit_hand)
    for frame, weight in ((0, 0.0), (10, 0.4), (25, 1.0), (100, 1.0)):
        q = env.ref("q", torch.tensor([frame, 2101]))
        torch.testing.assert_close(q[0, :, na:], torch.lerp(exit_hand, reference.q[frame, :, na:], weight))
        torch.testing.assert_close(q[0, :, :na], reference.q[frame, :, :na])               # the arms as read
        torch.testing.assert_close(q[1], reference.q[2101])                                # env 1 nominal
    # Without a grace the targets are the Reference's.
    env, rewind = _rewound()
    torch.testing.assert_close(env.ref("q", torch.tensor([0, 2101]))[0], reference.q[0])


def test_the_release_term_reduce_and_gate():
    away = torch.tensor([0.0, 0.0, 0.10])
    for reduce in ("mean", "min"):
        env, rewind = _staged(rewind_setdown_release_weight=0.5, rewind_setdown_release_reduce=reduce)
        env.tips[0, 0] = env.reference.fingertips[0, 0] + away                # the left Hand off its bar
        per_hand = (rewind.bar_distances()[0].mean(dim=-1) / env.cfg.rewind_exit_release_m).clamp(0.0, 1.0)
        assert float(per_hand[0]) == pytest.approx(1.0) and float(per_hand[1]) < 0.8
        expected = per_hand.mean() if reduce == "mean" else per_hand[1]
        assert float(rewind.setdown_release()[0]) == pytest.approx(float(expected))
    # Gated: paid only with the basin within rewind_exit_object_m of its first frame.
    for gated, shift, paid in ((False, 0.20, True), (True, 0.20, False), (True, 0.10, True)):
        env, rewind = _staged(rewind_setdown_release_weight=0.5, rewind_setdown_release_gated=gated,
                              rewind_exit_object_m=0.15)
        env.object[0, 0] += shift
        env.tips[0] = env.reference.fingertips[0] + away                       # tips moved with nothing: far
        assert (float(rewind.setdown_release()[0]) > 0.0) == paid
        assert float(rewind.setdown_release()[1]) == 0.0                       # env 1 not in a Set-down


@pytest.mark.parametrize("settings, latches", [({}, False), ({"rewind_exit_still_m_s": 0.10}, True)])
def test_stage_a_uses_the_exit_still_threshold(settings, latches):
    env, rewind = _staged(**settings)
    env.q[0] = env.reference.q[0]                           # Hands open
    env.palm[0][0, 0] += torch.tensor([0.0, 0.0, 0.20])     # A, not B
    env.basin_velocity[0] = torch.tensor([0.07, 0.0, 0.0])
    rewind.advance()
    assert bool(rewind.stage_a[0]) == latches
