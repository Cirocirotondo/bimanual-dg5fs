"""The Step rewind in the Training stage 2 basin_cube environment on the GPU (4 envs, one simulation per
process: tests/rewind_probe.py).

With the rewind off the environment must behave as before the rewind existed: the fixture
tests/fixtures/rewind_off_basin_cube1.npz was recorded with the code before it. The GPU physics is
not bit-reproducible from the first simulated step on (two runs of that code differ by up to 2e-3 in
the observations after a few steps and 1.6e-2 in the rewards after 40), so the observations at the
reset must match exactly, the rest within that noise, and the dones and Phases exactly.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "rewind_off_basin_cube1.npz"


def _probe(mode, tmp_path, *settings):
    out = tmp_path / f"{mode}.npz"
    command = [sys.executable, str(Path(__file__).parent / "rewind_probe.py"), mode, str(out)]
    for setting in settings:
        command += ["--set", setting]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    return np.load(out)


def test_rewind_off_matches_the_rollout_recorded_before_it(tmp_path):
    recorded, now = np.load(FIXTURE), _probe("rollout", tmp_path)
    assert now["obs"].shape == recorded["obs"].shape                         # (41, 4, 241)
    np.testing.assert_array_equal(now["obs"][0], recorded["obs"][0])
    np.testing.assert_allclose(now["obs"][1], recorded["obs"][1], atol=1e-2)
    np.testing.assert_allclose(now["reward"][:10], recorded["reward"][:10], atol=3e-3)
    np.testing.assert_allclose(now["reward"], recorded["reward"], atol=5e-2)
    for key in ("terminated", "truncated", "reference_index"):
        np.testing.assert_array_equal(now[key], recorded[key])


def test_a_failure_start_teleports_the_cube_and_enters_the_setdown(tmp_path):
    from bimanual_dg5fs import scene
    from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg

    cfg = BimanualObjectImitationEnvCfg()
    seen = _probe("failure_start", tmp_path)
    assert seen["obs"].shape[-1] == 242
    # Started at a lifted frame (the basin's lift-off + 20 to its peak) with the cube lying on the Table
    # beside the basin, clear of it.
    start = seen["start_index"][0]
    assert ((start >= 1965) & (start <= 2194)).all()
    cube = seen["start_cube_pose"][0]
    np.testing.assert_allclose(cube[:, 2], scene.TABLE_TOP_Z + scene.OBJECT_SIZE / 2, atol=2e-3)
    assert (np.abs(cube[:, :2] - [0.0, -0.265]) <= cfg.rewind_cube_box_m).all()
    # At rest for rewind_rest_steps steps: the Set-down in every env, its bit observed, the Phase frozen.
    steps = cfg.rewind_rest_steps
    assert not seen["setdown"][:steps - 1].any() and seen["setdown"][steps - 1:].all()
    assert (seen["obs"][steps:, :, -1] == 1.0).all() and (seen["obs"][:steps, :, -1] == 0.0).all()
    index = seen["reference_index"]
    assert (index[steps - 1:] == index[steps - 1]).all()
    np.testing.assert_array_equal(index[steps - 1], start + steps)
    assert seen["allowed"].all() and not seen["terminated"].any()
    # The Phase keeps the full Demonstration's mapping (the sidecar's phase_last_index_of_source, 2606).
    from bimanual_training.motion_imitation_cfg import OBSERVATIONS_PER_LIMB

    np.testing.assert_allclose(seen["obs"][1:, :, 2 * OBSERVATIONS_PER_LIMB], index / 2606, atol=1e-6)
    # The cube stays on the Table.
    np.testing.assert_allclose(seen["cube_pose"][..., 2], scene.TABLE_TOP_Z + scene.OBJECT_SIZE / 2, atol=5e-3)


def test_the_setdown_reward_settings_change_the_reward_in_a_setdown_only(tmp_path):
    from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg

    steps = BimanualObjectImitationEnvCfg().rewind_rest_steps
    (tmp_path / "nominal").mkdir()
    (tmp_path / "wide").mkdir()
    nominal = _probe("failure_start", tmp_path / "nominal")
    wide = _probe("failure_start", tmp_path / "wide", "rewind_setdown_palm_std_m=0.2", "rewind_setdown_object_std_m=0.15",
                  "rewind_setdown_object_orientation_std_rad=1.0", "rewind_setdown_progress_weight=1.0")
    np.testing.assert_array_equal(wide["setdown"], nominal["setdown"])
    # Before the Set-down (the cube coming to rest) the same reward, within the GPU's noise; in it, the
    # wider Gaussians and the progress term add to it.
    np.testing.assert_allclose(wide["reward"][:steps - 1], nominal["reward"][:steps - 1], atol=3e-3)
    assert (wide["reward"][steps - 1:] - nominal["reward"][steps - 1:]).mean() > 0.3


def test_a_failure_start_in_reverse_mode_enters_the_reversal(tmp_path):
    from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg

    steps = BimanualObjectImitationEnvCfg().rewind_rest_steps
    seen = _probe("failure_start", tmp_path, "rewind_mode=reverse")
    assert seen["obs"].shape[-1] == 243
    # At rest for rewind_rest_steps steps: the Reversal in every env, its bit observed (the returning bit
    # not), no Set-down.
    reversing, index = seen["reversing"], seen["reference_index"]
    assert not reversing[:steps - 1].any() and reversing[steps - 1].all()
    assert not seen["setdown"].any() and not seen["returning"][:steps + 10].any()
    assert (seen["obs"][steps, :, -2] == 1.0).all() and (seen["obs"][steps, :, -1] == 0.0).all()
    assert (seen["obs"][:steps, :, -2:] == 0.0).all()
    # The Phase runs backward at 2 frames per step while the episode lasts (the feed-forward replay follows
    # the reversed Reference).
    alive = ~np.logical_or.accumulate(seen["terminated"] | seen["truncated"], axis=0)
    later = slice(steps, steps + 10)
    backward = index[later] - index[steps - 1:steps + 9]
    assert alive[later].any()
    assert (backward[alive[later]] == -2).all()


def test_a_restart_start_begins_as_an_exit_leaves_an_episode(tmp_path):
    """Restart initialization (rewind_restart_start_fraction 1, every reset at frame 0): Phase 0, the cube
    displaced on the Table at rest, the Reference re-anchored to it, the bits 0, and no removal or Reversal."""
    from bimanual_dg5fs import scene
    from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg
    from bimanual_training.rewind import BASIN_CLEARANCE_M

    cfg = BimanualObjectImitationEnvCfg()
    seen = _probe("restart_start", tmp_path, "rewind_mode=reverse")
    assert seen["obs"].shape[-1] == 243
    assert (seen["start_index"][0] == 0).all()
    assert seen["start_restart"][0].all() and seen["start_rewound"][0].all()
    assert (seen["start_removal_frame"][0] == -1).all()
    # The cube where the Restart drew it: displaced, in the box, clear of the basin, flat on the Table, at rest.
    state, drawn, centre = seen["start_cube_state"][0], seen["restart_cube"][0], seen["box_centre"][0]
    np.testing.assert_allclose(state[:, :3], drawn[:, :3], atol=1e-5)
    np.testing.assert_allclose(state[:, 2], scene.TABLE_TOP_Z + scene.OBJECT_SIZE / 2, atol=2e-3)
    np.testing.assert_allclose(state[:, 7:10], 0.0, atol=1e-6)
    assert (np.abs(state[:, :2] - centre) <= cfg.rewind_cube_box_m).all()
    basin = seen["reference_object_pose_0"][0][:2]
    assert (np.linalg.norm(state[:, :2] - basin, axis=-1) >= BASIN_CLEARANCE_M - 1e-4).all()
    assert (np.linalg.norm(state[:, :2] - centre, axis=-1) > 1e-3).all()
    # The Reference re-anchored as after an exit: the cube's target where it lies, the Limbs and the basin at
    # their own first frame.
    np.testing.assert_allclose(seen["start_ref_cube_pose"][0][:, :3], state[:, :3], atol=2e-3)
    for key in ("palm_position", "object_pose", "q"):
        np.testing.assert_allclose(seen[f"start_ref_{key}"][0], np.broadcast_to(seen[f"reference_{key}_0"][0],
                                                                               seen[f"start_ref_{key}"][0].shape),
                                   atol=1e-5)
    # The bits 0 throughout; no removal, no wait for the cube, no Reversal; the cube stays on the Table early on.
    assert (seen["obs"][:, :, -2:] == 0.0).all()
    for key in ("removed", "awaiting", "entered", "reversing", "returning", "setdown"):
        assert not seen[key].any(), key
    assert seen["restart_start"].all() and seen["rewound"].all()
    np.testing.assert_allclose(seen["cube_pose"][:10, :, 2], scene.TABLE_TOP_Z + scene.OBJECT_SIZE / 2, atol=5e-3)
    np.testing.assert_allclose(seen["cube_pose"][:10, :, :2], np.broadcast_to(state[:, :2], (10, 4, 2)), atol=1e-2)
    # The Phase runs on from 0.
    np.testing.assert_array_equal(seen["reference_index"][:5, 0], np.arange(1, 6))


def test_the_still_exit_waits_for_the_hands_to_stop(tmp_path):
    """rewind_home_still_m_s (16 envs, the feed-forward replay home from frame ~1410): every exit with both palms
    within 10 cm, both Hands within 0.4 rad RMS and both palms slower than the gate; the palm speed is the
    simulated palm keypoints' RMS displacement over the step; the gate holds some exits back."""
    gate = 0.05
    seen = _probe("home_exit", tmp_path, f"rewind_home_still_m_s={gate}")
    exits = seen["exited_now"]
    assert exits.any()
    speed, palm, hand = seen["palm_speed"], seen["palm_error"], seen["hand_error"]
    assert (speed[exits] < gate).all() and (seen["home_exit_speed"][exits] < gate).all()
    assert (seen["home_exit_palm"][exits] < 0.10).all() and (seen["home_exit_hand"][exits] < 0.4).all()
    assert (palm[exits] < 0.10).all() and (hand[exits] < 0.4).all()
    # The speed measure, against the simulated keypoints (steps whose env was not reset).
    keypoints, dt = seen["keypoints"], float(seen["dt"])
    moved = np.sqrt(((keypoints[1:] - keypoints[:-1]) ** 2).sum(-1).mean(-1)) / dt
    live = ~seen["terminated"][1:] & ~seen["terminated"][:-1] & np.isfinite(speed[1:]).all(-1)
    np.testing.assert_allclose(speed[1:][live], moved[live], atol=1e-3)
    # Home (palms and fingers) but still moving: the old exit would have fired, the gate held it.
    held = seen["returning"] & (palm < 0.10).all(-1) & (hand < 0.4).all(-1) & (speed >= gate).any(-1)
    assert held.any()


def test_a_perturbed_restart_start_starts_its_targets_at_its_joints(tmp_path):
    """rewind_restart_*_noise (16 envs, every reset a Restart initialization): the joints perturbed within their
    limits, the velocities as set, the drive targets, the previous targets and the observed targets at the
    perturbed joints, the start state recorded as simulated, and the episode runs on."""
    seen = _probe("restart_noise", tmp_path, "rewind_restart_arm_noise_rad=0.05", "rewind_restart_hand_noise_rad=0.2",
                  "rewind_restart_joint_velocity_std=0.1")
    assert seen["restart_start"].all()
    q, first = seen["q"][0], seen["reference_q_0"]
    assert ((q >= seen["joint_lower"] - 1e-4) & (q <= seen["joint_upper"] + 1e-4)).all()
    arm = (q - first)[..., :6]
    assert 0.03 < float(arm.std()) < 0.07
    assert 0.05 < float(seen["dq"][0].std()) < 0.15
    for key in ("targets", "applied_targets", "previous_targets", "observed_targets"):
        np.testing.assert_allclose(seen[key][0], q, atol=1e-5, err_msg=key)
    np.testing.assert_allclose(seen["exit_hand_q"][0], q[..., 6:], atol=1e-5)
    # The start state by the kinematics, as simulated.
    np.testing.assert_allclose(seen["restart_palm"][0], seen["keypoints"][0], atol=2e-3)
    assert 0.01 < float(seen["restart_palm"][0].mean()) < 0.15 and (seen["restart_hand"][0] > 0.02).all()
    assert bool(seen["finite"])
