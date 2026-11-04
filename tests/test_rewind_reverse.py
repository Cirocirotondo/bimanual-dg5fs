"""The Step rewind's rewind_mode "reverse" on the CPU (training/bimanual_training/rewind.py, docs/adr/0006):
the Reversal's stop frame derived from basin_cube_1_lift, its index schedule (backward at the speed, down to
the stop frame, clamped), its reversed velocity targets, the Return home's reward terms, exit (re-anchored as
after a Set-down) and time limit, the terminations, the observation layout and the logs, on the stand-in
environment of tests/test_rewind.py. Mode "setdown" stays as it was (tests/test_rewind.py)."""
import math

import pytest
import torch

from bimanual_training.motion_imitation_cfg import (
    BimanualObjectImitationEnvCfg,
    object_observation_space,
    rewind_observations,
    student_observation_layout,
)
from bimanual_training.motion_imitation_env import gaussian
from bimanual_training.rewind import reference_grip_distance, reverse_index
from tests.test_rewind import _follow, _make, _on_table

STOP = 1424            # basin_cube_1_lift: the left Hand's approach to its handle ends at 1474, less 50


def _reverse(num_envs=2, start=2000, **settings):
    return _make(num_envs=num_envs, start=start, rewind_mode="reverse", **settings)


def _entered(num_envs=2, removal=2000, **settings):
    """Envs whose cube was removed at ``removal`` and has just come to rest: the Reversal's first step."""
    env, rewind = _reverse(num_envs=num_envs, start=removal - 10, rewind_removal_frame=removal, **settings)
    _follow(env, rewind, 10)
    assert rewind.removed.all() and not rewind.entered.any()
    for _ in range(env.cfg.rewind_rest_steps):
        _follow(env, rewind)
        if bool(rewind.entered.any()):
            break
    assert rewind.reversing.all() and rewind.entered.all()
    # At rest for rewind_rest_steps steps counting the removal's: 2004.
    assert rewind.reversal_start.tolist() == [removal + env.cfg.rewind_rest_steps - 1] * num_envs
    return env, rewind


# ---------------------------------------------------------------- settings, stop frame, observations


def test_the_reverse_settings_default_off():
    cfg = BimanualObjectImitationEnvCfg()
    assert cfg.rewind_mode == "setdown" and cfg.rewind_enabled is False
    assert (cfg.rewind_reverse_speed, cfg.rewind_reverse_stop_frame, cfg.rewind_reverse_stop_margin_frames) == (2, None, 50)
    assert (cfg.rewind_home_palm_std_m, cfg.rewind_home_hand_std_rad, cfg.rewind_home_progress_weight) == (0.20, 0.7, 1.0)
    assert (cfg.rewind_home_palm_m, cfg.rewind_home_hand_rad, cfg.rewind_home_steps) == (0.10, 0.4, 150)
    # Mode "setdown": none of it runs.
    env, rewind = _make()
    assert not rewind.reverse and rewind.stop_frame is None
    assert rewind.observations().shape == (2, 1)


def test_the_stop_frame_is_derived_from_the_handles():
    env, rewind = _reverse()
    # Each Hand's Grip point within 8 cm of its grip reference from these frames on, to the lift.
    assert abs(rewind.handle_frames[0] - 1473) <= 2 and abs(rewind.handle_frames[1] - 1605) <= 2
    assert rewind.stop_frame == min(rewind.handle_frames) - 50 == STOP
    distance = reference_grip_distance(env.reference, rewind.lift)
    assert (distance[rewind.handle_frames[0]:rewind.lift[0] + 1, 0] < 0.08).all()
    assert distance[rewind.handle_frames[0] - 1, 0] >= 0.08
    # A given stop frame and margin override it.
    assert _reverse(rewind_reverse_stop_frame=1300)[1].stop_frame == 1300
    assert _reverse(rewind_reverse_stop_margin_frames=10)[1].stop_frame == min(rewind.handle_frames) - 10


def test_a_bad_mode_or_stop_frame_is_refused():
    with pytest.raises(ValueError):
        _make(rewind_mode="backward")
    with pytest.raises(ValueError):
        _reverse(rewind_reverse_stop_frame=2100)            # after the removals' first frame
    with pytest.raises(ValueError):
        rewind_observations("backward")


def test_observation_sizes_and_the_student_layout():
    assert object_observation_space("basin_cube", rewind_enabled=True) == 242
    assert object_observation_space("basin_cube", rewind_enabled=True, rewind_mode="reverse") == 243
    assert object_observation_space("basin_cube", rewind_mode="reverse") == 241       # rewind off
    kept, privileged, binary = student_observation_layout("basin_cube", rewind_enabled=True, rewind_mode="reverse")
    assert privileged == [204, 241, 242] and binary == [False, True, True]
    assert sorted(kept + privileged) == list(range(243))
    cfg = BimanualObjectImitationEnvCfg()
    cfg.object, cfg.rewind_enabled, cfg.rewind_mode = "basin_cube", True, "reverse"
    assert (cfg.student_observation_space(), cfg.privileged_observation_space()) == (240, 3)
    cfg.rewind_mode = "setdown"
    assert (cfg.student_observation_space(), cfg.privileged_observation_space()) == (240, 2)


def test_expand_checkpoint_sizes_by_mode(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "training" / "scripts" / "expand_checkpoint.py"
    state = {"mlp.0.weight": torch.ones(4, 241), "obs_normalizer._mean": torch.zeros(241),
             "obs_normalizer._var": torch.ones(241), "obs_normalizer._std": torch.ones(241)}
    torch.save({"actor_state_dict": dict(state), "critic_state_dict": dict(state), "optimizer_state_dict": {},
                "iter": 5}, tmp_path / "model.pt")
    for flag, size in ((["--rewind"], 242), (["--rewind", "reverse"], 243), (["--rewind", "setdown"], 242)):
        out = tmp_path / f"{size}_{len(flag)}.pt"
        subprocess.run([sys.executable, str(script), str(tmp_path / "model.pt"), str(out), "--object", "basin_cube",
                        *flag], check=True, capture_output=True)
        expanded = torch.load(out, weights_only=False)
        assert expanded["actor_state_dict"]["mlp.0.weight"].shape == (4, size)
        assert (expanded["actor_state_dict"]["mlp.0.weight"][:, 241:] == 0).all()


# ---------------------------------------------------------------- the Reversal


def test_reverse_index_steps_back_and_clamps_at_the_stop_frame():
    index = torch.tensor([2005, 1427, 1425, 1424, 1300])
    assert reverse_index(index, 2, 1424).tolist() == [2003, 1425, 1424, 1424, 1300]
    assert reverse_index(index, 3, 1424).tolist() == [2002, 1424, 1424, 1424, 1300]


def test_the_reversal_runs_back_at_twice_the_speed_down_to_the_stop_frame():
    env, rewind = _entered()
    begin = int(rewind.reversal_start[0])
    assert env.reference_index.tolist() == [begin, begin]
    assert rewind.observations().tolist() == [[1.0, 0.0], [1.0, 0.0]]
    assert not rewind.setdown.any()
    frames = []
    for _ in range(4):
        rewind.advance()
        frames.append(int(env.reference_index[0]))
    assert frames == [begin - 2, begin - 4, begin - 6, begin - 8]
    # Down to the stop frame, not below it; then the Return home holds the Phase there.
    steps = 4
    while bool(rewind.reversing[0]):
        rewind.advance()
        steps += 1
        assert int(env.reference_index[0]) >= STOP
    assert int(env.reference_index[0]) == STOP and rewind.returning.all() and rewind.reversal_done.all()
    assert steps == math.ceil((begin - STOP) / 2) + 1            # the last step scored at the stop frame
    assert rewind.observations().tolist() == [[0.0, 1.0], [0.0, 1.0]]
    for _ in range(3):
        rewind.advance()
    assert env.reference_index.tolist() == [STOP, STOP]
    assert int(rewind.reverse_steps[0]) == steps and int(rewind.home_steps[0]) == 4


def test_a_rest_at_or_before_the_stop_frame_goes_home_at_once():
    env, rewind = _reverse(num_envs=1, start=1900, rewind_any_removal=True, rewind_reverse_stop_frame=1940)
    rewind.awaiting[:] = True
    rewind.removed[:] = True
    env.cube[0] = _on_table([[0.1, -0.2]])[0]
    _follow(env, rewind, env.cfg.rewind_rest_steps)
    assert bool(rewind.returning[0]) and not bool(rewind.reversing[0]) and bool(rewind.reversal_done[0])


def test_the_reversed_targets_are_the_reference_frames_with_reversed_velocities():
    env, rewind = _reverse(start=2100)
    rewind.reversing[0] = True                             # env 0 in a Reversal, env 1 nominal
    index = env.reference_index
    reference = env.reference
    for key in ("q", "palm_keypoints", "palm_position", "palm_quat", "object_pose", "cube_pose", "fingertips"):
        values = env.ref(key, index)
        torch.testing.assert_close(values[0], getattr(reference, key)[2100])
        torch.testing.assert_close(values[1], getattr(reference, key)[2100])
    for key in ("dq", "object_velocity", "cube_velocity"):
        values = env.ref(key, index)
        torch.testing.assert_close(values[0], -2.0 * getattr(reference, key)[2100])
        torch.testing.assert_close(values[1], getattr(reference, key)[2100])
    # The feed-forward replay aims at the Reversal's next frame.
    assert rewind.following().tolist() == [2098, 2101]


def test_the_return_home_targets_are_the_first_frame_at_rest():
    env, rewind = _reverse(start=2100)
    rewind.returning[0] = True
    index = env.reference_index
    for key in ("q", "palm_keypoints", "object_pose"):
        torch.testing.assert_close(env.ref(key, index)[0], getattr(env.reference, key)[0])
    assert (env.ref("dq", index)[0] == 0).all() and (env.ref("object_velocity", index)[0] == 0).all()
    torch.testing.assert_close(env.ref("dq", index)[1], env.reference.dq[2100])
    assert rewind.following().tolist() == [2100, 2101]


def test_the_terminations_in_a_reversal_and_a_return_home():
    env, rewind = _reverse(num_envs=3, start=2100)
    rewind.reversing[0] = True
    rewind.returning[1] = True                             # env 2 nominal
    # The cube is not tracked in either; the Reference (and its Object termination) is suspended at home only.
    assert rewind.cube_untracked().tolist() == [True, True, False]
    assert rewind.suspended().tolist() == [False, True, False]
    palm, hand = rewind.limb_violations(torch.ones(3, dtype=torch.bool), torch.ones(3, dtype=torch.bool))
    assert palm.tolist() == [True, False, True] and hand.tolist() == [True, False, True]


# ---------------------------------------------------------------- the Return home


def _at_home_start(num_envs=2, **settings):
    """Envs whose Reversal has just reached its stop frame (the Hands where the Reference has them there)."""
    env, rewind = _entered(num_envs=num_envs, **settings)
    while bool(rewind.reversing.any()):
        rewind.advance()
    cube = env.cube.clone()                                 # the cube stays where it rests
    env.set_frame(torch.full((num_envs,), STOP))
    env.cube = cube
    return env, rewind


def test_the_home_widths_and_the_gaussian_at_17_cm():
    env, rewind = _reverse(start=2100)
    rewind.returning[0] = True
    assert rewind.home_std(0.05, 0.20).tolist() == pytest.approx([0.20, 0.05])
    assert float(gaussian(torch.tensor(0.17 ** 2), 0.20)) == pytest.approx(0.70, abs=0.01)


def test_the_home_progress_term():
    env, rewind = _reverse(start=2100)
    rewind.returning[0] = True
    env.set_frame(torch.tensor([0, 0]))
    # At home: 1 (env 1, not returning: 0).
    assert rewind.home_progress().tolist() == pytest.approx([1.0, 0.0], abs=1e-5)
    # Both palms 15 cm off, the hand joints 0.2 rad RMS off: d = (0.15 + 0.15 + 0.2 * 0.5) / 3.
    env.palm[0][0] += torch.tensor([0.15, 0.0, 0.0])
    env.q[0, :, 6:] += 0.2
    expected = 1.0 - ((0.15 + 0.15 + 0.1) / 3.0) / 0.5
    assert float(rewind.home_progress()[0]) == pytest.approx(expected, abs=1e-4)
    assert _reverse(rewind_home_progress_weight=0.0)[1].home_progress() is None


def test_the_return_home_exits_with_both_hands_home_and_reanchors():
    env, rewind = _at_home_start()
    assert rewind.returning.all()
    rewind.advance()
    assert rewind.returning.all() and not rewind.exited.any()           # 15-25 cm away
    # Env 0 home, palms and fingers; env 1 home but its fingers closed.
    env.palm[0][:] = env.reference.palm_position[0]
    env.palm[1][:] = env.reference.palm_quat[0]
    env.q[0] = env.reference.q[0]
    env.q[1] = env.reference.q[0]
    env.q[1, :, 6:] += 0.5
    env.object[:] = env.object[0] + torch.tensor([0.02, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    cube = env.cube[0, :3].clone()
    rewind.advance()
    assert rewind.exited_now.tolist() == [True, False] and rewind.rewound.tolist() == [True, False]
    assert env.reference_index.tolist() == [0, STOP]
    assert rewind.observations().tolist() == [[0.0, 0.0], [0.0, 1.0]]
    # Re-anchored as after a Set-down: step 1 to the cube where it rests, step 2 to the basin where it is.
    torch.testing.assert_close(rewind.cube_to[0, :2], cube[:2])
    torch.testing.assert_close(rewind.basin_to[0, :2], env.object[0, :2])
    torch.testing.assert_close(env.ref("cube_pose", torch.tensor([0, 0]))[0, :3],
                               torch.cat((cube[:2], env.reference.cube_pose[0, 2:3])))
    torch.testing.assert_close(env.ref("object_pose", torch.tensor([0, 0]))[0, :2], env.object[0, :2])
    # The Phase runs on from 0.
    rewind.advance()
    assert int(env.reference_index[0]) == 1


def test_the_return_home_times_out():
    env, rewind = _at_home_start(rewind_home_steps=3)
    timed_out = []
    for _ in range(3):
        rewind.advance()
        timed_out.append(bool(rewind.home_timed_out[0]))
    # The stop frame's step counted 1: the budget of 3 runs out on the second step after it.
    assert timed_out == [False, True, True]
    assert bool(rewind.termination()[0]) and bool(rewind.home_timeout_terminated[0])


def test_the_home_timeout_fires_after_exactly_the_budget():
    env, rewind = _reverse(num_envs=1, start=2100, rewind_home_steps=3)
    rewind.entered[:] = True
    rewind.removed[:] = True
    rewind.reversing[:] = True
    env.reference_index[:] = STOP                         # at the stop frame: the next step goes home
    env.cube[0] = _on_table([[0.1, -0.2]])[0]
    seen = []
    for _ in range(4):
        rewind.advance()
        seen.append((int(rewind.home_steps[0]), bool(rewind.home_timed_out[0])))
    assert seen[:3] == [(1, False), (2, False), (3, True)]


def test_the_cube_leaving_the_box_ends_the_reversal_and_the_return_home():
    env, rewind = _reverse(num_envs=2, start=2100)
    rewind.entered[:] = True
    rewind.removed[:] = True
    rewind.reversing[0] = True
    rewind.returning[1] = True
    env.cube[:] = _on_table([[0.0, 0.3], [0.5, -0.2]])
    rewind.advance()
    assert rewind.cube_lost.tolist() == [True, True] and rewind.termination().all()


def test_the_reverse_logs():
    env, rewind = _at_home_start()
    env.palm[0][:] = env.reference.palm_position[0]
    env.palm[1][:] = env.reference.palm_quat[0]
    env.q[:] = env.reference.q[0]
    rewind.advance()
    log = {}
    rewind.log_episodes(torch.ones(2, dtype=torch.bool), torch.tensor([False, True]), log)
    assert float(log["Episode/rewind_entered_fraction"]) == 1.0
    assert float(log["Episode/rewind_reversal_done_fraction"]) == 1.0
    assert float(log["Episode/rewind_home_success_fraction"]) == 1.0
    assert float(log["Episode/rewind_success_fraction"]) == 0.5
    assert float(log["Episode/home_timeout_fraction"]) == 0.0
    assert float(log["Episode/cube_lost_termination_fraction"]) == 0.0
    assert float(log["Episode/rewind_reversal_steps"]) == math.ceil((2004 - STOP) / 2) + 1
    assert float(log["Episode/rewind_home_steps"]) == 2.0
    assert "Episode/rewind_setdown_success_fraction" not in log


def test_the_extras_carry_the_reversal():
    env, rewind = _entered()
    rewind.advance()
    extras = rewind.extras()
    assert extras["reversing"].all() and not extras["returning"].any()
    assert extras["reversal_start"].tolist() == [2004, 2004] and extras["reverse_steps"].tolist() == [2, 2]
    # Mode "setdown" carries them too, idle.
    env, rewind = _make()
    extras = rewind.extras()
    assert not extras["reversing"].any() and (extras["reversal_start"] == -1).all()


def test_the_object_env_hooks_in_reverse_mode():
    """The Return home's widths and the feed-forward index through the environment's hooks (no simulation)."""
    from bimanual_training.object_imitation_env import BimanualObjectImitationEnv

    def fake(env, rewind):
        hooks = object.__new__(BimanualObjectImitationEnv)
        hooks.__dict__.update(cfg=env.cfg, rewind=rewind, reference=env.reference, reference_index=env.reference_index)
        return hooks

    env, rewind = _reverse(start=2100)
    rewind.returning[0] = True
    hooks = fake(env, rewind)
    palm, hand = hooks._palm_keypoint_std(), hooks._hand_position_std()
    assert palm.shape == (2, 1) and palm[:, 0].tolist() == pytest.approx([0.20, env.cfg.palm_keypoint_std_m])
    assert hand[:, 0].tolist() == pytest.approx([0.7, env.cfg.hand_position_std_rad])
    assert hooks._following_index().tolist() == [2100, 2101]
    # Mode "setdown" with its widths unset: the nominal numbers, as before, and the next frame.
    env, rewind = _make()
    hooks = fake(env, rewind)
    assert hooks._palm_keypoint_std() is env.cfg.palm_keypoint_std_m
    assert hooks._hand_position_std() is env.cfg.hand_position_std_rad
    assert hooks._following_index().tolist() == [2001, 2001]
