"""The Restart initialization on the CPU (training/bimanual_training/rewind.py, docs/adr/0006's last section):
how it shares the training resets with Reference state and Failure-state initializations, its cube drawn as a
removal draws it, the Reference re-anchored exactly as an exit re-anchors it, its flags and bits, the GR1
guard after it, and its metrics, on the stand-in environment of tests/test_rewind.py."""
import math

import pytest
import torch

from bimanual_training import limbs
from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg
from bimanual_training.rewind import BASIN_CLEARANCE_M, HAND_CLEARANCE_M, StepRewind
from tests.test_rewind import StandIn, _follow, _make
from tests.test_rewind_reverse import _at_home_start

KEYS = ("q", "dq", "palm_position", "palm_keypoints", "palm_quat", "fingertips", "object_pose", "object_velocity",
        "cube_pose", "cube_velocity")


def _restart(num_envs=2, **settings):
    """Envs reset with every reset a Restart initialization (the evaluation's switch)."""
    return _make(num_envs=num_envs, start=0, rewind_restart_start=True, **settings)


# ---------------------------------------------------------------- settings and the share of the resets


def test_the_restart_settings_default_off():
    cfg = BimanualObjectImitationEnvCfg()
    assert cfg.rewind_restart_start_fraction == 0.0 and cfg.rewind_restart_start is False
    env, rewind = _make(start=0)
    assert not rewind.restart_start.any() and not rewind.rewound.any()


def test_off_it_draws_nothing():
    """With the fraction 0 a training reset draws exactly what it drew before (the GPU fixture's premise)."""
    env = StandIn(8, rsi_start_index=None)
    rewind = StepRewind(env)
    env.rewind = rewind
    ids, start = torch.arange(8), torch.tensor([0, 0, 5, 0, 900, 0, 0, 3])
    torch.manual_seed(3)
    begin = rewind.choose_start(ids, start.clone())
    after = torch.rand(4)
    torch.manual_seed(3)
    failure = torch.rand(8) < env.cfg.rewind_failure_start_probability
    frames = torch.randint(rewind.removal_min, rewind.removal_max + 1, (8,))
    torch.testing.assert_close(begin, torch.where(failure, frames, start))
    torch.testing.assert_close(after, torch.rand(4))
    assert not rewind.restart_start.any()


def test_the_resets_are_shared_rsi_then_failure_then_restart():
    count = 20000
    env = StandIn(count, rsi_start_index=None, rewind_failure_start_probability=0.15,
                  rewind_restart_start_fraction=0.5)
    rewind = StepRewind(env)
    env.rewind = rewind
    torch.manual_seed(0)
    start = torch.where(torch.rand(count) < 0.5, torch.zeros(count, dtype=torch.long),
                        torch.randint(1, 2000, (count,)))
    begin = rewind.choose_start(torch.arange(count), start.clone())
    restart, failure = rewind.restart_start, rewind.failure_start
    # Only at frame 0, never a Failure-state initialization; the fraction of the frame-0 resets left.
    assert not (restart & failure).any() and not (restart & (start != 0)).any()
    assert (begin[restart] == 0).all()
    candidates = (start == 0) & ~failure
    assert float(restart[candidates].float().mean()) == pytest.approx(0.5, abs=0.02)
    assert float(failure.float().mean()) == pytest.approx(0.15, abs=0.01)
    # The plain frame-0 starts stay plain.
    assert not rewind.rewound[~restart].any()
    # Not in evaluation (a fixed start frame), unless every reset is one (rewind_restart_start).
    assert not _make(start=0, rewind_restart_start_fraction=1.0)[1].restart_start.any()
    assert _restart()[1].restart_start.all()


def test_the_cube_is_drawn_as_a_removal_draws_it():
    count = 512
    env, rewind = _restart(num_envs=count)
    cube = rewind.restart_cube
    xy, z, yaw = cube[:, :2], cube[:, 2], cube[:, 3]
    assert ((xy - rewind.box_centre).abs() <= env.cfg.rewind_cube_box_m).all()
    assert ((xy - rewind.basin_start[:2]).norm(dim=-1) >= BASIN_CLEARANCE_M).all()
    for limb in range(2):
        palm = env.reference.palm_position[0, limb, :2]
        assert ((xy - palm).norm(dim=-1) >= HAND_CLEARANCE_M).all()
    assert (z == rewind.cube_start[2]).all()
    assert (yaw.abs() <= math.pi).all() and float(yaw.std()) > 1.5           # uniform in [-pi, pi]
    # Displaced: the Gaussian offset about the Reference's start.
    offset = (xy - rewind.box_centre).norm(dim=-1)
    assert 0.05 < float(offset.median()) < 0.3
    # Written flat at rest where it was drawn.
    torch.testing.assert_close(env.cube[:, :3], cube[:, :3])
    torch.testing.assert_close(env.cube[:, 3:5], torch.zeros(count, 2))
    assert (env.cube_velocity == 0).all()


# ---------------------------------------------------------------- the state it starts in


@pytest.mark.parametrize("mode", ["setdown", "reverse"])
def test_flags_bits_and_the_first_frame(mode):
    env, rewind = _restart(rewind_mode=mode, rewind_exit_grace_frames=40)
    assert env.reference_index.tolist() == [0, 0]
    assert rewind.restart_start.all() and rewind.rewound.all()
    for name in ("removed", "entered", "exited", "allowed", "awaiting", "setdown", "reversing", "returning",
                 "failure_start", "mid_removal"):
        assert not getattr(rewind, name).any(), name
    assert (rewind.removal_frame == -1).all()
    assert (rewind.observations() == 0).all() and rewind.observations().shape == (2, 2 if mode == "reverse" else 1)
    # The Limbs' and the basin's targets at frame 0 are the Reference's own (the hand-joint blend is a no-op).
    index = env.reference_index
    for key in ("q", "palm_position", "palm_keypoints", "palm_quat", "fingertips", "object_pose"):
        torch.testing.assert_close(env.ref(key, index), getattr(env.reference, key)[index], atol=1e-6, rtol=0)
    torch.testing.assert_close(rewind.exit_hand_q, env.reference.q[0, :, limbs.NUM_ARM:].expand(2, -1, -1))
    # The cube's target is where it lies, its yaw folded onto the Reference's.
    cube = env.ref("cube_pose", index)
    torch.testing.assert_close(cube[:, :2], rewind.restart_cube[:, :2])
    # The exit's grace applies as after an exit.
    assert rewind.in_exit_grace().all()
    palm, hand = rewind.limb_violations(torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
    assert not palm.any() and not hand.any()


def test_the_reanchoring_equals_the_exits_for_the_same_cube_pose():
    restarted_env, restarted = _restart(num_envs=2, rewind_mode="reverse")
    # Two envs whose Return home exits with their cube where the restarted ones lie, the basin and the Hands
    # at the first frame.
    env, rewind = _at_home_start(num_envs=2)
    env.palm = (env.reference.palm_position[0].expand(2, -1, -1).clone(),
                env.reference.palm_quat[0].expand(2, -1, -1).clone())
    env.q = env.reference.q[0].expand(2, -1, -1).clone()
    env.object = env.reference.object_pose[0].expand(2, -1).clone()
    env.cube = restarted_env.cube.clone()
    rewind.advance()
    assert rewind.exited_now.all() and env.reference_index.tolist() == [0, 0]
    torch.testing.assert_close(rewind.cube_to, restarted.cube_to)
    torch.testing.assert_close(rewind.cube_yaw, restarted.cube_yaw, atol=1e-5, rtol=0)
    torch.testing.assert_close(rewind.basin_to, restarted.basin_to)
    torch.testing.assert_close(rewind.basin_yaw, restarted.basin_yaw, atol=1e-6, rtol=0)
    torch.testing.assert_close(rewind.exit_hand_q, restarted.exit_hand_q)
    for frame in (0, 250, 510, 800, 1010, 1500, 2100):
        index = torch.full((2,), frame)
        for key in KEYS:
            torch.testing.assert_close(restarted_env.ref(key, index), env.ref(key, index), atol=1e-4, rtol=0,
                                       msg=lambda m, key=key, frame=frame: f"{key} at {frame}: {m}")


# ---------------------------------------------------------------- the episode after it


def test_no_removal_fires_after_it():
    env, rewind = _restart(rewind_removal_frame=20)
    _follow(env, rewind, 30)
    assert not rewind.removed.any() and not rewind.awaiting.any() and not rewind.mid_removal.any()
    # In training a mid-episode removal is not scheduled either.
    env, rewind = _make(num_envs=64, start=0, rsi_start_index=None, rewind_failure_start_probability=0.0,
                        rewind_restart_start_fraction=1.0, rewind_removal_probability=1.0)
    assert rewind.restart_start.all() and (rewind.removal_frame == -1).all()


def test_a_cube_out_after_it_ends_the_episode():
    """As after an exit (the GR1 guard): the cube out while the Reference has it in the basin is cube_lost."""
    env, rewind = _restart(rewind_mode="reverse")
    env.reference_index[:] = rewind.detect_start + 5
    lost = []
    for _ in range(env.cfg.grace_steps):
        _follow(env, rewind)                   # the cube stays on the Table, out of the basin
        lost.append(bool(rewind.cube_lost[0]))
    assert lost[-1] and not any(lost[:-1])
    assert not rewind.awaiting.any() and not rewind.reversing.any() and rewind.termination().all()


# ---------------------------------------------------------------- metrics


@pytest.mark.parametrize("mode", ["setdown", "reverse"])
def test_the_restart_metrics(mode):
    env, rewind = _make(num_envs=4, start=2000, rewind_mode=mode)
    # Envs 0, 1 began with a Restart initialization (env 1 terminated early), env 2 was rewound by an exit and
    # finished, env 3 neither.
    rewind.restart_start[:] = torch.tensor([True, True, False, False])
    rewind.rewound[:] = torch.tensor([True, True, True, False])
    rewind.exited[:] = torch.tensor([False, False, True, False])
    early = torch.tensor([False, True, False, False])
    log = {}
    rewind.log_episodes(torch.ones(4, dtype=torch.bool), early, log)
    assert float(log["Episode/rewind_success_fraction"]) == 0.25            # removal -> rewind -> exit -> end
    assert float(log["Episode/rewind_restart_start_fraction"]) == 0.5
    assert float(log["Episode/rewind_restart_success_fraction"]) == 0.25
    extras = rewind.extras()
    assert extras["restart_start"].tolist() == [True, True, False, False] and extras["restart_cube"].shape == (4, 4)


def test_the_evaluation_settings():
    import importlib.util
    import sys
    from pathlib import Path

    from bimanual_training.launch import RUN_OWN_SETTINGS

    scripts = Path(__file__).resolve().parents[1] / "training" / "scripts"
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("evaluate_for_test", scripts / "evaluate.py")
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    assert evaluate.restart_start_settings() == {"rewind_enabled": True, "rewind_restart_start": True}
    assert "rewind_restart_start" in RUN_OWN_SETTINGS
    line = evaluate.restart_line({"cube_offset_cm": [3.0, -4.0], "cube_yaw_deg": 30.0, "grasped": True,
                                  "in_basin": False, "basin_lifted": False, "finished": False,
                                  "termination_reason": "palm keypoint", "terminated_at": 400})
    assert "RESTART START" in line and "grasped" in line and "palm keypoint at frame 400" in line
