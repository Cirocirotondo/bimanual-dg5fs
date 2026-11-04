"""The Step rewind's exit state on the CPU (training/bimanual_training/rewind.py, docs/adr/0006 "Exit state"):
the Return home's stillness gate (rewind_home_still_m_s: the palm speed, the exit only when still, the time
limit unchanged) and the logged exit state; the Restart initialization's perturbation
(rewind_restart_arm_noise_rad, rewind_restart_hand_noise_rad, rewind_restart_joint_velocity_std: off, the reset
bit for bit as before; on, the joints perturbed within their limits, the velocities as set, the drive targets,
the hand actions and the exit's hand-joint blend at the perturbed joints) and its logged start state, on the
stand-in environment of tests/test_rewind.py and, for the reset itself, the environment's _reset_idx with its
simulation stubbed out."""
import pytest
import torch

from bimanual_training import limbs
from bimanual_training.kinematics import LimbKinematics
from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg
from bimanual_training.motion_imitation_env import BimanualMotionImitationEnv
from bimanual_training.reference import palm_keypoints
from bimanual_training.rewind import StepRewind
from tests.test_rewind import StandIn, _make
from tests.test_rewind_reverse import _at_home_start

NA = limbs.NUM_ARM
_KINEMATICS = []


def _kinematics():
    if not _KINEMATICS:
        _KINEMATICS.extend(LimbKinematics(limbs.urdf_path(side), limbs.ARM_JOINTS, limbs.HAND_JOINTS)
                           for side in limbs.SIDES)
    return _KINEMATICS


def _with_kinematics(env):
    """The stand-in with the Limbs' kinematics and joint limits (what initial_joints reads)."""
    env.kinematics = _kinematics()
    env.base_rotation = torch.stack([limbs.base_rotation(side) for side in limbs.SIDES])
    env.joint_lower = torch.stack([k.lower_limits for k in env.kinematics])
    env.joint_upper = torch.stack([k.upper_limits for k in env.kinematics])
    env.palm_pose_of = BimanualMotionImitationEnv.palm_pose_of.__get__(env)
    return env


def _home(env):
    """Both Hands exactly at their first-frame poses and joints."""
    env.palm = (env.reference.palm_position[0].expand(env.num_envs, -1, -1).clone(),
                env.reference.palm_quat[0].expand(env.num_envs, -1, -1).clone())
    env.q = env.reference.q[0].expand(env.num_envs, -1, -1).clone()


def test_the_settings_default_off():
    cfg = BimanualObjectImitationEnvCfg()
    assert cfg.rewind_home_still_m_s is None
    assert (cfg.rewind_restart_arm_noise_rad, cfg.rewind_restart_hand_noise_rad,
            cfg.rewind_restart_joint_velocity_std) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- the Return home's stillness gate


def test_the_palm_speed_is_the_keypoints_displacement_over_the_step():
    env, rewind = _make(start=100, rewind_mode="reverse")
    rewind.advance()                                     # an episode's first step: no previous keypoints
    assert torch.isinf(rewind.palm_speed).all()
    rewind.advance()                                     # still
    assert (rewind.palm_speed == 0).all()
    env.palm[0][0, 0] += torch.tensor([0.01, 0.0, 0.0])  # env 0's left palm 1 cm along x
    rewind.advance()
    assert float(rewind.palm_speed[0, 0]) == pytest.approx(0.01 / env.reference.dt, rel=1e-3)
    assert float(rewind.palm_speed[0, 1]) == 0.0 and (rewind.palm_speed[1] == 0).all()
    # A reset forgets the keypoints.
    rewind.clear(torch.tensor([0]))
    rewind.advance()
    assert torch.isinf(rewind.palm_speed[0]).all() and (rewind.palm_speed[1] == 0).all()


def test_without_the_gate_a_moving_hand_exits():
    env, rewind = _at_home_start()
    rewind.advance()
    _home(env)                                           # home in one step: fast
    rewind.advance()
    assert rewind.exited_now.all() and (rewind.home_exit_speed > 1.0).all()


def test_the_gate_holds_the_exit_until_the_hands_are_still():
    env, rewind = _at_home_start(rewind_home_still_m_s=0.10)
    rewind.advance()
    _home(env)
    rewind.advance()                                     # home but fast
    assert rewind.returning.all() and not rewind.exited.any()
    # Env 0 still; env 1 creeping at 3 cm per step (1.5 m/s), within the palm tolerance.
    env.palm[0][1, 0] += torch.tensor([0.03, 0.0, 0.0])
    rewind.advance()
    assert rewind.exited_now.tolist() == [True, False]
    assert float(rewind.home_exit_speed[0]) == 0.0 and float(rewind.home_exit_palm[0]) < 1e-4
    env.palm[0][1, 0] -= torch.tensor([0.03, 0.0, 0.0])
    rewind.advance()
    assert not bool(rewind.exited_now[1])                # moved back: still fast
    rewind.advance()
    assert bool(rewind.exited_now[1]) and float(rewind.home_exit_speed[1]) == 0.0


def test_the_gate_keeps_the_time_limit():
    budget = 6
    seen = {}
    for gate in (None, 0.10):
        env, rewind = _at_home_start(num_envs=1, rewind_home_steps=budget, rewind_home_still_m_s=gate)
        _home(env)
        timed_out = []
        for step in range(budget + 1):
            # The Hands home but never still: +-3 cm along x every step.
            env.palm[0][0, 0, 0] = env.reference.palm_position[0, 0, 0] + (0.03 if step % 2 else -0.03)
            rewind.advance()
            timed_out.append(bool(rewind.home_timed_out[0]))
            if bool(rewind.exited[0]):
                break
        seen[gate] = (bool(rewind.exited[0]), timed_out)
    assert seen[None][0]                                 # the old exit fires at once
    exited, timed_out = seen[0.10]
    assert not exited
    # The stop frame's step counted 1: the budget runs out on step budget - 1 after it, as without the gate.
    assert timed_out.index(True) == budget - 2 and bool(rewind.termination()[0])


def test_the_exit_state_is_logged():
    env, rewind = _at_home_start(num_envs=3)
    rewind.advance()
    _home(env)
    env.palm[0][0, 0] += torch.tensor([0.05, 0.0, 0.0])  # env 0's left palm 5 cm off
    rewind.advance()
    assert rewind.exited_now.all()
    palm = rewind.home_exit_palm
    assert float(palm[0]) == pytest.approx(0.05, abs=1e-4) and float(palm[1]) < 1e-4
    log = {}
    done = torch.tensor([True, True, False])
    rewind.log_episodes(done, torch.zeros(3, dtype=torch.bool), log)
    assert float(log["Episode/rewind_home_exit_palm_m"]) == pytest.approx(float(palm[:2].mean()))
    assert float(log["Episode/rewind_home_exit_speed_m_s"]) == pytest.approx(float(rewind.home_exit_speed[:2].mean()))
    assert float(log["Episode/rewind_home_exit_hand_rad"]) == pytest.approx(0.0, abs=1e-6)
    extras = rewind.extras()
    for key in ("palm_speed", "home_exit_palm", "home_exit_speed", "home_exit_hand"):
        assert key in extras
    # No exit, no entry.
    env, rewind = _at_home_start()
    log = {}
    rewind.log_episodes(torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), log)
    assert "Episode/rewind_home_exit_palm_m" not in log


# ---------------------------------------------------------------- the Restart initialization's perturbation


def _restarting(num_envs=64, restart=None, **settings):
    """A stand-in whose envs ``restart`` (all when None) were just chosen for a Restart initialization."""
    env = _with_kinematics(StandIn(num_envs, rewind_mode="reverse", **settings))
    rewind = StepRewind(env)
    env.rewind = rewind
    ids = torch.arange(num_envs)
    env.cfg.rewind_restart_start = True
    rewind.choose_start(ids, torch.zeros(num_envs, dtype=torch.long))
    if restart is not None:
        rewind.restart_start[:] = restart
    return env, rewind, ids


def test_off_the_reset_is_bit_identical():
    env, rewind, ids = _restarting(num_envs=8)
    q, dq = env.ref("q", torch.zeros(8, dtype=torch.long), ids), env.ref("dq", torch.zeros(8, dtype=torch.long), ids)
    hand_q = rewind.exit_hand_q.clone()
    torch.manual_seed(5)
    out_q, out_dq = rewind.initial_joints(ids, q, dq)
    after = torch.rand(4)
    assert out_q is q and out_dq is dq                   # untouched
    torch.manual_seed(5)
    torch.testing.assert_close(after, torch.rand(4))      # nothing drawn
    torch.testing.assert_close(rewind.exit_hand_q, hand_q)
    # The start state is recorded all the same: at the first frame.
    assert (rewind.restart_palm < 2e-3).all() and (rewind.restart_hand == 0).all()


def test_on_the_joints_are_perturbed_within_their_limits():
    count = 512
    restart = torch.arange(count) % 4 != 0              # every fourth env a plain reset
    env, rewind, ids = _restarting(num_envs=count, restart=restart, rewind_restart_arm_noise_rad=0.05,
                                   rewind_restart_hand_noise_rad=0.2, rewind_restart_joint_velocity_std=0.3)
    zero = torch.zeros(count, dtype=torch.long)
    q, dq = env.ref("q", zero, ids), env.ref("dq", zero, ids)
    out_q, out_dq = rewind.initial_joints(ids, q, dq)
    # The plain resets untouched.
    torch.testing.assert_close(out_q[~restart], q[~restart], rtol=0, atol=0)
    torch.testing.assert_close(out_dq[~restart], dq[~restart], rtol=0, atol=0)
    delta = out_q[restart] - q[restart]
    assert float(delta[..., :NA].std()) == pytest.approx(0.05, rel=0.1)
    # The hand joints' noise is clipped at their limits (many start at one): within limits, mostly moved.
    assert ((out_q >= env.joint_lower - 1e-6) & (out_q <= env.joint_upper + 1e-6)).all()
    assert float((delta[..., NA:].abs() > 1e-6).float().mean()) > 0.5
    assert 0.08 < float(delta[..., NA:].abs().amax(dim=-1).median()) < 0.6
    assert float(out_dq[restart].std()) == pytest.approx(0.3, rel=0.1) and abs(float(out_dq[restart].mean())) < 0.02
    # The exit's hand-joint blend starts at the perturbed Hands.
    torch.testing.assert_close(rewind.exit_hand_q[restart], out_q[restart][..., NA:])
    # The start state: the perturbed palms by the kinematics, the hand errors from the joints.
    position, quat = env.palm_pose_of(out_q[..., :NA])
    keypoints = palm_keypoints(position, quat)
    palm = (keypoints - env.reference.palm_keypoints[0]).square().sum(-1).mean(-1).sqrt().amax(dim=1)
    torch.testing.assert_close(rewind.restart_palm[restart], palm[restart])
    assert 0.01 < float(rewind.restart_palm[restart].mean()) < 0.15
    hand = (out_q[..., NA:] - env.reference.q[0, :, NA:]).square().mean(-1).sqrt().amax(dim=1)
    torch.testing.assert_close(rewind.restart_hand[restart], hand[restart])
    assert (rewind.restart_palm[~restart] == 0).all()


def test_velocities_at_rest_by_default():
    env, rewind, ids = _restarting(num_envs=16, rewind_restart_arm_noise_rad=0.05)
    zero = torch.zeros(16, dtype=torch.long)
    q, dq = rewind.initial_joints(ids, env.ref("q", zero, ids), env.ref("dq", zero, ids))
    assert (dq == 0).all()                                # the Reference's frame-0 transient dropped too
    torch.testing.assert_close(q[..., NA:], env.reference.q[0, :, NA:].expand(16, -1, -1))   # no hand noise


def test_the_start_state_is_logged():
    env, rewind, ids = _restarting(num_envs=4, restart=torch.tensor([True, True, False, False]),
                                   rewind_restart_arm_noise_rad=0.05, rewind_restart_hand_noise_rad=0.2)
    zero = torch.zeros(4, dtype=torch.long)
    rewind.initial_joints(ids, env.ref("q", zero, ids), env.ref("dq", zero, ids))
    log = {}
    rewind.log_episodes(torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool), log)
    assert float(log["Episode/rewind_restart_palm_m"]) == pytest.approx(float(rewind.restart_palm[:2].mean()))
    assert float(log["Episode/rewind_restart_hand_rad"]) == pytest.approx(float(rewind.restart_hand[:2].mean()))
    extras = rewind.extras()
    assert extras["restart_palm"].shape == (4,) and extras["restart_hand"].shape == (4,)


class _Targets:
    def __init__(self, record):
        self.record = record

    def set_position_index(self, value, env_ids=None):
        self.record["targets"] = value.clone()


class _Limb:
    """An Articulation stub recording what the reset writes."""

    def __init__(self):
        self.record = {}
        self.actuators = type("Actuators", (), {"target_command": _Targets(self.record)})()

    def write_joint_state_to_sim_index(self, position, velocity, env_ids):
        self.record.update(position=position.clone(), velocity=velocity.clone())


@pytest.mark.parametrize("noise", [False, True])
def test_the_reset_starts_the_targets_at_the_perturbed_joints(monkeypatch, noise):
    """The environment's _reset_idx (its simulation stubbed): the joints written, the drive targets, the
    previous targets and the hand actions all at the perturbed joints."""
    from isaaclab.envs import DirectRLEnv

    from bimanual_training.object_imitation_env import BimanualObjectImitationEnv

    monkeypatch.setattr(DirectRLEnv, "_reset_idx", lambda self, env_ids: None)
    count = 8
    settings = dict(rewind_restart_arm_noise_rad=0.05, rewind_restart_hand_noise_rad=0.2,
                    rewind_restart_joint_velocity_std=0.1) if noise else {}
    stand_in = _with_kinematics(StandIn(count, rewind_mode="reverse", rewind_restart_start=True, **settings))
    # DirectRLEnv's num_envs and device are properties of the simulation: plain values here.
    env = object.__new__(type("Env", (BimanualObjectImitationEnv,), {"num_envs": count, "device": "cpu"}))
    env.__dict__.update(cfg=stand_in.cfg, reference=stand_in.reference,
                        kinematics=stand_in.kinematics, base_rotation=stand_in.base_rotation,
                        joint_lower=stand_in.joint_lower, joint_upper=stand_in.joint_upper,
                        default_hand=stand_in.reference.q[:, :, NA:].mean(dim=0), limbs=[_Limb(), _Limb()])
    env._allocate_buffers()
    env.rewind = StepRewind(env)
    env._reset_extras = lambda env_ids, start: None
    torch.manual_seed(0)
    env._reset_idx(torch.arange(count))
    q = torch.stack([limb.record["position"] for limb in env.limbs], dim=1)
    dq = torch.stack([limb.record["velocity"] for limb in env.limbs], dim=1)
    first = env.reference.q[0].expand(count, -1, -1)
    assert env.rewind.restart_start.all() and (env.reference_index == 0).all()
    if noise:
        assert (q - first).abs().amax() > 0.05
        assert float(dq.std()) == pytest.approx(0.1, rel=0.3)
    else:
        torch.testing.assert_close(q, first, rtol=0, atol=0)
        torch.testing.assert_close(dq, env.reference.dq[0].expand(count, -1, -1), rtol=0, atol=0)
    for buffer in (env.position_targets, env.previous_targets, env.previous_targets_2, env.applied_targets):
        torch.testing.assert_close(buffer, q, rtol=0, atol=0)
    targets = torch.stack([limb.record["targets"] for limb in env.limbs], dim=1)
    torch.testing.assert_close(targets, q, rtol=0, atol=0)
    hand_actions = env.actions.view(count, 2, -1)[..., 6:]
    torch.testing.assert_close(hand_actions, env.hand_actions_for(q[..., NA:]))
    torch.testing.assert_close(env.previous_actions, env.actions)
    # The Reference's hand targets at frame 0 are where the Hands start (the exit's blend), with or without grace.
    torch.testing.assert_close(env.rewind.exit_hand_q, q[..., NA:])
