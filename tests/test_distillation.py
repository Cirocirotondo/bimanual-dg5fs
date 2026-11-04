"""Distillation and Task evaluation on the CPU (docs/adr/0005-recurrent-student-distilled-without-phase.md):
the Student observation layout, the auxiliary reconstruction head, the run settings a Student inherits
from its Teacher, the DTW distance and the Task evaluation's success logic on synthetic traces."""
import math

import numpy as np
import pytest
import torch

from bimanual_training import task_evaluation as te
from bimanual_training.motion_imitation_cfg import (
    OBSERVATIONS_PER_LIMB,
    BimanualMotionImitationEnvCfg,
    BimanualObjectImitationEnvCfg,
    object_observation_space,
    student_observation_layout,
)

DT = 0.02


# ---------------------------------------------------------------- Student observation layout


def test_basin_with_recovery_drops_the_phase_the_lost_bits_and_the_hand_phases():
    kept, privileged, binary = student_observation_layout("basin", recovery_enabled=True)
    assert object_observation_space("basin", True) == 233
    assert len(kept) == 228 and len(privileged) == 5
    # [Phase, lost left, lost right, Phase left, Phase right]: 223 + per Limb grip (3), lost, Phase.
    assert privileged == [204, 226, 231, 227, 232]
    assert binary == [False, True, True, False, False]
    # The Grip points stay with the Student.
    assert {223, 224, 225, 228, 229, 230} <= set(kept)
    cfg = BimanualObjectImitationEnvCfg()
    cfg.object, cfg.recovery_enabled = "basin", True
    assert cfg.student_observation_layout() == (kept, privileged, binary)
    assert (cfg.student_observation_space(), cfg.privileged_observation_space()) == (228, 5)


@pytest.mark.parametrize("name, recovery, rewind", [
    ("cube", False, False), ("basin", False, False), ("book", False, False), ("bag", False, False),
    ("bag_sealed", False, False), ("bag_original", False, False), ("basin_cube", False, False), ("basin_cube", False, True), ("basin", True, False),
])
def test_layout_partitions_the_observations_of_any_object(name, recovery, rewind):
    kept, privileged, binary = student_observation_layout(name, recovery, rewind)
    total = object_observation_space(name, recovery, rewind)
    assert sorted(kept + privileged) == list(range(total))
    assert privileged[0] == 2 * OBSERVATIONS_PER_LIMB == 204 and len(binary) == len(privileged)
    assert len(privileged) == 1 + 4 * recovery + rewind
    if rewind:
        assert privileged[-1] == total - 1 and binary[-1]


def test_stage_one_and_placement_layouts():
    assert student_observation_layout() == (list(range(204)), [204], [False])
    assert BimanualMotionImitationEnvCfg().student_observation_space() == 204
    kept, privileged, _ = student_observation_layout("cube", appended=3)
    assert privileged == [204] and kept[-3:] == [223, 224, 225]


def test_flags_are_off_by_default():
    cfg = BimanualObjectImitationEnvCfg()
    assert cfg.student_observations is False and cfg.task_episode_steps is None


# ---------------------------------------------------------------- the Teacher's run settings


def test_run_settings_keep_the_task_and_drop_the_run():
    from bimanual_training.launch import run_env_settings

    stage, settings = run_env_settings({
        "stage": 2, "seed": 251, "sim": {"dt": 0.02}, "scene": {}, "observation_space": 233, "reference": "basin_3",
        "object": "basin", "recovery_enabled": True, "recovery_release_steps": 30, "rsi_start_index": 5,
        "recovery_forced_release_frame": 700, "palm_keypoint_threshold_m": 0.2, "not_a_setting": 1})
    assert stage == 2
    assert settings == {"reference": "basin_3", "object": "basin", "recovery_enabled": True,
                        "recovery_release_steps": 30, "palm_keypoint_threshold_m": 0.2}


# ---------------------------------------------------------------- the auxiliary reconstruction


def _distillation(aux=True, steps=6, envs=8, student_dim=10, teacher_dim=13, actions=4, algorithm_class=None,
                  **algorithm_kwargs):
    from tensordict import TensorDict
    from rsl_rl.models import MLPModel, RNNModel
    from rsl_rl.storage import RolloutStorage

    from bimanual_training.distillation import AuxReconstructionDistillation
    from rsl_rl.algorithms import Distillation

    def observations():
        # Privileged inputs the Student can infer from what it sees (here: from this step's values).
        student = torch.randn(envs, student_dim)
        privileged = torch.sigmoid(student[:, :5])
        privileged[:, 1:3] = (student[:, 1:3] > 0.0).float()
        return TensorDict({"student": student, "policy": torch.randn(envs, teacher_dim),
                           "privileged": privileged}, batch_size=[envs])

    obs = observations()
    groups = {"student": ["student"], "teacher": ["policy"]}
    student = RNNModel(obs, groups, "student", actions, hidden_dims=[32, 16], obs_normalization=True,
                       distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.2, "std_range": [0.1, 1e6]},
                       rnn_type="gru", rnn_hidden_dim=24)
    teacher = MLPModel(obs, groups, "teacher", actions, hidden_dims=[16], obs_normalization=True,
                       distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0})
    storage = RolloutStorage("distillation", envs, steps, obs, [actions], "cpu")
    kwargs = {**dict(num_learning_epochs=2, gradient_length=steps, learning_rate=1e-2, max_grad_norm=1.0),
              **algorithm_kwargs}
    if algorithm_class is not None:
        algorithm = algorithm_class(student, teacher, storage, **kwargs)
    elif aux:
        algorithm = AuxReconstructionDistillation(student, teacher, storage, aux_weight=0.5,
                                                  aux_binary=[False, True, True, False, False], **kwargs)
    else:
        algorithm = Distillation(student, teacher, storage, **kwargs)
    algorithm.teacher_loaded = True

    def rollout():
        for step in range(steps):
            current = observations()
            algorithm.act(current)
            dones = torch.zeros(envs)
            dones[step % envs] = 1.0
            algorithm.process_env_step(current, torch.zeros(envs), dones, {})

    return algorithm, rollout


def test_reconstruction_loss_on_known_values():
    from bimanual_training.distillation import reconstruction_loss

    binary = torch.tensor([False, True, True, False, False])
    target = torch.tensor([[0.5, 1.0, 0.0, 0.5, 0.5]])
    loss = reconstruction_loss(torch.zeros(1, 5), target, binary)
    assert float(loss) == pytest.approx(math.log(2.0))            # sigmoid(0) = 0.5 exactly; BCE(0, y) = log 2
    perfect = torch.tensor([[0.0, 30.0, -30.0, 0.0, 0.0]])
    assert float(reconstruction_loss(perfect, target, binary)) < 1e-6
    assert float(reconstruction_loss(torch.zeros(1, 1), torch.full((1, 1), 0.5), torch.tensor([False]))) == 0.0


def test_aux_head_reads_the_recurrent_latent_and_logs_its_loss():
    algorithm, rollout = _distillation()
    assert tuple(algorithm.aux_head.weight.shape) == (5, 24)          # GRU size -> privileged group
    head = {id(p) for p in algorithm.aux_head.parameters()}
    optimised = {id(p) for group in algorithm.optimizer.param_groups for p in group["params"]}
    assert head <= optimised and {id(p) for p in algorithm.student.parameters()} <= optimised
    before = algorithm.aux_head.weight.detach().clone()
    rollout()
    losses = algorithm.update()
    assert set(losses) == {"behavior", "aux"} and all(math.isfinite(v) for v in losses.values())
    assert not torch.equal(before, algorithm.aux_head.weight)
    # The aux loss shrinks as the head fits the privileged inputs.
    first = losses["aux"]
    for _ in range(30):
        rollout()
        losses = algorithm.update()
    assert losses["aux"] < first


def test_aux_head_saves_and_loads_with_the_student():
    algorithm, rollout = _distillation()
    rollout()
    algorithm.update()
    saved = algorithm.save()
    assert {"student_state_dict", "teacher_state_dict", "optimizer_state_dict", "aux_head_state_dict"} <= set(saved)
    other, _ = _distillation()
    other.load(saved, None, strict=True)
    assert torch.equal(other.aux_head.weight, algorithm.aux_head.weight)
    # Variant a's algorithm is RSL-RL's own; its checkpoint has no head.
    plain, rollout_plain = _distillation(aux=False)
    rollout_plain()
    assert set(plain.update()) == {"behavior"}
    assert "aux_head_state_dict" not in plain.save()


# ---------------------------------------------------------------- the Hand weighting of the imitation loss


def test_hand_action_mask_follows_the_action_layout():
    from bimanual_training.distillation import hand_action_mask
    from bimanual_training.motion_imitation_cfg import ACTIONS_PER_LIMB

    mask = hand_action_mask(BimanualMotionImitationEnvCfg().action_space, ACTIONS_PER_LIMB)
    # Per Limb 6 twist values, then the 20 Hand residuals (motion_imitation_env._pre_physics_step).
    assert len(mask) == 52 and sum(mask) == 40
    assert [i for i, hand in enumerate(mask) if not hand] == [0, 1, 2, 3, 4, 5, 26, 27, 28, 29, 30, 31]
    with pytest.raises(ValueError):
        hand_action_mask(50, ACTIONS_PER_LIMB)


@pytest.mark.parametrize("loss_type, stock", [("mse", torch.nn.functional.mse_loss),
                                               ("huber", torch.nn.functional.huber_loss)])
def test_hand_weight_one_is_the_stock_loss(loss_type, stock):
    from bimanual_training.distillation import WeightedDistillation, WeightedImitationLoss, hand_action_mask

    torch.manual_seed(0)
    mask = hand_action_mask(52, 26)
    student, teacher = torch.randn(64, 52), 2.0 * torch.randn(64, 52)       # Huber: both of its branches
    weighted = WeightedImitationLoss(loss_type, 1.0, mask)
    assert torch.allclose(weighted(student, teacher), stock(student, teacher), rtol=1e-6, atol=0.0)
    # The algorithm keeps RSL-RL's function itself at weight 1 (and without a mask).
    algorithm, _ = _distillation(algorithm_class=WeightedDistillation, actions=52, loss_type=loss_type)
    assert algorithm.loss_fn is stock


@pytest.mark.parametrize("loss_type", ["mse", "huber"])
def test_hand_weight_scales_the_hand_part_only(loss_type):
    from bimanual_training.distillation import WeightedImitationLoss, hand_action_mask

    torch.manual_seed(1)
    mask = hand_action_mask(52, 26)
    hand = torch.tensor(mask)
    plain, five = WeightedImitationLoss(loss_type, 1.0, mask), WeightedImitationLoss(loss_type, 5.0, mask)
    teacher = torch.randn(64, 52)
    student = (teacher + torch.randn(64, 52)).requires_grad_()
    twist_only = torch.where(hand, teacher, student.detach())           # errors on the twists only
    hand_only = torch.where(hand, student.detach(), teacher)            # errors on the Hands only
    assert float(five(twist_only, teacher)) == pytest.approx(float(plain(twist_only, teacher)), rel=1e-6)
    assert float(five(hand_only, teacher)) == pytest.approx(5.0 * float(plain(hand_only, teacher)), rel=1e-6)
    # Mean over batch and the 52 dimensions of weight x elementwise loss.
    elementwise = (torch.nn.functional.mse_loss if loss_type == "mse" else torch.nn.functional.huber_loss)(
        student.detach(), teacher, reduction="none")
    expected = (elementwise[:, ~hand].sum() + 5.0 * elementwise[:, hand].sum()) / elementwise.numel()
    assert float(five(student.detach(), teacher)) == pytest.approx(float(expected), rel=1e-6)
    # The gradient: unchanged on the twists, 5x on the Hands.
    g1, = torch.autograd.grad(plain(student, teacher), student)
    g5, = torch.autograd.grad(five(student, teacher), student)
    assert torch.allclose(g5[:, ~hand], g1[:, ~hand]) and torch.allclose(g5[:, hand], 5.0 * g1[:, hand])
    # The logged parts are the unweighted losses of either part, averaged over the calls since the last pop.
    five.pop_parts()
    five(student.detach(), teacher)
    parts = five.pop_parts()
    assert parts["behavior_hand"] == pytest.approx(float(elementwise[:, hand].mean()), rel=1e-6)
    assert parts["behavior_twist"] == pytest.approx(float(elementwise[:, ~hand].mean()), rel=1e-6)
    assert five.pop_parts() == {}


@pytest.mark.parametrize("aux", [False, True])
def test_weighted_distillation_trains_and_logs_the_parts(aux):
    from bimanual_training.distillation import (
        AuxReconstructionDistillation,
        WeightedDistillation,
        WeightedImitationLoss,
        hand_action_mask,
    )

    kwargs = dict(hand_weight=5.0, hand_mask=hand_action_mask(52, 26))
    if aux:
        kwargs.update(aux_weight=0.5, aux_binary=[False, True, True, False, False])
    algorithm, rollout = _distillation(
        actions=52, algorithm_class=AuxReconstructionDistillation if aux else WeightedDistillation, **kwargs)
    assert isinstance(algorithm.loss_fn, WeightedImitationLoss)
    rollout()
    losses = algorithm.update()
    assert set(losses) == {"behavior", "behavior_hand", "behavior_twist"} | ({"aux"} if aux else set())
    assert all(math.isfinite(v) for v in losses.values())
    with pytest.raises(ValueError):
        _distillation(actions=52, algorithm_class=WeightedDistillation, hand_weight=5.0)       # no mask


def _train_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "training" / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("flags, class_name, hand_weight", [
    ([], "rsl_rl.algorithms:Distillation", None),
    (["--distill-hand-weight", "5"], "bimanual_training.distillation:WeightedDistillation", 5.0),
    (["--aux-weight", "0.1"], "bimanual_training.distillation:AuxReconstructionDistillation", 1.0),
    (["--aux-weight", "0.1", "--distill-hand-weight", "5"],
     "bimanual_training.distillation:AuxReconstructionDistillation", 5.0),
])
def test_hand_weight_flag_reaches_the_algorithm(flags, class_name, hand_weight):
    from rsl_rl.utils import resolve_callable

    from bimanual_training.agents import MotionImitationDistillationRunnerCfg

    train = _train_module()
    args = train.build_parser().parse_args(["--distill-teacher", "teacher.pt", *flags])
    base = MotionImitationDistillationRunnerCfg().algorithm
    cfg = train.distillation_algorithm_cfg(args, base, BimanualMotionImitationEnvCfg())
    if hand_weight is None:                         # the defaults: RSL-RL's class, settings untouched
        assert cfg is base and args.distill_hand_weight == 1.0
        return
    settings = cfg.to_dict()
    assert settings["class_name"] == class_name and settings["hand_weight"] == hand_weight
    assert settings["loss_type"] == "mse" and settings["learning_rate"] == base.learning_rate
    # The algorithm built from these settings (as RSL-RL's construct_algorithm does).
    algorithm_class = resolve_callable(settings.pop("class_name"))
    if "aux_binary" in settings:
        settings["aux_binary"] = [False, True, True, False, False]     # the test's privileged group
    algorithm, _ = _distillation(actions=52, algorithm_class=algorithm_class, **settings)
    assert algorithm.hand_weight == hand_weight
    if hand_weight != 1.0:
        assert algorithm.loss_fn.weights.tolist() == [5.0 if i % 26 >= 6 else 1.0 for i in range(52)]


# ---------------------------------------------------------------- DTW


def _palm_track(n, shift=0.0, scale=1.0):
    t = np.arange(n) * DT
    phase = 2 * np.pi * (t - shift) / (n * DT)
    return scale * np.stack([0.2 * np.sin(phase), 0.1 * np.cos(phase), 0.05 * t, 0.2 * np.cos(phase),
                             0.1 * np.sin(phase), 0.0 * t], axis=1)


def test_dtw_of_identical_signals_is_zero():
    track = _palm_track(300)
    mean, length, total = te.dtw(track, track)
    assert mean == 0.0 and total == 0.0 and length == 300


def test_dtw_forgives_a_change_of_pace_but_not_a_different_motion():
    reference = _palm_track(300)
    # The same motion 30 % slower, and with a pause in the middle: no worse than a few mm per step.
    slower = np.interp(np.linspace(0, 299, 390), np.arange(300), reference[:, 0])
    slow = np.stack([np.interp(np.linspace(0, 299, 390), np.arange(300), reference[:, k]) for k in range(6)], axis=1)
    paused = np.concatenate((reference[:150], np.repeat(reference[150:151], 60, axis=0), reference[150:]))
    assert len(slower) == 390
    assert te.dtw(slow, reference)[0] < 0.003
    assert te.dtw(paused, reference)[0] < 0.003
    # The frame-aligned error of the paused copy is large: DTW is what makes pace free.
    aligned = np.linalg.norm(paused[:300] - reference, axis=1).mean()
    assert aligned > 10 * te.dtw(paused, reference)[0]
    # A different motion (another path, twice as wide) stays far.
    assert te.dtw(_palm_track(300, scale=2.0), reference)[0] > 0.05
    # A Sakoe-Chiba band that holds the warping still finds it; a tight one cannot follow the pause.
    assert te.dtw(paused, reference, band=80)[0] == pytest.approx(te.dtw(paused, reference)[0], abs=1e-9)
    assert te.dtw(paused, reference, band=2)[0] > te.dtw(paused, reference)[0]


# ---------------------------------------------------------------- Task evaluation logic


def _basin_trace(grasp=20, rise=100, hold_s=2.0, peak=0.16, lower=80, rest=100, final_offset=0.0, never_grasped=False):
    """Synthetic per-step (height, grasped, distance to the final pose, speed) of a lift."""
    hold = int(hold_s / DT)
    height = np.concatenate((np.zeros(grasp + 30), np.linspace(0, peak, rise), np.full(hold, peak),
                             np.linspace(peak, 0, lower), np.zeros(rest)))
    grasped = (np.arange(len(height)) >= grasp) & (not never_grasped)
    speed = np.abs(np.gradient(height, DT))
    distance = np.full(len(height), final_offset)
    return height, grasped, distance, speed


def test_task_success_grasp_lift_and_set_down():
    height, grasped, distance, speed = _basin_trace()
    out = te.task_outcome(height, grasped, distance, speed, DT)
    assert out["success"] and out["grasp_step"] == 20
    first_high = int(np.argmax(height >= te.LIFT_M))
    assert out["lift_step"] == first_high and out["lifted_step"] == first_high + 49
    down = int(np.nonzero(height > te.SET_DOWN_HEIGHT_M)[0][-1])
    assert down < out["set_down_step"] <= down + 20
    assert out["set_down_time_s"] == pytest.approx((out["set_down_step"] + 1) * DT)


@pytest.mark.parametrize("change, missing", [
    ({"hold_s": 0.5, "peak": 0.125}, "lift_step"),      # 12 cm held only ~0.65 s
    ({"peak": 0.11}, "lift_step"),                        # never 12 cm up
    ({"final_offset": 0.15}, "set_down_step"),            # set down 15 cm from the Reference's final pose
    ({"never_grasped": True}, "grasp_step"),              # never grasped by both Hands
])
def test_task_failures(change, missing):
    out = te.task_outcome(*_basin_trace(**change), DT)
    assert not out["success"] and out[missing] is None


def test_lift_before_the_grasp_does_not_count():
    height, grasped, distance, speed = _basin_trace()
    grasped = np.arange(len(height)) >= len(height) - 50           # grasped only once it is down again
    assert not te.task_outcome(height, grasped, distance, speed, DT)["success"]


def test_recovery_monitor_starts_after_the_release():
    height, grasped, distance, speed = _basin_trace()
    begin = int(np.nonzero(height >= te.LIFT_M)[0][-1]) - 30         # late in the hold: too little lift left
    out = te.task_outcome(height, grasped, distance, speed, DT, begin=begin)
    assert out["grasp_step"] == begin and out["lift_step"] is None and not out["success"]


def test_release_trigger_fires_once_early_in_the_lift():
    # Default: 8 cm up for 0.3 s (15 steps).
    trigger = te.ReleaseTrigger(DT)
    fired = [trigger.update(h) for h in np.concatenate((np.full(10, 0.09), [0.07], np.full(80, 0.09)))]
    assert fired.count(True) == 1 and fired.index(True) == 11 + 14
    # Its thresholds are options (evaluate.py --release-lift-m / --release-hold-s).
    trigger = te.ReleaseTrigger(DT, hold_s=1.0, height_m=0.10)
    fired = [trigger.update(h) for h in np.concatenate((np.full(30, 0.11), [0.05], np.full(80, 0.11)))]
    assert fired.count(True) == 1 and fired.index(True) == 31 + 49


def test_recovery_relift_needs_half_a_second():
    height, grasped, distance, speed = _basin_trace(hold_s=0.4, peak=0.125)       # ~0.5 s at 12 cm
    run = te.longest_run(height, te.LIFT_M)
    assert 25 <= run < 50
    assert not te.task_outcome(height, grasped, distance, speed, DT)["success"]
    assert te.task_outcome(height, grasped, distance, speed, DT, hold_s=te.RECOVERY_HOLD_S)["success"]


def test_physical_terminations():
    up, table = np.array([0.0, 0.0, 1.0]), dict(table_center_xy=(0.0, -0.3), table_size=(1.6, 1.4, 0.75),
                                                  table_top_z=0.02)
    tilted = np.array([math.sin(math.radians(61)), 0.0, math.cos(math.radians(61))])
    leaning = np.array([math.sin(math.radians(59)), 0.0, math.cos(math.radians(59))])
    assert te.physical_termination([0.0, -0.6, 0.15], up, up, **table) is None
    assert te.physical_termination([0.0, -0.6, 0.15], leaning, up, **table) is None
    assert te.physical_termination([0.0, -0.6, 0.15], tilted, up, **table) == "tilted"
    assert te.physical_termination([0.0, -1.05, 0.15], up, up, **table) == "off the Table"
    assert te.physical_termination([0.0, -0.6, -0.05], up, up, **table) == "off the Table"


def test_reference_timing_of_basin_3():
    from bimanual_training.reference import Reference

    reference = Reference.load("basin_3", device="cpu")
    height = (reference.object_pose[:, 2] - reference.object_pose[0, 2]).numpy()
    assert te.timing(height) == {"lift_off": 684, "peak": 810, "down": 1028}
    assert te.budget_steps(reference.last_index) == math.ceil(1.5 * 1233)
    # The Reference itself meets the task: 12 cm up for over a second, set down near its final pose.
    final = reference.object_pose[-1, :3]
    distance = (reference.object_pose[:, :3] - final).norm(dim=1).numpy()
    speed = reference.object_velocity[:, :3].norm(dim=1).numpy()
    out = te.task_outcome(height, np.ones(len(height), bool), distance, speed, reference.dt)
    assert out["success"] and out["lift_step"] == 763
    # The state-triggered release fires early in the Reference's lift (8 cm for 0.3 s).
    trigger = te.ReleaseTrigger(reference.dt)
    fired = next(frame for frame, h in enumerate(height) if trigger.update(h))
    assert 720 <= fired <= 760


# ---------------------------------------------------------------- warped errors along the palms' DTW path


def _limb_tracks(n, offset=0.0):
    """Palms ``(n, 2, 3)`` from _palm_track and hand joints ``(n, 2, 20)`` following the same motion."""
    palm = _palm_track(n).reshape(n, 2, 3)
    t = np.linspace(0.0, 1.0, n)
    hand = np.stack([np.sin(np.pi * t[:, None] * (1 + np.arange(20)) / 10)] * 2, axis=1) + offset
    return palm, hand


def test_dtw_path_runs_from_corner_to_corner():
    a, b = _palm_track(50), _palm_track(70)
    mean, length, total, path = te.dtw(a, b, return_path=True)
    assert te.dtw(a, b) == (mean, length, total) and len(path) == length
    assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (49, 69)
    assert np.all(np.diff(path, axis=0) >= 0) and np.all(np.diff(path, axis=0).sum(axis=1) >= 1)


def test_warped_errors_equal_the_aligned_ones_at_the_same_pace():
    palm, hand = _limb_tracks(200)
    _, policy_hand = _limb_tracks(200, offset=0.05)                  # the same timing, fingers 0.05 rad off
    path = te.dtw(palm.reshape(200, -1), palm.reshape(200, -1), return_path=True)[3]
    diagonal = np.stack([np.arange(200)] * 2, axis=1)
    np.testing.assert_array_equal(path, diagonal)
    warped = te.path_errors(palm, policy_hand, palm, hand, path)
    aligned = te.path_errors(palm, policy_hand, palm, hand, diagonal)
    assert warped == aligned and warped[0] == 0.0 and warped[1] == pytest.approx(0.05)


def test_warped_errors_forgive_a_pause_the_aligned_ones_do_not():
    palm, hand = _limb_tracks(300)
    # The policy waits 60 steps at frame 150, then does the rest: the same motion, late.
    keep = np.concatenate((np.arange(150), np.full(60, 150), np.arange(150, 300)))
    policy_palm, policy_hand = palm[keep], hand[keep]
    path = te.dtw(policy_palm.reshape(len(keep), -1), palm.reshape(300, -1), return_path=True)[3]
    palm_warped, hand_warped = te.path_errors(policy_palm, policy_hand, palm, hand, path)
    aligned = np.stack([np.arange(300)] * 2, axis=1)
    palm_aligned, hand_aligned = te.path_errors(policy_palm, policy_hand, palm, hand, aligned)
    assert palm_warped < 1e-9 and hand_warped < 1e-9
    assert palm_aligned > 0.02 and hand_aligned > 0.1
