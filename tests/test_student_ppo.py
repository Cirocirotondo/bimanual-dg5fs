"""PPO fine-tuning of a distilled Student on the CPU (train.py --student-ppo; docs/adr/0005): the runner
configuration (groups, actor and critic classes), the checkpoint conversion (student_state_dict -> actor),
RSL-RL's recurrent PPO path on it, the Student's run settings and evaluate.py's loading of the result."""
import copy
import json
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from tensordict import TensorDict

ENVS, STEPS, ACTIONS = 8, 6, 4
DIMS = {"policy": 13, "student": 10, "privileged": 5}


def _observations():
    return TensorDict({group: torch.randn(ENVS, dim) for group, dim in DIMS.items()}, batch_size=[ENVS])


def _distilled_student():
    """A Student as the DistillationRunner builds it (RNNModel on the student group), with trained-looking
    normalizer statistics and std."""
    from rsl_rl.models import RNNModel

    student = RNNModel(_observations(), {"student": ["student"], "teacher": ["policy"]}, "student", ACTIONS,
                       hidden_dims=[32, 16], obs_normalization=True,
                       distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.2,
                                         "std_range": [0.1, 1e6]},
                       rnn_type="gru", rnn_hidden_dim=24)
    for _ in range(3):
        student.update_normalization(_observations())
    with torch.no_grad():
        student.distribution.std_param.fill_(0.17)
    return student


STUDENT_MODEL = {"class_name": "RNNModel", "hidden_dims": [32, 16], "activation": "elu", "obs_normalization": True,
                 "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.2, "std_type": "scalar",
                                      "std_range": [0.1, 1e6]},
                 "rnn_type": "gru", "rnn_hidden_dim": 24, "rnn_num_layers": 1}


def _train_cfg():
    """The runner dict train.py --student-ppo builds, for the test's Student."""
    import importlib.metadata as metadata

    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

    from bimanual_training.agents import MotionImitationStudentPPORunnerCfg
    from bimanual_training.student_ppo import configure_actor

    cfg = MotionImitationStudentPPORunnerCfg()
    configure_actor(cfg.actor, STUDENT_MODEL)
    cfg.critic.hidden_dims = [16]
    cfg.num_steps_per_env = STEPS
    cfg = handle_deprecated_rsl_rl_cfg(cfg, metadata.version("rsl-rl-lib"))
    train_cfg = cfg.to_dict()
    train_cfg["actor"]["distribution_cfg"]["std_range"] = [0.1, 1e6]
    train_cfg["multi_gpu"] = None
    return train_cfg


def _ppo(train_cfg=None):
    from rsl_rl.algorithms import PPO

    cfg = copy.deepcopy(train_cfg or _train_cfg())
    env = SimpleNamespace(num_envs=ENVS, num_actions=ACTIONS)
    return PPO.construct_algorithm(_observations(), env, cfg, "cpu")


# ---------------------------------------------------------------- configuration


def test_runner_cfg_reads_the_student_group_and_criticises_from_the_teachers():
    cfg = _train_cfg()
    assert cfg["obs_groups"] == {"actor": ["student"], "critic": ["policy"]}
    assert cfg["actor"]["class_name"] == "RNNModel" and cfg["critic"]["class_name"] == "MLPModel"
    assert (cfg["actor"]["rnn_type"], cfg["actor"]["rnn_hidden_dim"], cfg["actor"]["hidden_dims"]) == ("gru", 24, [32, 16])
    assert cfg["critic"]["distribution_cfg"] is None
    algorithm = cfg["algorithm"]
    assert (algorithm["class_name"], algorithm["learning_rate"], algorithm["schedule"], algorithm["entropy_coef"]) == \
        ("PPO", 1e-4, "adaptive", 0.0)
    assert cfg["num_steps_per_env"] == STEPS


def test_default_runner_cfg_is_the_distilled_students_shape():
    from bimanual_training.agents import MotionImitationDistillationRunnerCfg, MotionImitationStudentPPORunnerCfg

    actor, student = MotionImitationStudentPPORunnerCfg().actor, MotionImitationDistillationRunnerCfg().student
    for key in ("class_name", "hidden_dims", "activation", "obs_normalization", "rnn_type", "rnn_hidden_dim",
                "rnn_num_layers"):
        assert getattr(actor, key) == getattr(student, key), key
    assert MotionImitationStudentPPORunnerCfg().num_steps_per_env == 24


def test_ppo_builds_a_recurrent_actor_and_an_mlp_critic():
    from rsl_rl.models import MLPModel, RNNModel

    ppo = _ppo()
    assert isinstance(ppo.actor, RNNModel) and ppo.actor.is_recurrent
    assert type(ppo.critic) is MLPModel and not ppo.critic.is_recurrent
    assert ppo.actor.obs_groups == ["student"] and ppo.actor.obs_dim == DIMS["student"]
    assert ppo.critic.obs_groups == ["policy"] and ppo.critic.obs_dim == DIMS["policy"]


# ---------------------------------------------------------------- checkpoint conversion


def test_student_checkpoint_becomes_the_actor():
    from bimanual_training.student_ppo import student_actor_state_dict

    student = _distilled_student()
    loaded = {"student_state_dict": student.state_dict(), "teacher_state_dict": {}, "iter": 2999}
    ppo = _ppo()
    ppo._raw_actor.load_state_dict(student_actor_state_dict(loaded), strict=True)
    actor = ppo._raw_actor
    # Weights, normalizer and std all carried over: the same actions on the same observation sequence.
    student.eval(), actor.eval()
    with torch.no_grad():
        for _ in range(4):
            obs = _observations()
            assert torch.allclose(student(obs), actor(obs), atol=1e-6)
    assert torch.allclose(actor.distribution.std_param, torch.full((ACTIONS,), 0.17))
    assert torch.equal(actor.obs_normalizer._mean, student.obs_normalizer._mean)


def test_conversion_rejects_what_is_not_a_student():
    from bimanual_training.student_ppo import student_actor_state_dict

    with pytest.raises(ValueError, match="student_state_dict"):
        student_actor_state_dict({"actor_state_dict": {}, "critic_state_dict": {}})
    with pytest.raises(ValueError, match="recurrent"):
        student_actor_state_dict({"student_state_dict": {"mlp.0.weight": torch.zeros(1)}})


def test_recurrent_ppo_update_resets_memory_on_dones():
    ppo = _ppo()
    ppo._raw_actor.load_state_dict(_distilled_student().state_dict())
    before = ppo._raw_actor.rnn.rnn.weight_hh_l0.detach().clone()
    ppo.train_mode()
    with torch.inference_mode():                        # as OnPolicyRunner.learn's rollout
        for step in range(STEPS):
            obs = _observations()
            ppo.act(obs)
            dones = torch.zeros(ENVS)
            dones[step % ENVS] = 1.0
            ppo.process_env_step(obs, torch.randn(ENVS), dones, {})
            # The done environment's GRU state is zeroed for the next step.
            assert torch.all(ppo.actor.get_hidden_state()[:, step % ENVS] == 0.0)
        ppo.compute_returns(_observations())
    losses = ppo.update()
    assert set(losses) == {"value", "surrogate", "entropy"}
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    # The gradient reaches the GRU through the trajectory mini-batches.
    assert not torch.equal(ppo._raw_actor.rnn.rnn.weight_hh_l0.detach(), before)


# ---------------------------------------------------------------- run settings and detection


def _train_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "training" / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _student_run(tmp_path, recover_any_loss=False):
    run = tmp_path / "student_run"
    run.mkdir()
    env = {"stage": 2, "reference": "basin_3", "object": "basin", "recovery_enabled": True,
           "recovery_recover_any_loss": recover_any_loss, "student_observations": True, "seed": 42,
           "rsi_start_index": 3, "observation_space": 233}
    (run / "config.json").write_text(json.dumps({"env": env, "agent": {"student": STUDENT_MODEL}}))
    checkpoint = run / "model_2999.pt"
    torch.save({"student_state_dict": _distilled_student().state_dict(), "iter": 2999}, checkpoint)
    return checkpoint


def test_student_env_settings_are_the_students_run(tmp_path):
    train = _train_module()
    checkpoint = _student_run(tmp_path)
    args = train.build_parser().parse_args(["--student-ppo", str(checkpoint), "--learning-rate", "5e-5"])
    settings = train.student_env_settings(args)
    assert (args.stage, args.reference) == (2, "basin_3")
    assert settings == {"object": "basin", "recovery_enabled": True, "recovery_recover_any_loss": True,
                        "student_observations": True}
    for flags in (["--aux-weight", "0.1"], ["--distill-lr", "1e-3"], ["--distill-teacher", "t.pt"]):
        args = train.build_parser().parse_args(["--student-ppo", str(checkpoint), *flags])
        with pytest.raises(SystemExit):
            train.student_env_settings(args)


def test_detection_of_a_fine_tuned_students_checkpoint():
    from bimanual_training.student_ppo import is_student_ppo

    ppo = _ppo()
    saved = ppo.save()
    assert is_student_ppo(saved, {"student_ppo": True})
    assert is_student_ppo(saved, None)                              # no config.json: the recurrent actor tells
    assert not is_student_ppo({"actor_state_dict": {"mlp.0.weight": 0}}, {"agent": {}})     # a PPO Teacher
    assert not is_student_ppo({"student_state_dict": {}}, None)     # a distilled Student


def _evaluate_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "training" / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_loads_a_fine_tuned_student_with_its_memory(tmp_path):
    from rsl_rl.models import RNNModel

    evaluate = _evaluate_module()
    train_cfg = _train_cfg()
    ppo = _ppo(train_cfg)
    ppo._raw_actor.load_state_dict(_distilled_student().state_dict())
    run = tmp_path / "ppo_run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"env": {}, "agent": train_cfg, "student_ppo": True}))
    checkpoint = run / "model_2.pt"
    torch.save({**ppo.save(), "iter": 2, "infos": None}, checkpoint)

    spaces = gym.spaces.Dict({group: gym.spaces.Box(-1.0, 1.0, (dim,)) for group, dim in DIMS.items()})
    env = SimpleNamespace(single_observation_space=spaces, cfg=SimpleNamespace(action_space=ACTIONS))
    assert evaluate.is_distilled(str(checkpoint))
    policy = evaluate.load_policy(env, str(checkpoint), "cpu")
    assert isinstance(policy, RNNModel) and not policy.training and policy.obs_groups == ["student"]
    actor = ppo._raw_actor.eval()
    actor.reset()
    with torch.no_grad():
        sequence = [_observations()[:1] for _ in range(3)]
        expected = [actor(obs) for obs in sequence]
        assert all(torch.allclose(policy(obs), e, atol=1e-6) for obs, e in zip(sequence, expected))
        policy.reset()                                  # a new rollout: the memory starts empty again
        assert torch.allclose(policy(sequence[0]), expected[0], atol=1e-6)
    # Without the group the environment refuses it, as for a distilled Student.
    env.single_observation_space = gym.spaces.Dict({"policy": spaces["policy"]})
    with pytest.raises(SystemExit, match="student"):
        evaluate.load_policy(env, str(checkpoint), "cpu")
