#!/usr/bin/env python3
"""Trains the Motion imitation policy with RSL-RL PPO.

    env -u PYTHONPATH deps/IsaacLab/.venv/bin/python training/scripts/train.py [--num-envs 1024]
    ... --max-iterations 5 --num-envs 64          # smoke test
    ... --resume training/logs/motion_imitation/<run>/model_1000.pt   # --max-iterations more
    ... --schedule adaptive --learning-rate 1e-3                      # RSL-RL's adaptive learning rate

Logs and checkpoints go to training/logs/motion_imitation/<date>_<time>[_name]
(TensorBoard: tensorboard --logdir training/logs).

Distillation (docs/adr/0005-recurrent-student-distilled-without-phase.md): --distill-teacher CKPT
trains a recurrent Student (GRU) to reproduce the PPO Teacher CKPT with RSL-RL's DistillationRunner
instead. The environment is the Teacher's (its config.json: Training stage, Reference, Object, grasp
recovery settings, ...; --set still overrides) with the Student observation group on and every Hand
loss entering a Recovery (recovery_recover_any_loss). Run directory, config.json, model_<N>.pt,
--resume (a distillation checkpoint) and --max-iterations work as for PPO.

    ... --stage 2 --num-envs 1024 --distill-teacher training/logs/motion_imitation/<teacher run>/model_69999.pt
    ... --aux-weight 0.1      # variant b: the Student's memory also reconstructs the Phases and lost bits
    ... --distill-hand-weight 5   # the imitation loss weighs the Hand residuals 5x (the twists 1x)

Student fine-tuning (docs/adr/0005): --student-ppo CKPT runs PPO from a distilled Student (a distillation
checkpoint): the actor is the Student's GRU model with its weights, observation normalizer and std, on the
student group; the critic a fresh MLP on the Teacher's observation (the policy group: asymmetric). The
environment is the Student's run (its config.json; --set still overrides), every Hand loss still entering a
Recovery. Defaults: lr 1e-4 adaptive, entropy 0, min std 0.1, the Student's std (--init-std overrides it at
the start, not on a resume). Checkpoints are PPO's; --resume takes one of this run's, not the Student's.

    ... --num-envs 1024 --name student_b_ppo --student-ppo training/logs/motion_imitation/<student run>/model_2999.pt
    ... --critic-init training/logs/motion_imitation/<teacher run>/model_N.pt   # start the critic from the Teacher's
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from bimanual_training import LOGS_DIR
from bimanual_training.launch import add_env_arguments, make_env, parse_settings, run_env_settings

# The Student's Gaussian head: its noise in the rollouts (DAgger) and the floor RSL-RL clamps it to.
STUDENT_INIT_STD = 0.2
STUDENT_MIN_STD = 0.1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_env_arguments(parser)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="", help="suffix of the run directory")
    parser.add_argument("--resume", default=None, help="checkpoint to continue from")
    parser.add_argument("--log-dir", default=None, help="exact run directory (the fleet supervisor sets it)")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--schedule", choices=("fixed", "adaptive"), default=None)
    parser.add_argument("--init-std", type=float, default=None,
                        help="initial exploration noise of the policy (default 1.0)")
    parser.add_argument("--entropy-coef", type=float, default=None, help="entropy bonus (default 0.001)")
    parser.add_argument("--min-std", type=float, default=None,
                        help="floor of the exploration noise: low-noise runs collapse once it falls below ~0.13")
    parser.add_argument("--rsi-start-probability", type=float, default=None,
                        help="fraction of episodes starting at the Reference's first frame")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override an environment setting, e.g. --set arm_action_rate_weight=0.4 (repeatable)")
    distillation = parser.add_argument_group("distillation (docs/adr/0005)")
    distillation.add_argument("--distill-teacher", default=None, metavar="CKPT",
                         help="distil a recurrent Student from this PPO checkpoint (its run's config.json gives "
                              "the environment) instead of training PPO")
    distillation.add_argument("--student-rnn-hidden", type=int, default=None, help="the Student's GRU size (default 256)")
    distillation.add_argument("--distill-lr", type=float, default=None, help="the Student's learning rate (default 1e-3)")
    distillation.add_argument("--distill-loss", choices=("mse", "huber"), default=None,
                         help="the imitation loss on the mean actions (default mse)")
    distillation.add_argument("--distill-hand-weight", type=float, default=1.0,
                         help="weight of the imitation loss on the Hand residuals (40 of the 52 action dimensions; "
                              "the twists keep 1); default 1: the plain loss")
    distillation.add_argument("--aux-weight", type=float, default=0.0,
                         help="> 0: variant b, the Student's GRU state also reconstructs the privileged inputs "
                              "(Phases, lost bits) with this weight; 0: variant a, imitation only")
    fine_tune = parser.add_argument_group("Student fine-tuning (docs/adr/0005)")
    fine_tune.add_argument("--student-ppo", default=None, metavar="CKPT",
                           help="PPO from this distilled Student (a --distill-teacher checkpoint; its run's config.json "
                                "gives the environment and the model) with an MLP critic on the Teacher's observation")
    fine_tune.add_argument("--critic-init", default=None, metavar="CKPT",
                           help="--student-ppo: start the critic from this PPO checkpoint's (e.g. the Teacher's; "
                                "same observation and critic shape) instead of a fresh one")
    return parser


def main():
    args = build_parser().parse_args()

    overrides = {"seed": args.seed}
    if args.critic_init and not args.student_ppo:
        raise SystemExit("--critic-init: only with --student-ppo")
    if args.student_ppo:
        overrides.update(student_env_settings(args))
    if args.distill_teacher:
        overrides.update(teacher_env_settings(args))
    if args.rsi_start_probability is not None:
        overrides["rsi_start_probability"] = args.rsi_start_probability
    overrides.update(parse_settings(args.set))
    env, stack = make_env(args, **overrides)
    try:
        if args.distill_teacher:
            distill(args, env)
            return
        if args.student_ppo:
            student_ppo(args, env)
            return
        import importlib.metadata as metadata

        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        from rsl_rl.runners import OnPolicyRunner

        from bimanual_training.agents import MotionImitationPPORunnerCfg

        agent_cfg = MotionImitationPPORunnerCfg()
        agent_cfg.seed = args.seed
        agent_cfg.device = args.device
        if args.max_iterations is not None:
            agent_cfg.max_iterations = args.max_iterations
        if args.learning_rate is not None:
            agent_cfg.algorithm.learning_rate = args.learning_rate
        if args.schedule is not None:
            agent_cfg.algorithm.schedule = args.schedule
        if args.init_std is not None:
            agent_cfg.actor.distribution_cfg.init_std = args.init_std
        if args.entropy_coef is not None:
            agent_cfg.algorithm.entropy_coef = args.entropy_coef
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
        if args.log_dir:
            log_dir = Path(args.log_dir).resolve()
        else:
            run = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.name}" if args.name else "")
            log_dir = LOGS_DIR / agent_cfg.experiment_name / run
        os.makedirs(log_dir, exist_ok=True)
        (log_dir / "config.json").write_text(json.dumps(
            {"env": env.cfg.to_dict(), "agent": agent_cfg.to_dict(), "args": vars(args)}, indent=2, default=str))

        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        train_cfg = agent_cfg.to_dict()
        if args.min_std is not None:
            # RSL-RL's GaussianDistribution clamps its std to std_range; Isaac Lab's cfg
            # does not expose it, so it is set in the dict the runner is built from.
            train_cfg["actor"]["distribution_cfg"]["std_range"] = [args.min_std, 1.0e6]
        runner = OnPolicyRunner(wrapped, train_cfg, log_dir=str(log_dir), device=agent_cfg.device)
        if args.resume:
            import torch

            # A checkpoint expanded to a new observation layout (scripts/expand_checkpoint.py)
            # carries no optimizer state: Adam starts afresh.
            fresh = torch.load(args.resume, map_location="cpu", weights_only=False).get("optimizer_state_dict") is None
            runner.load(args.resume, load_cfg={"actor": True, "critic": True, "optimizer": not fresh,
                                               "iteration": True} if fresh else None)
            if args.init_std is not None:
                # On a resume the checkpoint's noise would win: set it explicitly
                # (e.g. lowering it to fine-tune a policy for smoothness).
                with torch.no_grad():
                    runner.alg._raw_actor.distribution.std_param.fill_(args.init_std)
        print(f"[train] {env.num_envs} envs, Reference '{env.cfg.reference}' ({env.reference.frames} frames), "
              f"lr {agent_cfg.algorithm.learning_rate} {agent_cfg.algorithm.schedule}, "
              f"init std {agent_cfg.actor.distribution_cfg.init_std}, entropy {agent_cfg.algorithm.entropy_coef}, "
              f"RSI {env.cfg.rsi_start_probability:.0%} at frame 0, "
              f"from iteration {runner.current_learning_iteration}, logging to {log_dir}", flush=True)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
    finally:
        env.close()
        stack.close()


def teacher_env_settings(args):
    """The Teacher's environment (its run's config.json) for a Distillation, with the Student
    observation group and every Hand loss entering a Recovery; sets ``args.stage`` (and
    ``args.reference`` unless given) to the Teacher's."""
    ppo_only = [flag for flag, value in (("--learning-rate", args.learning_rate), ("--schedule", args.schedule),
                                          ("--init-std", args.init_std), ("--entropy-coef", args.entropy_coef),
                                          ("--min-std", args.min_std)) if value is not None]
    if ppo_only:
        raise SystemExit(f"{', '.join(ppo_only)}: PPO settings, not used by --distill-teacher "
                         "(see --distill-lr, --distill-loss, --student-rnn-hidden, --aux-weight, "
                         "--distill-hand-weight)")
    config = Path(args.distill_teacher).resolve().parent / "config.json"
    if not config.is_file():
        raise SystemExit(f"--distill-teacher: no {config} next to the checkpoint (it names the Teacher's environment)")
    stage, settings = run_env_settings(json.loads(config.read_text())["env"])
    if args.stage != stage:
        print(f"[distill] Training stage {stage}, the Teacher's", flush=True)
    args.stage = stage
    if args.reference is None:
        args.reference = settings.get("reference")
    settings.pop("reference", None)
    settings.update(student_observations=True, recovery_recover_any_loss=True)
    return settings


def distillation_algorithm_cfg(args, base, env_cfg):
    """The Distillation algorithm's settings from the command line: ``base`` (RSL-RL's Distillation) as it
    is, or our subclass when the Student also reconstructs the privileged inputs (--aux-weight > 0) or the
    imitation loss weighs the Hand residuals (--distill-hand-weight != 1)."""
    from bimanual_training.agents import AuxDistillationAlgorithmCfg, WeightedDistillationAlgorithmCfg
    from bimanual_training.distillation import hand_action_mask
    from bimanual_training.motion_imitation_cfg import ACTIONS_PER_LIMB

    if args.distill_hand_weight <= 0.0:
        raise SystemExit("--distill-hand-weight must be > 0")
    # With Hand weight 1 and no reconstruction, RSL-RL's own class (variant a as before).
    if args.aux_weight <= 0.0 and args.distill_hand_weight == 1.0:
        return base
    common = dict(num_learning_epochs=base.num_learning_epochs, learning_rate=base.learning_rate,
                  gradient_length=base.gradient_length, max_grad_norm=base.max_grad_norm, optimizer=base.optimizer,
                  loss_type=base.loss_type)
    if args.distill_hand_weight != 1.0:
        common.update(hand_weight=args.distill_hand_weight,
                      hand_mask=hand_action_mask(env_cfg.action_space, ACTIONS_PER_LIMB))
    if args.aux_weight > 0.0:
        return AuxDistillationAlgorithmCfg(aux_weight=args.aux_weight,
                                           aux_binary=env_cfg.student_observation_layout()[2], **common)
    return WeightedDistillationAlgorithmCfg(**common)


def distill(args, env):
    """Train the Student with RSL-RL's DistillationRunner (args from main)."""
    import importlib.metadata as metadata

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import DistillationRunner

    from bimanual_training.agents import MotionImitationDistillationRunnerCfg

    agent_cfg = MotionImitationDistillationRunnerCfg()
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    # The Teacher's model as it was trained (RSL-RL loads it strictly).
    teacher_run = json.loads((Path(args.distill_teacher).resolve().parent / "config.json").read_text())
    actor = teacher_run.get("agent", {}).get("actor") or {}
    for key in ("hidden_dims", "activation", "obs_normalization"):
        if key in actor:
            setattr(agent_cfg.teacher, key, actor[key])
    if (actor.get("distribution_cfg") or {}).get("std_type"):
        agent_cfg.teacher.distribution_cfg.std_type = actor["distribution_cfg"]["std_type"]
    agent_cfg.student.distribution_cfg.init_std = STUDENT_INIT_STD
    if args.student_rnn_hidden is not None:
        agent_cfg.student.rnn_hidden_dim = args.student_rnn_hidden
    if args.distill_lr is not None:
        agent_cfg.algorithm.learning_rate = args.distill_lr
    if args.distill_loss is not None:
        agent_cfg.algorithm.loss_type = args.distill_loss
    agent_cfg.algorithm = distillation_algorithm_cfg(args, agent_cfg.algorithm, env.cfg)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    train_cfg = agent_cfg.to_dict()
    # RSL-RL's GaussianDistribution clamps its std to std_range, which Isaac Lab's cfg does not expose.
    train_cfg["student"]["distribution_cfg"]["std_range"] = [STUDENT_MIN_STD, 1.0e6]
    if args.log_dir:
        log_dir = Path(args.log_dir).resolve()
    else:
        run = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.name}" if args.name else "")
        log_dir = LOGS_DIR / agent_cfg.experiment_name / run
    os.makedirs(log_dir, exist_ok=True)
    # Before the runner: it pops the class names out of the dict it is given.
    (log_dir / "config.json").write_text(json.dumps(
        {"env": env.cfg.to_dict(), "agent": train_cfg, "args": vars(args),
         "teacher": str(Path(args.distill_teacher).resolve())}, indent=2, default=str))

    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = DistillationRunner(wrapped, train_cfg, log_dir=str(log_dir), device=agent_cfg.device)
    if args.resume:
        if "student_state_dict" not in torch.load(args.resume, map_location="cpu", weights_only=False):
            raise SystemExit(f"--resume {args.resume}: not a distillation checkpoint (no student_state_dict)")
        runner.load(args.resume)                 # Student, Teacher, optimizer and iteration
    else:
        runner.load(args.distill_teacher)        # a PPO checkpoint: the Teacher only (strict)
    algorithm = agent_cfg.algorithm
    print(f"[distill] {env.num_envs} envs, Reference '{env.cfg.reference}' ({env.reference.frames} frames), "
          f"Teacher {args.distill_teacher} ({env.cfg.observation_space} obs), Student GRU "
          f"{agent_cfg.student.rnn_hidden_dim} + MLP {list(agent_cfg.student.hidden_dims)} "
          f"({env.cfg.student_observation_space()} obs), lr {algorithm.learning_rate}, loss {algorithm.loss_type}, "
          f"aux weight {args.aux_weight}, hand weight {args.distill_hand_weight}, from iteration {runner.current_learning_iteration}, "
          f"logging to {log_dir}", flush=True)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)


def student_env_settings(args):
    """The Student's environment (its distillation run's config.json) for --student-ppo, with the Student
    observation group and every Hand loss entering a Recovery; sets ``args.stage`` (and ``args.reference``
    unless given) to the Student's."""
    from bimanual_training.student_ppo import student_run_config

    if args.distill_teacher:
        raise SystemExit("--student-ppo and --distill-teacher: one or the other")
    distill_only = [flag for flag, value in (("--student-rnn-hidden", args.student_rnn_hidden),
                                             ("--distill-lr", args.distill_lr), ("--distill-loss", args.distill_loss))
                    if value is not None]
    distill_only += [flag for flag, value, default in (("--distill-hand-weight", args.distill_hand_weight, 1.0),
                                                       ("--aux-weight", args.aux_weight, 0.0)) if value != default]
    if distill_only:
        raise SystemExit(f"{', '.join(distill_only)}: Distillation settings, not used by --student-ppo")
    stage, settings = run_env_settings(student_run_config(args.student_ppo)["env"])
    if args.stage != stage:
        print(f"[student-ppo] Training stage {stage}, the Student's", flush=True)
    args.stage = stage
    if args.reference is None:
        args.reference = settings.get("reference")
    settings.pop("reference", None)
    settings.update(student_observations=True, recovery_recover_any_loss=True)
    return settings


def student_ppo(args, env):
    """PPO fine-tuning of a distilled Student with an asymmetric critic (args from main)."""
    import importlib.metadata as metadata

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import OnPolicyRunner

    from bimanual_training.agents import MotionImitationStudentPPORunnerCfg
    from bimanual_training.student_ppo import configure_actor, student_actor_state_dict, student_run_config

    student_run = student_run_config(args.student_ppo)
    agent_cfg = MotionImitationStudentPPORunnerCfg()
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    # The Student's model as it was distilled (its weights load strictly).
    configure_actor(agent_cfg.actor, student_run.get("agent", {}).get("student") or {})
    if args.learning_rate is not None:
        agent_cfg.algorithm.learning_rate = args.learning_rate
    if args.schedule is not None:
        agent_cfg.algorithm.schedule = args.schedule
    if args.entropy_coef is not None:
        agent_cfg.algorithm.entropy_coef = args.entropy_coef
    min_std = STUDENT_MIN_STD if args.min_std is None else args.min_std
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    train_cfg = agent_cfg.to_dict()
    # RSL-RL's GaussianDistribution clamps its std to std_range, which Isaac Lab's cfg does not expose.
    train_cfg["actor"]["distribution_cfg"]["std_range"] = [min_std, 1.0e6]
    if args.log_dir:
        log_dir = Path(args.log_dir).resolve()
    else:
        run = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.name}" if args.name else "")
        log_dir = LOGS_DIR / agent_cfg.experiment_name / run
    os.makedirs(log_dir, exist_ok=True)
    # Before the runner: it pops the class names out of the dict it is given.
    (log_dir / "config.json").write_text(json.dumps(
        {"env": env.cfg.to_dict(), "agent": train_cfg, "args": vars(args), "student_ppo": True,
         "student": str(Path(args.student_ppo).resolve())}, indent=2, default=str))

    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, train_cfg, log_dir=str(log_dir), device=agent_cfg.device)
    actor = runner.alg._raw_actor
    if args.resume:
        loaded = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "actor_state_dict" not in loaded:
            raise SystemExit(f"--resume {args.resume}: not a --student-ppo checkpoint (no actor_state_dict; the "
                             "Student itself is given with --student-ppo)")
        runner.load(args.resume)                 # actor, critic, optimizer and iteration
        start = f"resumed {args.resume}"
    else:
        loaded = torch.load(args.student_ppo, map_location="cpu", weights_only=False)
        try:
            actor.load_state_dict(student_actor_state_dict(loaded), strict=True)
        except ValueError as error:
            raise SystemExit(f"--student-ppo {args.student_ppo}: {error}")
        if args.critic_init:
            critic = torch.load(args.critic_init, map_location="cpu", weights_only=False).get("critic_state_dict")
            if critic is None:
                raise SystemExit(f"--critic-init {args.critic_init}: no critic_state_dict (not a PPO checkpoint)")
            runner.alg._raw_critic.load_state_dict(critic, strict=True)
        if args.init_std is not None:
            # Only at the start: a supervised restart (--resume) keeps the std the run has learnt.
            with torch.no_grad():
                actor.distribution.std_param.fill_(args.init_std)
        start = f"Student {args.student_ppo}, critic {'from ' + args.critic_init if args.critic_init else 'fresh'}"
    algorithm = agent_cfg.algorithm
    print(f"[student-ppo] {env.num_envs} envs, Reference '{env.cfg.reference}' ({env.reference.frames} frames), "
          f"actor GRU {agent_cfg.actor.rnn_hidden_dim} + MLP {list(agent_cfg.actor.hidden_dims)} on "
          f"{agent_cfg.obs_groups['actor']} ({env.cfg.student_observation_space()} obs), critic MLP "
          f"{list(agent_cfg.critic.hidden_dims)} on {agent_cfg.obs_groups['critic']} ({env.cfg.observation_space} obs), "
          f"lr {algorithm.learning_rate} {algorithm.schedule}, entropy {algorithm.entropy_coef}, std "
          f"{actor.distribution.std_param.mean().item():.3f} (min {min_std}), {start}, "
          f"from iteration {runner.current_learning_iteration}, logging to {log_dir}", flush=True)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()
