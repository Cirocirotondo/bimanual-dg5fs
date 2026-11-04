"""PPO fine-tuning of a distilled Student with an asymmetric critic
(docs/adr/0005-recurrent-student-distilled-without-phase.md: "a later RL fine-tune").

train.py --student-ppo CKPT: the actor is the Student's recurrent model (agents.MotionImitationStudentPPORunnerCfg)
initialised from the distillation checkpoint's ``student_state_dict``, the critic a fresh MLP on the
Teacher's observation. The Student's model is RSL-RL's ``RNNModel`` in both runners, so its weights (GRU, MLP,
observation normalizer, Gaussian std) load into the PPO actor unchanged. The run's config.json carries
``"student_ppo": true``; its checkpoints are PPO's (``actor_state_dict``, ``critic_state_dict``) and
evaluate.py loads their actor as a Student (``is_student_ppo``).
"""
from __future__ import annotations

import json
from pathlib import Path

# The Student's model settings copied into the PPO actor so its weights load strictly.
STUDENT_MODEL_KEYS = ("hidden_dims", "activation", "obs_normalization", "rnn_type", "rnn_hidden_dim", "rnn_num_layers")
# The key a recurrent RSL-RL model's GRU/LSTM weights start with.
RNN_PREFIX = "rnn."


def is_recurrent_state_dict(state_dict: dict) -> bool:
    """True for the weights of a recurrent RSL-RL model (RNNModel)."""
    return any(key.startswith(RNN_PREFIX) for key in state_dict)


def student_actor_state_dict(loaded: dict) -> dict:
    """The PPO actor's initial weights from a loaded distillation checkpoint: its ``student_state_dict`` as
    it is (the same RNNModel: normalizer, GRU, MLP, Gaussian std)."""
    if "student_state_dict" not in loaded:
        raise ValueError("not a distillation checkpoint (no student_state_dict): --student-ppo takes a Student "
                         "trained with --distill-teacher")
    state = dict(loaded["student_state_dict"])
    if not is_recurrent_state_dict(state):
        raise ValueError("the Student's weights have no recurrent module")
    return state


def configure_actor(actor_cfg, student_model: dict) -> None:
    """Copy the Student's model settings (its run's ``agent["student"]``) onto the PPO actor's cfg."""
    for key in STUDENT_MODEL_KEYS:
        if key in student_model:
            setattr(actor_cfg, key, student_model[key])
    distribution = student_model.get("distribution_cfg") or {}
    for key in ("init_std", "std_type"):
        if key in distribution:
            setattr(actor_cfg.distribution_cfg, key, distribution[key])


def student_run_config(checkpoint) -> dict:
    """The config.json next to a Student's checkpoint (its distillation run)."""
    config = Path(checkpoint).resolve().parent / "config.json"
    if not config.is_file():
        raise SystemExit(f"--student-ppo: no {config} next to the checkpoint (it names the Student's environment "
                         "and model)")
    return json.loads(config.read_text())


def is_student_ppo(loaded: dict, run_config: dict | None) -> bool:
    """True for a checkpoint of train.py --student-ppo: a PPO checkpoint whose run's config.json says
    ``student_ppo`` (or, without a config.json, whose actor is recurrent)."""
    if "actor_state_dict" not in loaded:
        return False
    if run_config is not None and "student_ppo" in run_config:
        return bool(run_config["student_ppo"])
    return is_recurrent_state_dict(loaded["actor_state_dict"])
