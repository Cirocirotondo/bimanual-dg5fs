"""RSL-RL settings: PPO with simtoolreal_newton's hyperparameters on RSL-RL's OnPolicyRunner, the
distillation of a recurrent Student from a PPO Teacher on RSL-RL's DistillationRunner, and the PPO
fine-tuning of that Student with an asymmetric critic."""
from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRNNModelCfg,
)


@configclass
class MotionImitationPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "motion_imitation"
    # Reference state initialization already spreads the episodes over the Reference.
    init_at_random_ep_len = False
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-5,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


# Distillation (docs/adr/0005-recurrent-student-distilled-without-phase.md): variant b's algorithm,
# RSL-RL's Distillation with the auxiliary reconstruction of the privileged inputs (distillation.py).
AUX_DISTILLATION_CLASS = "bimanual_training.distillation:AuxReconstructionDistillation"
# Variant a with the imitation loss weighted on the Hand dimensions (train.py --distill-hand-weight).
WEIGHTED_DISTILLATION_CLASS = "bimanual_training.distillation:WeightedDistillation"


@configclass
class WeightedDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    """RslRlDistillationAlgorithmCfg plus the imitation loss's weight on the Hand dimensions (distillation.py)."""

    class_name: str = WEIGHTED_DISTILLATION_CLASS
    # Weight of the Hand residuals' imitation loss (the twists' is 1); 1: RSL-RL's loss unchanged.
    hand_weight: float = 1.0
    # Per action dimension: a Hand residual or a twist value; set from the action layout when hand_weight != 1.
    hand_mask: list | None = None


@configclass
class AuxDistillationAlgorithmCfg(WeightedDistillationAlgorithmCfg):
    """WeightedDistillationAlgorithmCfg plus the reconstruction head's settings (distillation.py)."""

    class_name: str = AUX_DISTILLATION_CLASS
    # Weight of the reconstruction loss next to the imitation loss.
    aux_weight: float = 0.1
    # The observation group reconstructed from the Student's recurrent latent.
    aux_group: str = "privileged"
    # Per column of that group: a bit (binary cross-entropy on logits) or a Phase (sigmoid, squared error);
    # set from the environment's student_observation_layout.
    aux_binary: list = MISSING


@configclass
class MotionImitationDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """A recurrent Student (GRU, then the Teacher's MLP shape) distilled from a PPO Teacher. The Student
    reads the "student" group, the Teacher the "policy" group it was trained on; the Teacher's model
    must match its checkpoint (train.py --distill-teacher fills it from the Teacher's config.json)."""

    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "motion_imitation"
    init_at_random_ep_len = False
    obs_groups = {"student": ["student"], "teacher": ["policy"]}
    student = RslRlRNNModelCfg(
        hidden_dims=[512, 256],
        activation="elu",
        obs_normalization=True,
        # The Student samples in its rollouts (DAgger visits states near its own mistakes) and acts with
        # the mean at evaluation; a Gaussian head also keeps a later PPO fine-tune possible.
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.2),
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[512, 256],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=24,
        max_grad_norm=1.0,
        loss_type="mse",
    )


@configclass
class MotionImitationStudentPPORunnerCfg(MotionImitationPPORunnerCfg):
    """PPO fine-tuning of a distilled Student (train.py --student-ppo; docs/adr/0005): the actor is the
    Student's recurrent model (GRU, then its MLP; initialised from the distillation checkpoint, whose shape
    train.py copies from the Student's config.json) on the "student" group, the critic a fresh MLP on the
    Teacher's "policy" group (asymmetric: it sees the Phase and the lost bits the actor must infer).
    RSL-RL's PPO takes its recurrent path (trajectory mini-batches, hidden states reset on dones)."""

    obs_groups = {"actor": ["student"], "critic": ["policy"]}
    actor = RslRlRNNModelCfg(
        hidden_dims=[512, 256],
        activation="elu",
        obs_normalization=True,
        # The Student's own std comes with its weights (--init-std overrides it).
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.2),
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256], activation="elu", obs_normalization=True)
    # The project's PPO recipe (adaptive schedule, no entropy bonus; the std floor 0.1 is train.py's
    # --min-std default here), with a lower first learning rate: the actor is already trained.
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
