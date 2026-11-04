"""Distillation of a Student from a Teacher with an auxiliary reconstruction of the privileged inputs
(docs/adr/0005-recurrent-student-distilled-without-phase.md, variant b).

RSL-RL's ``Distillation`` (DAgger: the Student drives, the Teacher's mean action is the label) plus a
linear head on the Student's recurrent latent (after the GRU, before its MLP) that predicts the
environment's "privileged" observation group: the Phases (in [0, 1], through a sigmoid, mean squared
error) and the bits (the lost bits, the Set-down bit: logits, binary cross-entropy). The loss is
imitation + ``aux_weight`` x reconstruction; both are logged (Loss/behavior, Loss/aux). The head
only shapes the memory during training: it is saved with the checkpoint (``aux_head_state_dict``)
and ignored at inference, where the Student is RSL-RL's own model.

Both variants can weight the imitation loss per action dimension (``hand_weight`` on the Hand
residuals, 1 on the twists; ``WeightedDistillation``, the base of the auxiliary variant): the Hand
residuals are small and a plain mean barely sees them. With ``hand_weight`` 1 the loss is RSL-RL's own.

Selected by the runner configuration's ``algorithm.class_name`` (agents.AUX_DISTILLATION_CLASS,
agents.WEIGHTED_DISTILLATION_CLASS).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms import Distillation
from rsl_rl.utils import resolve_optimizer


def reconstruction_loss(prediction, target, binary):
    """Mean squared error of ``sigmoid(prediction)`` against ``target`` on the continuous columns (the
    Phases) plus binary cross-entropy of the logits on the ``binary`` columns (bool ``(K,)``); each term
    averaged over its own columns, absent when it has none."""
    loss = prediction.new_zeros(())
    if bool((~binary).any()):
        loss = loss + nn.functional.mse_loss(torch.sigmoid(prediction[:, ~binary]), target[:, ~binary])
    if bool(binary.any()):
        loss = loss + nn.functional.binary_cross_entropy_with_logits(prediction[:, binary], target[:, binary])
    return loss


ELEMENTWISE_LOSSES = {"mse": nn.functional.mse_loss, "huber": nn.functional.huber_loss}


def hand_action_mask(num_actions: int, actions_per_limb: int, twist_actions: int = 6) -> list[bool]:
    """Per action dimension: a Hand residual (True) or a twist value (False); the action is per Limb
    ``twist_actions`` twist values, then the Hand residuals (motion_imitation_env._pre_physics_step)."""
    if num_actions % actions_per_limb:
        raise ValueError(f"{num_actions} actions are not whole Limbs of {actions_per_limb}")
    return [i % actions_per_limb >= twist_actions for i in range(num_actions)]


class WeightedImitationLoss:
    """The imitation loss with a weight per action dimension: ``mean over batch and dimensions of
    weight[d] * elementwise_loss(student, teacher)[.., d]``, the weight ``hand_weight`` on the Hand
    dimensions and 1 on the others; all weights 1 give RSL-RL's mean-reduced loss. It also accumulates the
    unweighted loss of either part for logging (``pop_parts``)."""

    def __init__(self, loss_type: str, hand_weight: float, hand_mask, device="cpu"):
        if loss_type not in ELEMENTWISE_LOSSES:
            raise ValueError(f"Unknown loss type: {loss_type}. Supported types are: {list(ELEMENTWISE_LOSSES)}")
        self.elementwise = ELEMENTWISE_LOSSES[loss_type]
        self.hand = torch.tensor(list(hand_mask), dtype=torch.bool, device=device)
        if not bool(self.hand.any()):
            raise ValueError("hand_mask: no Hand dimension")
        self.weights = torch.where(self.hand, float(hand_weight), 1.0)
        self._hand_sum = self._twist_sum = 0.0
        self._count = 0

    def __call__(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.elementwise(input, target, reduction="none")
        with torch.no_grad():
            self._hand_sum = self._hand_sum + loss[..., self.hand].mean()
            if bool((~self.hand).any()):
                self._twist_sum = self._twist_sum + loss[..., ~self.hand].mean()
            self._count += 1
        return (loss * self.weights).mean()

    def pop_parts(self) -> dict[str, float]:
        """The mean unweighted loss on the Hand and on the twist dimensions since the last call."""
        if not self._count:
            return {}
        parts = {"behavior_hand": float(self._hand_sum) / self._count,
                 "behavior_twist": float(self._twist_sum) / self._count}
        self._hand_sum = self._twist_sum = 0.0
        self._count = 0
        return parts


class WeightedDistillation(Distillation):
    """RSL-RL's ``Distillation`` with the imitation loss weighted ``hand_weight`` on the Hand dimensions
    (``hand_mask``, one bool per action dimension) and 1 on the twists; with ``hand_weight`` 1 it is
    RSL-RL's algorithm unchanged. A weighted run also logs the unweighted Hand and twist parts
    (Loss/behavior_hand, Loss/behavior_twist)."""

    def __init__(self, student, teacher, storage, hand_weight: float = 1.0, hand_mask: list[bool] | None = None,
                 loss_type: str = "mse", device: str = "cpu", **kwargs):
        super().__init__(student, teacher, storage, loss_type=loss_type, device=device, **kwargs)
        self.hand_weight = float(hand_weight)
        if self.hand_weight != 1.0:
            if hand_mask is None:
                raise ValueError("hand_weight != 1 needs hand_mask: one bool per action dimension")
            self.loss_fn = WeightedImitationLoss(loss_type, self.hand_weight, hand_mask, device=self.device)

    def _imitation_parts(self) -> dict[str, float]:
        return self.loss_fn.pop_parts() if isinstance(self.loss_fn, WeightedImitationLoss) else {}

    def update(self) -> dict[str, float]:
        losses = super().update()
        losses.update(self._imitation_parts())
        return losses


class AuxReconstructionDistillation(WeightedDistillation):
    """``Distillation`` whose Student latent also reconstructs the observation group ``aux_group`` (and whose
    imitation loss can weight the Hand dimensions, ``WeightedDistillation``)."""

    def __init__(self, student, teacher, storage, aux_weight: float = 0.1, aux_group: str = "privileged",
                 aux_binary: list[bool] | None = None, learning_rate: float = 1e-3, optimizer: str = "adam",
                 device: str = "cpu", **kwargs):
        super().__init__(student, teacher, storage, learning_rate=learning_rate, optimizer=optimizer, device=device,
                         **kwargs)
        if aux_binary is None:
            raise ValueError("aux_binary: one bool per column of the reconstructed group")
        self.aux_weight = float(aux_weight)
        self.aux_group = aux_group
        self.aux_binary = torch.tensor(list(aux_binary), dtype=torch.bool, device=self.device)
        self.aux_head = nn.Linear(self._raw_student._get_latent_dim(), len(aux_binary)).to(self.device)
        # One optimizer over the Student and the head.
        self.optimizer = resolve_optimizer(optimizer)(self._trained_parameters(), lr=learning_rate)  # type: ignore

    def _trained_parameters(self):
        return list(self.student.parameters()) + list(self.aux_head.parameters())

    def _student_forward(self, obs):
        """The Student's deterministic output (as its ``forward``) and the latent it is computed from."""
        latent = self.student.get_latent(obs)
        output = self.student.mlp(latent)
        if self.student.distribution is not None:
            output = self.student.distribution.deterministic_output(output)
        return output, latent

    def update(self) -> dict[str, float]:
        """Distillation's update with the reconstruction term (truncated BPTT over ``gradient_length`` steps)."""
        self.num_updates += 1
        mean_behavior_loss = mean_aux_loss = 0.0
        loss = 0
        cnt = 0
        for _ in range(self.num_learning_epochs):
            self.student.reset(hidden_state=self.last_hidden_states[0])
            self.teacher.reset(hidden_state=self.last_hidden_states[1])
            self.student.detach_hidden_state()
            for batch in self.storage.generator():
                actions, latent = self._student_forward(batch.observations)
                behavior_loss = self.loss_fn(actions, batch.privileged_actions)
                aux_loss = reconstruction_loss(self.aux_head(latent), batch.observations[self.aux_group].float(),
                                               self.aux_binary)
                loss = loss + behavior_loss + self.aux_weight * aux_loss
                mean_behavior_loss += behavior_loss.item()
                mean_aux_loss += aux_loss.item()
                cnt += 1
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self._trained_parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.student.detach_hidden_state()
                    loss = 0
                self.student.reset(batch.dones.view(-1))
                self.teacher.reset(batch.dones.view(-1))
                self.student.detach_hidden_state(batch.dones.view(-1))
        self.storage.clear()
        self.last_hidden_states = (self.student.get_hidden_state(), self.teacher.get_hidden_state())
        self.student.detach_hidden_state()
        return {"behavior": mean_behavior_loss / cnt, "aux": mean_aux_loss / cnt, **self._imitation_parts()}

    def save(self) -> dict:
        saved = super().save()
        saved["aux_head_state_dict"] = self.aux_head.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        # The head travels with the Student (a Teacher-only load from a PPO checkpoint has none).
        if "student_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("student")):
            if "aux_head_state_dict" in loaded_dict:
                self.aux_head.load_state_dict(loaded_dict["aux_head_state_dict"], strict=strict)
            elif strict:
                raise KeyError("checkpoint without aux_head_state_dict (trained without --aux-weight?)")
        return load_iteration

    def train_mode(self) -> None:
        super().train_mode()
        self.aux_head.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.aux_head.eval()

    def broadcast_parameters(self) -> None:
        super().broadcast_parameters()
        state = [self.aux_head.state_dict()]
        torch.distributed.broadcast_object_list(state, src=0)
        self.aux_head.load_state_dict(state[0])

    def reduce_parameters(self) -> None:
        """Average the Student's and the head's gradients over the GPUs."""
        parameters = [p for p in self._trained_parameters() if p.grad is not None]
        grads = torch.cat([p.grad.view(-1) for p in parameters])
        torch.distributed.all_reduce(grads, op=torch.distributed.ReduceOp.SUM)
        grads /= self.gpu_world_size
        offset = 0
        for p in parameters:
            p.grad.data.copy_(grads[offset:offset + p.numel()].view_as(p.grad.data))
            offset += p.numel()
