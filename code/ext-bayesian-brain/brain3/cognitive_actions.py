"""Verifier-grounded supervision for selective cognitive actions.

This module does not define a second policy network.  The retrieval query already
inside :class:`Brain3BlockLM` is the action policy: each cognitive tick scores the
causally available memory/evidence bank.  ``cognitive_step`` can expose those
scores and, during training, can be teacher-forced onto the verifier-approved
item.  The helpers below turn those verifier labels into loss without adding a
second model or changing ThoughtState semantics.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CognitiveActionLoss:
    """Decomposed verifier credit for one or more cognitive ticks."""

    total: torch.Tensor
    retrieval: torch.Tensor
    stop: torch.Tensor
    supervised_retrievals: int
    supervised_stops: int


def _zero(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def verifier_action_loss(
    action_logits: torch.Tensor,
    memory_index: torch.Tensor,
    *,
    stop_logit: torch.Tensor | None = None,
    stop_target: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    retrieval_weight: float = 1.0,
    stop_weight: float = 1.0,
) -> CognitiveActionLoss:
    """Train one shared F to choose evidence and, optionally, stop.

    ``action_logits`` has shape ``[..., memory]`` and must be the live logits
    emitted by ``Brain3BlockLM.cognitive_step(return_action_logits=True)``.
    ``memory_index`` is the verifier-approved evidence item for the same leading
    dimensions.  ``valid_mask`` can suppress ticks where the verifier cannot
    define a unique correct read; such ticks contribute exactly zero gradient.

    Stop supervision is deliberately separate from evidence selection.  A stop
    label means "the verifier says the evidence chain is sufficient now", not
    "the state happened to move only a little".  This matches the action-tick
    experiments while keeping the old progress-based stopper available as a
    legacy/default runtime path.
    """
    if action_logits.ndim < 2:
        raise ValueError("action_logits must have shape [..., memory]")
    if action_logits.shape[-1] <= 0:
        raise ValueError("action_logits memory dimension must be positive")
    target_shape = action_logits.shape[:-1]
    memory_index = memory_index.to(device=action_logits.device, dtype=torch.long)
    if tuple(memory_index.shape) != tuple(target_shape):
        raise ValueError("memory_index must match action_logits leading dimensions")
    if ((memory_index < 0) | (memory_index >= action_logits.shape[-1])).any():
        raise ValueError("memory_index is outside action_logits memory dimension")
    if retrieval_weight < 0.0 or stop_weight < 0.0:
        raise ValueError("action-loss weights must be nonnegative")

    if valid_mask is None:
        valid = torch.ones(target_shape, dtype=torch.bool, device=action_logits.device)
    else:
        valid = valid_mask.to(device=action_logits.device, dtype=torch.bool)
        if tuple(valid.shape) != tuple(target_shape):
            raise ValueError("valid_mask must match action_logits leading dimensions")

    flat_valid = valid.reshape(-1)
    if bool(flat_valid.any()):
        retrieval = F.cross_entropy(
            action_logits.reshape(-1, action_logits.shape[-1])[flat_valid],
            memory_index.reshape(-1)[flat_valid],
        )
        supervised_retrievals = int(flat_valid.sum().item())
    else:
        retrieval = _zero(action_logits)
        supervised_retrievals = 0

    if (stop_logit is None) != (stop_target is None):
        raise ValueError("stop_logit and stop_target must be supplied together")
    if stop_logit is None:
        stop = _zero(action_logits)
        supervised_stops = 0
    else:
        if tuple(stop_logit.shape) != tuple(target_shape):
            raise ValueError("stop_logit must match action_logits leading dimensions")
        target = stop_target.to(device=stop_logit.device, dtype=stop_logit.dtype)
        if tuple(target.shape) != tuple(target_shape):
            raise ValueError("stop_target must match stop_logit")
        if bool(flat_valid.any()):
            stop = F.binary_cross_entropy_with_logits(
                stop_logit.reshape(-1)[flat_valid], target.reshape(-1)[flat_valid]
            )
            supervised_stops = int(flat_valid.sum().item())
        else:
            stop = _zero(stop_logit)
            supervised_stops = 0

    total = float(retrieval_weight) * retrieval + float(stop_weight) * stop
    return CognitiveActionLoss(
        total=total,
        retrieval=retrieval,
        stop=stop,
        supervised_retrievals=supervised_retrievals,
        supervised_stops=supervised_stops,
    )
