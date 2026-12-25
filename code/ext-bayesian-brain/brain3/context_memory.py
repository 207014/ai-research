from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ContextMemoryBank:
    """Per-example K/V bank built from the current causal token sequence."""

    keys: torch.Tensor
    values: torch.Tensor


@dataclass
class ContextMemoryRead:
    value: torch.Tensor
    attention: torch.Tensor
    max_confidence: torch.Tensor


class DynamicContextMemory(nn.Module):
    """Dynamic memory over the current input sequence.

    Unlike ``TemporalAssociativeMemory``, this module owns no persistent memory
    slots.  Every forward builds a fresh, per-example bank from causal token
    states.  The final/current token is excluded so the query can only retrieve
    information from its past.  Each internal thought tick may issue a new query
    against the same bank: retrieve -> think -> retrieve.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in (self.key, self.value, self.output):
            nn.init.xavier_uniform_(layer.weight)

    def build(self, sequence_states: torch.Tensor) -> ContextMemoryBank:
        """Build a bank from all states before the final/current position."""
        if sequence_states.ndim != 3 or sequence_states.shape[-1] != self.dim:
            raise ValueError("sequence_states must have shape [batch, time, dim]")
        if sequence_states.shape[1] <= 0:
            raise ValueError("sequence_states time dimension must be positive")
        earlier = sequence_states[:, :-1]
        return ContextMemoryBank(keys=self.key(earlier), values=self.value(earlier))

    def build_prefix(self, sequence_states: torch.Tensor,
                     anchor_t: int) -> ContextMemoryBank:
        """Causal prefix bank: only states in [0, anchor_t] are visible.

        This is the block-LM-safe version of ``build``.  The old ``build``
        (``sequence_states[:, :-1]``) shares ONE bank with every position, so
        position 100 can retrieve position 2000's state --- a future leak.
        For anchor position ``anchor_t`` the bank must contain only states
        ``<= anchor_t`` (next-token LM at t predicts t+1 and may look at t).
        """
        if sequence_states.ndim != 3 or sequence_states.shape[-1] != self.dim:
            raise ValueError("sequence_states must have shape [batch, time, dim]")
        if anchor_t < 0 or anchor_t >= sequence_states.shape[1]:
            raise ValueError(f"anchor_t={anchor_t} out of range "
                             f"[0, {sequence_states.shape[1]})")
        prefix = sequence_states[:, : anchor_t + 1]
        return ContextMemoryBank(keys=self.key(prefix), values=self.value(prefix))

    def retrieve(self, query: torch.Tensor, bank: ContextMemoryBank) -> ContextMemoryRead:
        if query.ndim != 2 or query.shape[-1] != self.dim:
            raise ValueError("query must have shape [batch, dim]")
        expected_prefix = (query.shape[0],)
        if bank.keys.ndim != 3 or bank.values.ndim != 3:
            raise ValueError("context bank tensors must have shape [batch, memory, dim]")
        if bank.keys.shape != bank.values.shape:
            raise ValueError("context bank keys/values must match")
        if bank.keys.shape[0] != expected_prefix[0] or bank.keys.shape[-1] != self.dim:
            raise ValueError("context bank batch/dim does not match query")

        memory_count = bank.keys.shape[1]
        if memory_count == 0:
            zero = torch.zeros_like(query)
            return ContextMemoryRead(
                value=zero,
                attention=query.new_zeros((query.shape[0], 0)),
                max_confidence=query.new_zeros(query.shape[0]),
            )

        scores = torch.matmul(query.unsqueeze(1), bank.keys.transpose(1, 2)).squeeze(1)
        scores = scores * self.scale
        attention = torch.softmax(scores, dim=-1)
        value = torch.matmul(attention.unsqueeze(1), bank.values).squeeze(1)
        value = self.output(value)
        return ContextMemoryRead(
            value=value,
            attention=attention,
            max_confidence=attention.max(dim=-1).values,
        )
