"""Replay consolidation and abstraction birth inside the one F.

The plastic neuron population is born silent and stays silent until verified
experience says it should speak.  This module is that voice:

* verified reasoning blocks enter a bounded replay buffer;
* a consolidation session replays them **with retrieval switched off**, so the
  only way to answer is to use what the plastic neurons encode rather than the
  external evidence bank;
* only the plastic neurons receive gradient; the inherited F is untouched;
* the session reports replay accuracy with and without retrieval, which is the
  takeover criterion: after birth the abstracted neurons must carry the decision
  when the external evidence is withdrawn.

There is no separate model, no second checkpoint and no runtime switch: the
population trained here is the same population that later participates in every
normal cognitive step.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ReplayBlock:
    """One verified reasoning block, exactly the shape binding produced."""

    tokens: torch.Tensor                  # [rows, T] int64
    anchor: int
    candidate_ids: tuple[tuple[int, ...], ...]
    gold_index: tuple[int, ...]

    def to(self, device: torch.device | str) -> "ReplayBlock":
        return ReplayBlock(
            tokens=self.tokens.to(device),
            anchor=int(self.anchor),
            candidate_ids=self.candidate_ids,
            gold_index=self.gold_index,
        )

    def __len__(self) -> int:
        return int(self.tokens.shape[0])


class ReplayBuffer:
    """Bounded, deterministic store of verified blocks."""

    def __init__(self, capacity: int = 512) -> None:
        if capacity <= 0:
            raise ValueError("replay capacity must be positive")
        self.capacity = int(capacity)
        self._blocks: list[ReplayBlock] = []

    def __len__(self) -> int:
        return len(self._blocks)

    def add(self, block: ReplayBlock) -> None:
        if len(self._blocks) >= self.capacity:
            self._blocks.pop(0)
        self._blocks.append(ReplayBlock(
            tokens=block.tokens.detach().cpu().clone(),
            anchor=int(block.anchor),
            candidate_ids=tuple(tuple(int(token) for token in row)
                                for row in block.candidate_ids),
            gold_index=tuple(int(value) for value in block.gold_index),
        ))

    def sample(self, seed: int) -> ReplayBlock:
        if not self._blocks:
            raise RuntimeError("replay buffer is empty")
        generator = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF)
        index = int(torch.randint(0, len(self._blocks), (1,), generator=generator))
        return self._blocks[index]


def _model_device(model) -> torch.device:
    return next(model.parameters()).device


def _candidate_logits(model, block: ReplayBlock, *, ticks: int, retrieval_mode: str):
    output = model.reasoning_logits(
        block.tokens, anchors=[block.anchor], ticks=int(ticks),
        retrieval_mode=retrieval_mode, collect_depths=False)
    logits = output["logits"][:, 0, :]
    device = logits.device
    losses = []
    correct = 0
    for row, ids in enumerate(block.candidate_ids):
        index = torch.tensor(ids, device=device)
        row_log_probs = torch.log_softmax(logits[row].index_select(0, index), dim=-1)
        target = int(block.gold_index[row])
        losses.append(-row_log_probs[target])
        correct += int(int(row_log_probs.argmax().item()) == target)
    loss = torch.stack(losses).mean()
    return loss, correct / max(1, len(block))


@torch.no_grad()
def replay_accuracy(model, replay: ReplayBuffer, *, ticks: int = 2,
                    retrieval_modes: Iterable[str] = ("off", "full"),
                    seed: int = 0) -> dict[str, float]:
    model.eval()
    device = _model_device(model)
    out: dict[str, float] = {}
    for mode in retrieval_modes:
        block = replay.sample(seed).to(device)
        _, accuracy = _candidate_logits(model, block, ticks=ticks, retrieval_mode=mode)
        out[f"replay_accuracy_{mode}"] = float(accuracy)
    return out


def abstraction_birth(
    model,
    replay: ReplayBuffer,
    *,
    steps: int = 300,
    lr: float = 1e-3,
    birth_neurons: int = 256,
    ticks: int = 2,
    seed: int = 0,
    log_every: int = 0,
) -> dict[str, float | int]:
    """Train the plastic population on replay with external retrieval withdrawn."""
    if steps <= 0:
        raise ValueError("birth steps must be positive")
    if len(replay) == 0:
        raise RuntimeError("abstraction birth requires verified replay")
    device = _model_device(model)
    # Every birth adds capacity; the population is never "re-used" as if no new
    # neurons were born.  The newborn neurons are silent until trained below.
    born = model.grow_plastic(int(birth_neurons))
    probes = [replay.sample(seed + 90_001 + index) for index in range(2)]

    def probe_metrics(gate: float) -> dict[str, float]:
        model.plastic.set_takeover_gate(gate)
        model.eval()
        values = {"off": [], "full": []}
        with torch.no_grad():
            for episode in probes:
                moved = episode.to(device)
                for mode in ("off", "full"):
                    _, accuracy = _candidate_logits(
                        model, moved, ticks=int(ticks), retrieval_mode=mode)
                    values[mode].append(float(accuracy))
        model.train()
        return {f"probe_accuracy_{mode}": sum(items) / len(items)
                for mode, items in values.items()}

    probe_baseline = probe_metrics(0.0)
    # Open the gate so the birth session can shape the neurons; the gate is
    # re-earned afterwards by evidence, never assumed.
    model.plastic.set_takeover_gate(1.0)
    params = [tensor for tensor in model.plastic.parameters() if tensor.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(lr), betas=(0.9, 0.999),
                                  weight_decay=0.01)
    model.train()
    trace = []
    for step in range(1, steps + 1):
        block = replay.sample(seed + step).to(device)
        loss, accuracy = _candidate_logits(
            model, block, ticks=int(ticks), retrieval_mode="off")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if log_every and step % log_every == 0:
            trace.append({"step": step, "loss": float(loss.detach()),
                          "accuracy_off": float(accuracy)})
    metrics = replay_accuracy(model, replay, ticks=ticks, seed=seed + steps)
    probe_open = probe_metrics(1.0)
    probe_closed = probe_metrics(0.0)
    keep = (probe_open["probe_accuracy_full"]
            >= probe_closed["probe_accuracy_full"] - 0.01)
    model.plastic.set_takeover_gate(1.0 if keep else 0.0)
    result: dict[str, float | int] = {
        "birth_neurons": int(birth_neurons),
        "newborn_neurons": int(born),
        "steps": int(steps),
        "plastic_active": int(model.plastic.active.item()),
        "plastic_out_norm": float(model.plastic.out.detach().norm()),
        **metrics,
        **probe_baseline,
        **{key.replace("probe_accuracy_", "probe_after_"): value
           for key, value in probe_open.items()},
        "probe_parked_full": probe_closed["probe_accuracy_full"],
        "takeover_gate": float(model.plastic.takeover_gate.item()),
    }
    if trace:
        result["last_loss"] = trace[-1]["loss"]
    return result
