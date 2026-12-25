"""Active-checkpoint probe for the born-silent neuron bank.

Loads the unique checkpoint, enables only the local predictive pathway while
keeping the output gate at zero, runs a fixed short token stream, and reports
its local prediction error. It does not save a checkpoint or mutate Memory;
it writes one observation JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(r"D:\贝叶斯大脑")


def main() -> int:
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig

    state = torch.load(ROOT / "checkpoints" / "brain3.pt",
                       map_location="cpu", weights_only=False, mmap=True)
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"], strict=True)
    del state
    model.train()
    model.set_neuron_learning(True)
    model.set_neuron_gate(0.0)

    torch.manual_seed(20261028)
    vocab = int(model.config.vocab_size)
    tokens = torch.randint(1, vocab, (1, 8))
    thought = model.begin_thought(tokens)
    errors = []
    with torch.no_grad():
        for _ in range(40):
            step = model.cognitive_step(thought)
            errors.append(float(model.neuron_computer.last_error))
            if not torch.isfinite(thought.state).all():
                raise RuntimeError("non-finite thought state")
    report = {
        "schema": "brain3-neuron-bank-probe/1",
        "bank_gate": float(model.neuron_computer.gate),
        "bank_learning": bool(model.neuron_computer.learning),
        "bank_cells": int(model.neuron_computer.n_cells),
        "bank_state_dim": int(model.neuron_computer.state_dim),
        "steps": len(errors),
        "first_error": round(errors[0], 6),
        "last_error": round(errors[-1], 6),
        "min_error": round(min(errors), 6),
        "state_norm": round(float(thought.state.norm()), 6),
        "note": "Gate is zero, so the bank branch is skipped; this probe only exercises the local predictive update. It writes this observation JSON but does not save the checkpoint or write Memory. Local prediction error is not required to be monotonic.",
    }
    out = ROOT / "observations" / "neuron_computer_probe.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
