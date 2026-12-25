"""Read identity and progress for the one current Brain3 checkpoint."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .learning_stages import validate_checkpoint_contract

CHECKPOINT_NAME = "brain3.pt"


def current_model_info(root=None) -> dict:
    home = Path(root).resolve() if root else Path(__file__).resolve().parents[1]
    checkpoint = home / "checkpoints" / CHECKPOINT_NAME
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    cp = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    stage = validate_checkpoint_contract(cp.get("extra"))
    info = {
        "checkpoint": str(checkpoint),
        "model_class": "brain3.block_lm.Brain3BlockLM",
        "runtime_class": "brain3.continuous.Brain3Runtime",
        "dim": int(cp["config"]["dim"]),
        "parameters": sum(t.numel() for t in cp["model"].values()),
        "global_step": int(cp["global_step"]),
        "seen_tokens": int(cp["seen_tokens"]),
        "growth_gate": float(cp["config"].get("growth_gate", 1.0)),
        "learning_stage": stage.value,
        "tokenizer": str(home / "tools" / "tokenizer_128k.json"),
        "entry": "brain3.load_current()",
    }
    progress = (cp.get("extra") or {}).get("clean_pretraining")
    if progress:
        info["training"] = {
            "status": progress.get("status"),
            "cursor": int(progress.get("cursor", 0)),
            "language_blocks": int(progress.get("language_blocks", 0)),
            "selected_lr": progress.get("selected_lr"),
            "last_validation": progress.get("last_validation"),
        }
    return info


__all__ = ["CHECKPOINT_NAME", "current_model_info"]
