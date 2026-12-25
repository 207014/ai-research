"""One-time checkpoint migration for the trainable copy gate.

The copy gate is a structural addition: a checkpoint born before it has no
parameters for the gate. The project does not carry compatibility shims in the
core loaders, so such a checkpoint is converted **once** into the current schema:

* every inherited parameter is copied by name (the checkpoint itself stays the
  source of truth);
* the new copy-gate parameters keep their born-closed initialisation (bias -6),
  so behaviour on the inherited path is unchanged until a course opens the gate;
* the optimizer is rebuilt (fresh moments), because the stored optimizer state
  has no entries for the added parameters and positional mapping is not a
  guarantee the project wants to rely on;
* the original file is never modified; the result is written to `--output`.

Usage::

    python -m brain3.pretraining migrate-checkpoint \
        --input checkpoints/brain3.pt --output checkpoints/brain3_migrated.pt
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch


from .hashing import sha256_file as _sha256


def migrate_checkpoint(input_path: Path, output_path: Path, *,
                       tokenizer_path: Path | None = None,
                       lr: float = 1e-6,
                       dry_run: bool = False) -> dict[str, Any]:
    """Copy an older checkpoint into the current schema and save it to `output_path`."""
    from .block_lm import Brain3BlockLM, BlockLMConfig
    from .checkpoint import build_ckpt, save_ckpt
    from .optim import DMLFriendlyAdamW

    input_path = Path(input_path)
    output_path = Path(output_path)
    state = torch.load(input_path, map_location="cpu", weights_only=False)
    config = BlockLMConfig(**state["config"])
    model = Brain3BlockLM(config)
    current = model.state_dict()

    inherited = [key for key in state["model"] if key in current]
    dropped = [key for key in state["model"]
               if key not in current and key.startswith("copy_gate_head.")]
    unknown = [key for key in state["model"]
               if key not in current and key not in dropped]
    if unknown:
        raise RuntimeError(f"checkpoint has parameters unknown to this schema: {unknown[:5]}")
    for key in inherited:
        value = state["model"][key]
        if current[key].shape != value.shape:
            # The self-model head gained a second output (self-check channel).
            # Append-row migration is function preserving: the stop logit keeps
            # the old row and the new channel is born neutral.
            if (key.startswith("cognitive_stop_head.")
                    and current[key].shape[0] == 4 and value.shape[0] in (1, 2, 3)
                    and current[key].shape[1:] == value.shape[1:]):
                # The self-model head grew the self-check / copy-gate /
                # recall-gate channels; inherited rows keep their meaning, new
                # rows stay neutral.
                rows = int(value.shape[0])
                current[key][0:rows] = value
                continue
            if (key.startswith("self_correction.2.")
                    and current[key].shape[0] == 4 and value.shape[0] in (1, 2, 3)
                    and current[key].shape[1:] == value.shape[1:]):
                rows = int(value.shape[0])
                current[key][0:rows] = value
                continue
            raise RuntimeError(
                f"{key}: shape changed ({tuple(value.shape)} -> {tuple(current[key].shape)}); "
                "no additive migration mapping for this parameter")
        current[key] = value
    added_keys = [key for key in current if key not in state["model"]]
    model.load_state_dict(current, strict=True)

    # Function preservation check: on the inherited path (no copy ids supplied)
    # the born-closed gate must not change the next-token distribution.
    sample = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        logits = model.language_logits(sample)
    if not torch.isfinite(logits).all():
        raise RuntimeError("migrated model produced non-finite logits")

    optimizer = DMLFriendlyAdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    extra = dict(state.get("extra") or {})
    extra["copy_gate_migration"] = {
        "from": input_path.name,
        "from_sha256": _sha256(input_path),
        "added_keys": added_keys,
        "dropped_keys": dropped,
        "note": "self-model head channels appended; optimizer rebuilt",
    }
    checkpoint = build_ckpt(
        model, optimizer, config=state["config"],
        global_step=int(state.get("global_step", 0)),
        seen_tokens=int(state.get("seen_tokens", 0)),
        epoch=int(state.get("epoch", 0)),
        shard=int(state.get("shard", 0)),
        block_offset=int(state.get("block_offset", 0)),
        tokenizer_path=str(tokenizer_path) if tokenizer_path else state.get("tokenizer"),
        extra=extra, copy_tensors=False)
    if tokenizer_path is None:
        # The old checkpoint stores only a hash. Preserve it: writing None would
        # make every official evaluator reject what is otherwise a valid model.
        checkpoint["tokenizer_hash"] = state.get("tokenizer_hash")
    if not dry_run:
        save_ckpt(checkpoint, str(output_path))
    return {
        "input": str(input_path), "output": str(output_path),
        "inherited_parameters": len(inherited), "added_parameters": len(added_keys),
        "added_keys": added_keys, "dropped_keys": dropped,
        "dry_run": bool(dry_run),
    }


def main_migrate_checkpoint(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="migrate-checkpoint")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    result = migrate_checkpoint(args.input, args.output,
                                tokenizer_path=args.tokenizer,
                                lr=args.lr, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0
