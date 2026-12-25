"""One-time migration of the single checkpoint into the plastic-neuron structure.

The plastic population and the decision head are now unconditional parts of
:class:`Brain3BlockLM`.  Old checkpoints predate them, so training cannot resume
until the one checkpoint carries the appended parameters.  This module performs
exactly that migration, once:

* every inherited tensor is copied byte-for-byte;
* the appended tensors are born silent (zero efferent synapses, zero head);
* Adam moments for inherited parameters are carried unchanged, the new
  parameters start with no moment history;
* position fields, RNG state, tokenizer hash and every other top-level field are
  copied unchanged;
* the parent checkpoint is kept as a sibling backup and a receipt records the
  structural checks.

There is no flag that keeps the old architecture alive: after this migration the
one checkpoint IS the plastic model.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .block_lm import BlockLMConfig, Brain3BlockLM
from .checkpoint import save_ckpt
from .optim import DMLFriendlyAdamW

SCHEMA = "brain3-plastic-birth-migration/v1"
NEW_PREFIXES = ("cognitive_stop_head.", "plastic.")
DEFAULT_CAPACITY = 2048


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_new(name: str) -> bool:
    return name.startswith(NEW_PREFIXES)


def _to_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def migrate_pre_plastic_checkpoint(
    checkpoint: str | Path,
    *,
    destination: str | Path | None = None,
    backup: str | Path | None = None,
    seed: int = 0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Migrate one checkpoint in place (or to ``destination``) and return a receipt."""
    source = Path(checkpoint)
    target = Path(destination) if destination is not None else source
    backup_path = Path(backup) if backup is not None else source.with_name(
        source.stem + ".pre_plastic" + source.suffix)
    if not source.is_file():
        raise FileNotFoundError(source)

    state = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    parent_model = dict(state["model"])
    if any(_is_new(name) for name in parent_model):
        raise RuntimeError("checkpoint already contains plastic parameters")
    parent_config = dict(state["config"])
    parent_config.pop("cognitive_stop_head", None)
    parent_config.setdefault("plastic_newborn_max", DEFAULT_CAPACITY)
    config = BlockLMConfig(**parent_config)

    torch.manual_seed(int(seed))
    child = Brain3BlockLM(config)
    child_state = child.state_dict()
    missing = [name for name in child_state if name not in parent_model]
    unexpected = [name for name in parent_model if name not in child_state]
    if unexpected:
        raise RuntimeError(f"checkpoint carries unknown tensors: {unexpected[:4]}")
    if not missing or any(
            not _is_new(name) and not name.startswith("neuron_computer.")
            for name in missing):
        raise RuntimeError(f"unexpected parameter gap: {missing[:4]}")

    child.load_state_dict({name: value for name, value in parent_model.items()},
                          strict=False)
    silent = {
        "plastic.out_max_abs": float(child.plastic.out.abs().max()),
        "plastic.out_bias_max_abs": float(child.plastic.out_bias.abs().max()),
        "plastic_active": int(child.plastic.active.item()),
        "stop_head_weight_max_abs": float(child.cognitive_stop_head.weight.abs().max()),
        "stop_head_bias_max_abs": float(child.cognitive_stop_head.bias.abs().max()),
    }
    if any(value != 0 for value in silent.values()):
        raise RuntimeError(f"appended tensors are not born silent: {silent}")
    inherited_mismatch = [name for name in parent_model
                          if not torch.equal(parent_model[name], child_state[name])]
    if inherited_mismatch:
        raise RuntimeError(f"inherited tensors changed: {inherited_mismatch[:4]}")

    # ---- optimizer: carry moments for inherited parameters only -------------
    parent_opt_state = state.get("optimizer") or {}
    parent_groups = parent_opt_state.get("param_groups") or []
    if len(parent_groups) != 1:
        raise RuntimeError("migration requires one optimizer parameter group")
    group = parent_groups[0]
    child_optimizer = DMLFriendlyAdamW(
        child.parameters(),
        lr=float(group.get("lr", 1e-6)),
        betas=tuple(group.get("betas", (0.9, 0.999))),
        eps=float(group.get("eps", 1e-8)),
        weight_decay=float(group.get("weight_decay", 0.0)),
    )
    for key, value in group.items():
        if key != "params":
            child_optimizer.param_groups[0][key] = value

    buffer_names = {name for name, _ in child.named_buffers()}
    parent_param_names = [name for name in parent_model if name not in buffer_names]
    child_named = dict(child.named_parameters())
    copied = 0
    for index, parent_name in enumerate(parent_param_names):
        parent_state = (parent_opt_state.get("state") or {}).get(index)
        if not parent_state:
            continue
        child_param = child_named[parent_name]
        child_optimizer.state[child_param] = {
            key: _to_cpu(value) for key, value in parent_state.items()
        }
        copied += 1

    receipt = {
        "schema": SCHEMA,
        "source": str(source),
        "destination": str(target),
        "backup": str(backup_path),
        "global_step": int(state.get("global_step", 0)),
        "seen_tokens": int(state.get("seen_tokens", 0)),
        "config": {
            "dim": int(config.dim),
            "vocab_size": int(config.vocab_size),
            "plastic_newborn_max": int(config.plastic_newborn_max),
        },
        "appended_parameters": missing,
        "inherited_parameters": len(parent_param_names),
        "optimizer_states_copied": copied,
        "born_silent": silent,
        "parent_sha256": sha256_file(source),
        "migrated_unix": time.time(),
    }
    if not dry_run:
        if backup_path != source and not backup_path.exists():
            shutil.copy2(source, backup_path)
        temp = target.with_suffix(target.suffix + ".migrating")
        new_state = {
            key: value for key, value in state.items()
            if key not in ("model", "optimizer", "config")
        }
        new_state["model"] = _to_cpu(child_state)
        new_state["optimizer"] = _to_cpu(child_optimizer.state_dict())
        new_state["config"] = asdict(config)
        save_ckpt(new_state, str(temp), stream_tensors=True)
        os.replace(temp, target)
        receipt["destination_sha256"] = sha256_file(target)
    return receipt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--destination", default=None)
    parser.add_argument("--backup", default=None)
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = migrate_checkpoint(
        args.checkpoint,
        destination=args.destination,
        backup=None if args.no_backup else args.backup,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
