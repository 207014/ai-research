"""Install a factorised output head into the one checkpoint (rank chosen by spectrum)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.checkpoint import save_ckpt
from brain3.factorized_head import FactorizedHead


from brain3.hashing import sha256_file as _sha


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(item) for item in value)
    return value


def migrate(checkpoint: Path, rank: int, *, backup: Path | None = None) -> dict:
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False,
                       mmap=True)
    config = dict(state["config"])
    if int(config.get("lm_head_rank", 0)) > 0:
        raise RuntimeError("checkpoint already carries a factorised head")
    model_state = dict(state["model"])
    dense_weight = model_state.pop("lm_head.weight").to("cuda" if torch.cuda.is_available() else "cpu")
    dense_bias = model_state.pop("lm_head.bias", None)
    dense_bias = None if dense_bias is None else dense_bias.to(dense_weight.device)
    # Build the factor directly (avoids allocating a 2GB dense Linear twice).
    vocab, dim = dense_weight.shape
    if not 0 < rank <= min(vocab, dim):
        raise ValueError("rank out of range")
    u, s, vh = torch.linalg.svd(dense_weight.float(), full_matrices=False)
    down = vh[:rank, :].contiguous()
    up = (u[:, :rank] * s[:rank].unsqueeze(0)).contiguous()
    del u, vh
    dense_bias = None if dense_bias is None else dense_bias.detach().cpu().clone()
    model_state["lm_head.down.weight"] = down.cpu()
    model_state["lm_head.up.weight"] = up.cpu()
    if dense_bias is not None:
        model_state["lm_head.up.bias"] = dense_bias

    config["lm_head_rank"] = int(rank)
    cfg = BlockLMConfig(**config)
    with torch.device("meta"):
        model = Brain3BlockLM(cfg)
    model.load_state_dict(model_state, strict=True, assign=True)
    for name, buffer in list(model.named_buffers()):
        if buffer.is_meta:
            module = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            module._buffers[name.rsplit(".", 1)[-1]] = torch.zeros(
                buffer.shape, dtype=buffer.dtype)
    model.load_state_dict(model_state, strict=True, assign=True)
    with torch.no_grad():
        probe = torch.randn(4, model.config.dim)
        dense_cpu = dense_weight.detach().cpu().float()
        bias_cpu = None if dense_bias is None else dense_bias.detach().cpu().float()
        original = probe @ dense_cpu.T + (0 if bias_cpu is None else bias_cpu)
        approx = model.lm_head(probe).float()
    error = float((approx - original).norm() / original.norm().clamp_min(1e-12))

    buffer_names = {name for name, _ in model.named_buffers()}
    old_names = [name for name in state["model"] if name not in buffer_names]
    new_names = [name for name in model.state_dict() if name not in buffer_names]
    new_index = {name: index for index, name in enumerate(new_names)}
    optimizer = dict(state.get("optimizer") or {})
    old_state = optimizer.get("state") or {}
    remapped = {}
    dropped = 0
    for index, value in old_state.items():
        name = old_names[int(index)]
        if name not in new_index:
            dropped += 1
            continue
        remapped[new_index[name]] = _cpu(value)
    group = list(optimizer.get("param_groups") or [{}])[0]
    group = {key: value for key, value in group.items() if key != "params"}
    new_optimizer = {"state": remapped,
                     "param_groups": [{**group, "params": list(range(len(new_names)))}]}

    receipt = {
        "schema": "brain3-factorized-head-migration/v1",
        "source": str(checkpoint), "rank": int(rank),
        "reconstruction_relative_error": error,
        "dropped_optimizer_entries": dropped,
        "parameter_count_before": len(old_names),
        "parameter_count_after": len(new_names),
        "parent_sha256": _sha(checkpoint),
    }
    if backup is not None and not backup.exists():
        shutil.copy2(checkpoint, backup)
    temp = checkpoint.with_suffix(checkpoint.suffix + ".migrating")
    new_state = {key: value for key, value in state.items()
                 if key not in ("model", "optimizer", "config")}
    new_state["model"] = _cpu(model.state_dict())
    new_state["optimizer"] = _cpu(new_optimizer)
    new_state["config"] = asdict(cfg)
    save_ckpt(new_state, str(temp), stream_tensors=True)
    os.replace(temp, checkpoint)
    receipt["destination_sha256"] = _sha(checkpoint)
    receipt["migrated_unix"] = time.time()
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--backup", default=None)
    parser.add_argument("--receipt", default=None)
    args = parser.parse_args()
    kwargs = {}
    result = migrate(Path(args.checkpoint), args.rank,
                     backup=Path(args.backup) if args.backup else None)
    if args.receipt:
        Path(args.receipt).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
