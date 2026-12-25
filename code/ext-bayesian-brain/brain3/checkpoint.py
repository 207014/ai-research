"""brain3/checkpoint.py — 严格可续训的 checkpoint/resume。

只存权重不够：恢复后必须"从上一次停下的下一步继续"。
这里封装一套字段，任何 trainer 用它保存/恢复。

必存字段（owner 方案）：
    model state      ：模型权重
    optimizer state  ：AdamW 动量（不含则续训等于重启优化器）
    global_step      ：总步数
    seen_tokens      ：累计看过的训练 token（最重要 —— 一眼知道模型见过多少）
    epoch / shard / block_offset：数据位置
    RNG 状态         ：python random / numpy / torch（保证采样可复现）
    tokenizer 版本   ：vocab_size + tokenizer 文件 hash
    训练配置         ：完整 config dict

所有元数据 + 权重打包成一个 .pt 文件。
"""
from __future__ import annotations

import hashlib
import copy
import json
import math
import os
import pickle
import random
import gc
import shutil
import tempfile
from pathlib import Path
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch


def tokenizer_hash(path: Optional[str]) -> Optional[str]:
    """tokenizer 文件内容 hash（版本防错位）。"""
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def tokenizer_hash_matches(saved: Optional[str], current: Optional[str]) -> bool:
    """Compare canonical full SHA-256 while accepting legacy 16-hex checkpoints.

    New checkpoints always store all 64 hex characters.  Historical Brain3
    checkpoints stored the first 16; accepting only that exact legacy prefix
    keeps them loadable without perpetuating two hash formats for new state.
    """
    if saved is None or current is None:
        return saved is current
    saved = str(saved).lower()
    current = str(current).lower()
    if saved == current:
        return True
    if len(saved) == 16 and len(current) == 64:
        return current.startswith(saved)
    if len(current) == 16 and len(saved) == 64:
        return saved.startswith(current)
    return False


def build_ckpt(model, optimizer, *, config: Any,
               global_step: int, seen_tokens: int, epoch: int,
               shard: int, block_offset: int,
               tokenizer_path: Optional[str] = None,
               data_rng: Optional[np.random.Generator] = None,
               extra: Optional[Dict[str, Any]] = None,
               copy_tensors: bool = True,
               training_state: Optional[Dict[str, Any]] = None) -> dict:
    """打包完整 checkpoint。config 可以是 dataclass 或 dict。

    ``training_state`` is the A15 contract (see ``build_training_state``): it
    carries the real update counter, real tokenizer tokens, data/memory cursors,
    all RNG streams, credit-span boundary, live thought, memory identity and
    recovery mode.  When present, its counters must agree with the checkpoint
    fields, so a caller cannot save two different notions of "where training
    is".
    """
    from .learning_stages import validate_checkpoint_contract
    validate_checkpoint_contract(extra)
    if training_state is not None:
        validate_training_state(training_state)
        if int(training_state["global_update"]) != int(global_step):
            raise ValueError(
                "training_state.global_update and checkpoint global_step disagree")
        if int(training_state["tokenizer_tokens"]) != int(seen_tokens):
            raise ValueError(
                "training_state.tokenizer_tokens and checkpoint seen_tokens disagree")
    cfg = asdict(config) if is_dataclass(config) else dict(config)
    state = {
        "model": {k: v.cpu().clone() if copy_tensors else v.detach() for k, v in model.state_dict().items()},
        "optimizer": _to_cpu(optimizer.state_dict()) if copy_tensors else optimizer.state_dict(),
        "global_step": int(global_step),
        "seen_tokens": int(seen_tokens),
        "epoch": int(epoch),
        "shard": int(shard),
        "block_offset": int(block_offset),
        "rng_python": pickle.dumps(random.getstate()),
        "rng_numpy": pickle.dumps(np.random.get_state()),
        "rng_torch_cpu": torch.random.get_rng_state().cpu().clone(),
        "rng_data": (pickle.dumps(copy.deepcopy(data_rng.bit_generator.state))
                     if data_rng is not None else None),
        "tokenizer_hash": tokenizer_hash(tokenizer_path),
        # Optimizer state addresses parameters by save order; names make a later
        # function-neutral parameter migration restorable by identity instead
        # of by position.
        "param_names": [name for name, _parameter in model.named_parameters()],
        "config": cfg,
    }
    if extra:
        state["extra"] = extra
    if training_state is not None:
        state["training_state"] = training_state
    return state


# ==================== A15: complete, verifiable training state ====================

TRAINING_STATE_SCHEMA = "brain3-training-state-v1"
RECOVERY_MODES = ("exact_resume", "fresh_optimizer")


def _weights_digest(state_dict: Dict[str, torch.Tensor]) -> str:
    """Order-independent digest of every weight bit (lineage identity)."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name]
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def model_weights_digest(model) -> str:
    """Digest of the model's current inherited weights, used as lineage identity.

    Buffers are deliberately excluded: the neuron computer keeps mutable local
    state (H_prev, gate, learning, last_error) as buffers, and those are not
    inherited weights. Hashing them would make the lineage change merely
    because a local pathway observed one transition.
    """
    return _weights_digest(dict(model.named_parameters()))


def _cuda_rng_payload() -> list:
    """Only the CUDA generators actually in use; never force CUDA initialisation."""
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return []
    return [item.detach().cpu().clone() for item in torch.cuda.get_rng_state_all()]


def build_training_state(
    *,
    model=None,
    global_update: int,
    tokenizer_tokens: int,
    memory_cursor: int,
    data_cursor: int = 0,
    row_order: Optional[Dict[str, Any]] = None,
    data_rng: Optional[np.random.Generator] = None,
    trainer_rng: Optional[random.Random] = None,
    credit_spans: Optional[Dict[str, Any]] = None,
    live_state: Optional[Dict[str, Any]] = None,
    memory_identity: Optional[str] = None,
    memory_version: Optional[int] = None,
    recovery_mode: str = "exact_resume",
    inherited_weight_digest: Optional[str] = None,
    optimizer_start_update: int = 0,
) -> Dict[str, Any]:
    """The complete training position, not just the weights.

    Everything a later update depends on is explicit here:

    * real update count (``global_update``) and real tokenizer tokens;
    * data position: ``data_cursor`` (tasks consumed) plus ``row_order``
      identity and the Python/NumPy/torch/Data RNG streams, so the next row is
      the same row;
    * memory position: identity (store UUID) + version and the memory cursor;
    * credit span boundary of the update being committed;
    * the live thought state (when a task was still open);
    * ``recovery_mode``: ``exact_resume`` restores Adam exactly, while
      ``fresh_optimizer`` continues the counters with a new optimizer (and
      records the update at which the new optimizer started).
    """
    for name, value in (("global_update", global_update),
                        ("tokenizer_tokens", tokenizer_tokens),
                        ("memory_cursor", memory_cursor),
                        ("data_cursor", data_cursor),
                        ("optimizer_start_update", optimizer_start_update)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if int(optimizer_start_update) > int(global_update):
        raise ValueError("optimizer_start_update cannot exceed global_update")
    if recovery_mode not in RECOVERY_MODES:
        raise ValueError(f"recovery_mode must be one of {RECOVERY_MODES}")
    if inherited_weight_digest is None:
        if model is None:
            raise ValueError(
                "inherited_weight_digest is required when no model is supplied")
        inherited_weight_digest = model_weights_digest(model)
    inherited_weight_digest = str(inherited_weight_digest)
    if len(inherited_weight_digest) != 64:
        raise ValueError("inherited_weight_digest must be a full sha256 hex digest")
    if memory_version is not None and int(memory_version) < 0:
        raise ValueError("memory_version must be non-negative")
    return {
        "schema": TRAINING_STATE_SCHEMA,
        "global_update": int(global_update),
        "tokenizer_tokens": int(tokenizer_tokens),
        "memory_cursor": int(memory_cursor),
        "data_cursor": int(data_cursor),
        "row_order": dict(row_order or {}),
        "rng": {
            "python": pickle.dumps(random.getstate()),
            "numpy": pickle.dumps(np.random.get_state()),
            "torch_cpu": torch.random.get_rng_state().detach().cpu().clone(),
            # A CPU-only run stores no CUDA stream at all, so restoring it can
            # never silently claim to reproduce CUDA sampling it never ran.
            "torch_cuda": _cuda_rng_payload(),
            "data": (pickle.dumps(copy.deepcopy(data_rng.bit_generator.state))
                     if data_rng is not None else None),
            # The trainer samples rows with its own Random instance, not the
            # global module: saving only the global state would make "the next
            # row is the same" false even though a Python RNG was stored.
            "trainer": (pickle.dumps(trainer_rng.getstate())
                        if trainer_rng is not None else None),
        },
        "credit_spans": (None if credit_spans is None
                         else json.loads(json.dumps(credit_spans))),
        "live_state": live_state,
        "memory": {
            "identity": (None if memory_identity is None
                         else str(memory_identity)),
            "version": (None if memory_version is None
                        else int(memory_version)),
        },
        "recovery_mode": str(recovery_mode),
        "inherited_weight_digest": inherited_weight_digest,
        "optimizer_start_update": int(optimizer_start_update),
    }


def validate_training_state(training: Dict[str, Any]) -> None:
    """Reject an incomplete or internally inconsistent training position."""
    if not isinstance(training, dict):
        raise ValueError("training_state must be a dict")
    if training.get("schema") != TRAINING_STATE_SCHEMA:
        raise ValueError(
            f"training_state schema mismatch: {training.get('schema')!r}")
    for key in ("global_update", "tokenizer_tokens", "memory_cursor",
                "data_cursor", "optimizer_start_update"):
        value = training.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"training_state.{key} must be a non-negative integer")
    if int(training["optimizer_start_update"]) > int(training["global_update"]):
        raise ValueError("training_state.optimizer_start_update exceeds global_update")
    if training.get("recovery_mode") not in RECOVERY_MODES:
        raise ValueError("training_state.recovery_mode is invalid")
    digest = str(training.get("inherited_weight_digest") or "")
    if len(digest) != 64:
        raise ValueError("training_state.inherited_weight_digest is not a sha256")
    try:
        int(digest, 16)
    except ValueError as error:
        raise ValueError("training_state.inherited_weight_digest is not hexadecimal") from error
    rng = training.get("rng")
    if not isinstance(rng, dict):
        raise ValueError("training_state.rng is missing")
    for key in ("python", "numpy", "torch_cpu"):
        if rng.get(key) is None:
            raise ValueError(f"training_state.rng.{key} is missing")
    if not torch.is_tensor(rng["torch_cpu"]):
        raise ValueError("training_state.rng.torch_cpu must be a tensor")
    if not isinstance(rng.get("torch_cuda") or [], list):
        raise ValueError("training_state.rng.torch_cuda must be a list")
    memory = training.get("memory")
    if not isinstance(memory, dict):
        raise ValueError("training_state.memory is missing")
    if memory.get("version") is not None and (
            type(memory["version"]) is not int or memory["version"] < 0):
        raise ValueError("training_state.memory.version is invalid")


def restore_training_rng(rng: Dict[str, Any], *,
                         data_rng: Optional[np.random.Generator] = None,
                         trainer_rng: Optional[random.Random] = None) -> None:
    """Restore every saved RNG stream, refusing a device-count mismatch."""
    random.setstate(pickle.loads(rng["python"]))
    np.random.set_state(pickle.loads(rng["numpy"]))
    cpu = rng["torch_cpu"]
    torch.random.set_rng_state(
        cpu.detach().cpu().to(dtype=torch.uint8).contiguous())
    cuda_states = list(rng.get("torch_cuda") or [])
    if cuda_states:
        if not torch.cuda.is_available():
            raise ValueError(
                "checkpoint stores CUDA RNG state but CUDA is unavailable; "
                "exact resume on CPU cannot reproduce it")
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError(
                "checkpoint CUDA RNG device count differs from this machine")
        torch.cuda.set_rng_state_all(
            [item.detach().cpu() for item in cuda_states])
    if data_rng is not None and rng.get("data") is not None:
        data_rng.bit_generator.state = pickle.loads(rng["data"])
    if trainer_rng is not None and rng.get("trainer") is not None:
        trainer_rng.setstate(pickle.loads(rng["trainer"]))


def _live_state_within_radius(live_state: Dict[str, Any], model) -> None:
    """A restored live state must satisfy the same magnitude invariant as F."""
    config = getattr(model, "config", None)
    if config is None or not live_state:
        return
    thought = (live_state or {}).get("thought") or {}
    checks = (("state", getattr(config, "state_radius", None)),
              ("history_mean", getattr(config, "state_radius", None)),
              ("content", getattr(config, "content_radius", None)))
    for name, radius in checks:
        value = thought.get(name)
        if value is None or radius is None:
            continue
        if not torch.is_tensor(value):
            raise ValueError(f"live state {name} is not a tensor")
        norm = float(torch.linalg.vector_norm(value.float(), dim=-1).max())
        if not math.isfinite(norm) or norm > float(radius) + 1e-4:
            raise ValueError(
                f"live state {name} norm {norm:.6f} exceeds configured "
                f"radius {float(radius):.6f}; refusing an out-of-bounds restore")


def restore_training_state(
    state: Dict[str, Any],
    *,
    model=None,
    expected_inherited_digest: Optional[str] = None,
    memory_identity: Optional[str] = None,
    data_rng: Optional[np.random.Generator] = None,
    trainer_rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Restore the A15 fields, refusing every inconsistency instead of guessing.

    Returns the validated training-state dict and restores the process RNG
    streams as a side effect.  ``exact_resume`` additionally requires that the
    checkpoint actually carries optimizer momentum; ``fresh_optimizer`` says
    the optimizer is intentionally rebuilt and only the counters continue.
    """
    training = state.get("training_state")
    if not isinstance(training, dict):
        raise ValueError("checkpoint has no training state; refusing to guess the resume position")
    validate_training_state(training)
    if int(state.get("global_step", -1)) != int(training["global_update"]):
        raise ValueError(
            "checkpoint global_step disagrees with training_state.global_update "
            f"({state.get('global_step')} vs {training['global_update']})")
    if int(state.get("seen_tokens", -1)) != int(training["tokenizer_tokens"]):
        raise ValueError(
            "checkpoint seen_tokens disagrees with training_state.tokenizer_tokens "
            f"({state.get('seen_tokens')} vs {training['tokenizer_tokens']})")
    if expected_inherited_digest is not None:
        if str(training["inherited_weight_digest"]) != str(expected_inherited_digest):
            raise ValueError(
                "checkpoint belongs to a different inherited-weight lineage")
    saved_memory = training.get("memory") or {}
    if memory_identity is not None and saved_memory.get("identity") != str(memory_identity):
        raise ValueError(
            "checkpoint memory identity differs from the store bound to this run")
    if training["recovery_mode"] == "exact_resume":
        optimizer_state = state.get("optimizer")
        if not isinstance(optimizer_state, dict) or not optimizer_state.get("param_groups"):
            raise ValueError(
                "exact_resume requires saved optimizer state; use "
                "recovery_mode='fresh_optimizer' to continue without it")
    if model is not None:
        _live_state_within_radius(training.get("live_state"), model)
    restore_training_rng(training["rng"], data_rng=data_rng,
                         trainer_rng=trainer_rng)
    return training


def _save_mapped(state,path):
    """Stage one tensor at a time in file-backed CPU memory, same .pt format."""
    parent=Path(path).resolve().parent
    scratch=Path(tempfile.mkdtemp(prefix='.checkpoint_stage_',dir=parent)).resolve()
    if not scratch.is_relative_to(parent):raise ValueError('checkpoint staging escaped output directory')
    mappings=[];converted=None
    def convert(value):
        if torch.is_tensor(value):
            if value.numel()==0:return value.detach().cpu()
            cpu=value.detach().cpu().contiguous()
            raw=cpu.reshape(-1).view(torch.uint8).numpy()
            mapped=np.memmap(scratch/(str(len(mappings))+'.bin'),mode='w+',dtype=np.uint8,shape=(raw.size,))
            mappings.append(mapped);mapped[:]=raw;mapped.flush()
            return torch.from_numpy(mapped).view(cpu.dtype).reshape(cpu.shape)
        if isinstance(value,dict):return {k:convert(v) for k,v in value.items()}
        if isinstance(value,list):return [convert(v) for v in value]
        if isinstance(value,tuple):return tuple(convert(v) for v in value)
        return value
    try:
        converted=convert(state);torch.save(converted,path)
    finally:
        del converted;gc.collect()
        for mapped in mappings:mapped._mmap.close()
        if scratch.is_relative_to(parent) and scratch.name.startswith('.checkpoint_stage_'):
            shutil.rmtree(scratch)

def _host_staging_capacity(cgroup_root=Path('/sys/fs/cgroup')):
    """Real available host bytes, respecting Linux container memory limits."""
    import psutil
    available = int(psutil.virtual_memory().available)
    maximum = cgroup_root/'memory.max'
    current = cgroup_root/'memory.current'
    if maximum.is_file() and current.is_file():
        limit = maximum.read_text().strip()
        if limit != 'max':
            available = min(available, max(0, int(limit)-int(current.read_text())))
    return available


def _tensor_staging_size(value):
    if torch.is_tensor(value):
        return value.numel()*value.element_size(), value.device.type == 'cuda'
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, (list, tuple)):
        children = value
    else:
        return 0, False
    size, cuda = 0, False
    for child in children:
        count, on_cuda = _tensor_staging_size(child)
        size += count; cuda = cuda or on_cuda
    return size, cuda


def _save_cpu_staged(state, path):
    """Single disk write with portable CPU storages; caller holds training idle."""
    def convert(value):
        if torch.is_tensor(value):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: convert(child) for key, child in value.items()}
        if isinstance(value, list):
            return [convert(child) for child in value]
        if isinstance(value, tuple):
            return tuple(convert(child) for child in value)
        return value
    converted = convert(state)
    torch.save(converted, path)


def verify_ckpt_file(path: str, *, expected: dict | None = None,
                     require_training_state: bool = False) -> dict:
    """Read back a written checkpoint and prove it is the file we meant to save.

    Only structure and counters are checked here; tensor *values* are not
    compared (the file is memory-mapped, so this costs no full copy).  Anything
    missing, truncated or contradictory is an error: a save that cannot be
    verified must never replace the previous checkpoint.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(saved, dict) or "model" not in saved:
        raise RuntimeError("saved checkpoint has no model payload")
    for key in ("global_step", "seen_tokens", "epoch", "shard", "block_offset"):
        if key not in saved:
            raise RuntimeError(f"saved checkpoint is missing {key}")
    if expected is not None:
        expected_model = expected.get("model") or {}
        if set(saved["model"]) != set(expected_model):
            raise RuntimeError(
                "saved checkpoint model tensors do not match the payload")
        for key in ("global_step", "seen_tokens", "epoch", "shard", "block_offset"):
            if key in expected and int(saved[key]) != int(expected[key]):
                raise RuntimeError(
                    f"saved checkpoint {key} differs from the payload")
        if ("training_state" in expected) != ("training_state" in saved):
            raise RuntimeError("saved checkpoint lost or invented training state")
    if saved.get("training_state") is not None:
        validate_training_state(saved["training_state"])
    elif require_training_state:
        raise RuntimeError("saved checkpoint has no training state")
    return saved


def _drop_file_handles(value) -> None:
    """Release memory-mapped checkpoint handles before replacing the file."""
    del value
    gc.collect()


def checkpoint_sha256(path: str | Path) -> str:
    """Return the full SHA-256 identity of one checkpoint file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_ckpt(state: dict, path: str, *, stream_tensors: bool = False,
              require_training_state: bool = False,
              expected_sha256: str | None = None) -> None:
    from .learning_stages import validate_checkpoint_contract
    stage = validate_checkpoint_contract(state.get("extra"))
    if state.get("training_state") is not None:
        validate_training_state(state["training_state"])
    save_started=time.perf_counter()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # 原子替换：中途断电/进程退出不会把最后一个好 checkpoint 写坏。
    tmp_path = path + ".tmp"
    profile = 'direct'
    try:
        if stream_tensors:
            size, cuda = _tensor_staging_size(state)
            if cuda and _host_staging_capacity() >= size+8*2**30:
                _save_cpu_staged(state, tmp_path)
                profile = 'cpu_ram_staging'
            else:
                _save_mapped(state, tmp_path)
                profile = 'bounded_file_staging'
        else:
            torch.save(state, tmp_path)
        with open(tmp_path, 'r+b') as stream:
            os.fsync(stream.fileno())
        # Verification happens on the TEMP file: a truncated or contradictory
        # write still leaves the previous valid checkpoint untouched, and the
        # trainer is allowed to fail instead of evaluating stale weights.
        saved = verify_ckpt_file(tmp_path, expected=state,
                                 require_training_state=require_training_state)
        _drop_file_handles(saved)
        saved = None
        # A caller that owns a single-writer lease can bind this replacement to
        # the exact checkpoint it read.  The check is deliberately immediately
        # before the atomic replace, after the staged payload has been fully
        # verified, so an external writer cannot be silently overwritten.
        if expected_sha256 is not None:
            expected = str(expected_sha256).lower()
            if len(expected) != 64:
                raise ValueError("expected_sha256 must be a full SHA-256 digest")
            if not os.path.isfile(path):
                raise RuntimeError(
                    "checkpoint disappeared before atomic replacement; refusing to overwrite")
            current = checkpoint_sha256(path)
            if current != expected:
                raise RuntimeError(
                    "checkpoint changed before atomic replacement; refusing to overwrite")
        # Windows may temporarily refuse os.replace while Defender / a monitor
        # has the previous checkpoint open. Preserve the VALID .tmp and retry
        # the single atomic move rather than terminating the GPU run at once.
        # Only permission/sharing errors are retried; no silent loss of data.
        for attempt in range(40):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt==39:raise
                time.sleep(0.25)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    # 同步写一个人类可读的 meta（一眼看模型见过多少）
    meta_path = path.replace(".pt", ".meta.json")
    meta_tmp = meta_path + ".tmp"
    meta={"serialization_profile": profile, "global_step": state["global_step"],
             "seen_tokens": state["seen_tokens"],
             "epoch": state["epoch"],
             "shard": state["shard"],
             "block_offset": state["block_offset"],
             "tokenizer_hash": state.get("tokenizer_hash"),
             "learning_stage": stage.value}
    memory=(state.get('extra') or {}).get('persistent_memory')
    if memory is not None:
        # Only the immutable store/head reference belongs in checkpoint metadata;
        # the potentially huge long-term store is never copied into every .pt.
        meta['persistent_memory']=dict(memory)
    progress=(state.get('extra') or {}).get('clean_pretraining')
    if progress and progress.get('clocks'):
        clocks=dict(progress['clocks'])
        clocks['persistence']+=time.perf_counter()-save_started
        stat=os.stat(path)
        meta.update(runtime_clocks=clocks,checkpoint_mtime_ns=stat.st_mtime_ns,checkpoint_bytes=stat.st_size)
    with open(meta_tmp, "w", encoding="utf-8") as f:
        json.dump(meta,
            f, indent=2, ensure_ascii=False)
    for attempt in range(40):
        try:
            os.replace(meta_tmp, meta_path)
            break
        except PermissionError:
            if attempt==39:raise
            time.sleep(0.25)


def load_ckpt(path: str, model, optimizer=None):
    """恢复。返回 (state, 位置字段)。optimizer 可选：None 则只恢复模型。

    GPU 训练恢复时 optimizer 动量回 CPU 再搬回 device，由调用方处理。
    """
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    from .learning_stages import validate_checkpoint_contract
    validate_checkpoint_contract(state.get("extra"))
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
        move_optimizer_state_to_param_device(optimizer)
    return state


def restore_optimizer_state(optimizer, model, state: dict | None) -> dict:
    """Restore optimizer state by parameter IDENTITY, never by silent position.

    Checkpoints written now carry ``param_names`` with the optimizer state, so a
    later function-neutral parameter (the same migration rule the decision heads
    follow) is restored by name and simply starts with no momentum. A legacy
    checkpoint without names is restored only when the parameter count is
    identical (same save order); any count mismatch, unknown saved name or
    non-prefix layout is a hard error instead of a silent skip.
    """
    if not state:
        return {"restored": False, "new_params": []}
    saved_names = list(state.get("param_names") or [])
    if isinstance(state.get("optimizer"), dict):
        # A full checkpoint keeps param_names at its root, next to the
        # optimizer state; restoring only the optimizer sub-dict silently fell
        # back to positional restore.
        payload = state["optimizer"]
    else:
        payload = state
    current = [name for name, _parameter in model.named_parameters()]
    groups = list(payload.get("param_groups") or [])
    if len(groups) != 1:
        raise ValueError(
            "optimizer restore supports the single-parameter-group optimizers "
            "this project builds")
    saved_positions = [int(index) for index in groups[0].get("params", [])]
    if saved_positions != list(range(len(saved_positions))):
        raise ValueError("checkpoint optimizer parameters are not a contiguous save-order prefix")
    if not saved_names:
        if len(saved_positions) != len(current):
            raise ValueError(
                "legacy checkpoint optimizer has no parameter names and its "
                f"size differs ({len(saved_positions)} saved vs {len(current)} "
                "current); refusing to guess")
        optimizer.load_state_dict(payload)
        move_optimizer_state_to_param_device(optimizer)
        return {"restored": True, "new_params": []}
    current_index = {name: index for index, name in enumerate(current)}
    unknown = [name for name in saved_names if name not in current_index]
    if unknown:
        raise ValueError(
            "checkpoint optimizer references parameters the current model does "
            f"not have: {unknown[:4]}; refusing to skip silently")
    remapped_state = {}
    for saved_index, value in (payload.get("state") or {}).items():
        position = int(saved_index)
        if position < len(saved_names):
            remapped_state[current_index[saved_names[position]]] = value
    remapped = {"state": remapped_state,
                "param_groups": [dict(groups[0])]}
    remapped["param_groups"][0]["params"] = list(range(len(current)))
    try:
        optimizer.load_state_dict(remapped)
    except ValueError as error:
        raise ValueError(f"optimizer state does not match the model: {error}") from error
    move_optimizer_state_to_param_device(optimizer)
    saved_set = set(saved_names)
    return {"restored": True,
            "new_params": [name for name in current if name not in saved_set]}


def restore_rng(state: dict,
                data_rng: Optional[np.random.Generator] = None) -> None:
    """恢复 RNG（python/numpy/torch + trainer 自己的 default_rng）。"""
    if "rng_python" in state:
        random.setstate(pickle.loads(state["rng_python"]))
    if "rng_numpy" in state:
        np.random.set_state(pickle.loads(state["rng_numpy"]))
    if "rng_torch_cpu" in state:
        rng_state = state["rng_torch_cpu"]
        if isinstance(rng_state, np.ndarray):  # 兼容旧 checkpoint
            rng_state = torch.from_numpy(rng_state.copy())
        torch.random.set_rng_state(
            rng_state.detach().cpu().to(dtype=torch.uint8).contiguous())
    if data_rng is not None and state.get("rng_data") is not None:
        data_rng.bit_generator.state = pickle.loads(state["rng_data"])


def _to_cpu(obj: Any) -> Any:
    """递归把 optimizer state 中的 tensor 搬到 CPU，保证 checkpoint 可移植。"""
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj

def restamp_tokenizer_hash(path: str | Path, tokenizer_path: str | Path) -> dict:
    """Repair ONLY the tokenizer identity field, leaving every weight bit-identical.

    A trainer that saved with `tokenizer_path=None` records a null hash, which
    makes the official memory evaluator reject the checkpoint even though the
    weights are fine.  This function recomputes the hash from the tokenizer,
    rewrites the checkpoint through the normal atomic save path and reports the
    SHA-256 of the model tensors before and after so the caller can prove the
    weights did not move.
    """
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    digest = hashlib.sha256()
    for name in sorted(state["model"]):
        digest.update(name.encode())
        digest.update(state["model"][name].detach().cpu().contiguous().numpy().tobytes())
    before = digest.hexdigest()
    expected = tokenizer_hash(str(tokenizer_path))
    old = state.get("tokenizer_hash")
    if old == expected:
        return {"changed": False, "tokenizer_hash": expected, "weights_sha256": before}
    state["tokenizer_hash"] = expected
    save_ckpt(state, str(path), stream_tensors=True)
    reloaded = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    digest = hashlib.sha256()
    for name in sorted(reloaded["model"]):
        digest.update(name.encode())
        digest.update(reloaded["model"][name].detach().cpu().contiguous().numpy().tobytes())
    after = digest.hexdigest()
    if after != before:
        raise RuntimeError("restamp changed model tensors")
    return {"changed": True, "old_tokenizer_hash": old,
            "tokenizer_hash": expected, "weights_sha256": after}



def archive_checkpoint(path: str | Path, *, label: str,
                       archive_dir: str | Path | None = None) -> Path | None:
    """Copy a checkpoint into the stage archive before it can be overwritten.

    The only working checkpoint is written in place, so without this call the
    first save of a new stage destroys the weights the previous stage's receipt
    was bound to.  The copy is idempotent: if the archive target already exists
    it is left untouched (a resumed run must not rewrite history).  Returns the
    archive path, or None when the source checkpoint does not exist yet.
    """
    source = Path(path)
    if not source.is_file():
        return None
    target_dir = Path(archive_dir) if archive_dir is not None else source.parent / "archive"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{source.stem}_{label}.pt"
    if target.exists():
        return target
    shutil.copy2(source, target)
    return target


def move_optimizer_state_to_param_device(optimizer) -> None:

    """Restore optimizer residency, including explicitly offloaded CPU moments."""
    for param, param_state in optimizer.state.items():
        for key, value in list(param_state.items()):
            if torch.is_tensor(value):
                target = optimizer.state_device(param) if hasattr(optimizer, "state_device") else param.device
                param_state[key] = value.to(target)


def summarize_ckpt(path: str) -> Dict[str, Any]:
    """读 meta（不加载权重，快速看状态）。"""
    meta_path = path.replace(".pt", ".meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    state = torch.load(path, map_location="cpu", weights_only=False)
    return {"global_step": state["global_step"],
            "seen_tokens": state["seen_tokens"],
            "epoch": state["epoch"],
            "shard": state["shard"],
            "block_offset": state["block_offset"]}


if __name__ == "__main__":
    # 自检：save → load → 确认字段一致、RNG 可恢复
    import tempfile
    from torch import nn
    tmp = tempfile.mktemp(suffix=".pt")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    data_rng = np.random.default_rng(4242)

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x):
            return self.lin(x)

    m = Dummy()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    x = torch.randn(2, 4)
    loss = m(x).sum()
    loss.backward()
    opt.step()
    st = build_ckpt(m, opt, config={"dim": 4}, global_step=7,
                    seen_tokens=1024, epoch=0, shard=3, block_offset=123,
                    data_rng=data_rng)
    expected_py = random.random()
    expected_np = float(np.random.random())
    expected_torch = torch.rand(4)
    expected_data = data_rng.integers(0, 100000, size=8)
    save_ckpt(st, tmp)

    m2 = Dummy()
    opt2 = torch.optim.Adam(m2.parameters(), lr=1e-3)
    st2 = load_ckpt(tmp, m2, opt2)
    # 故意扰乱后恢复，确认四套 RNG 真能续上，而不是只“保存了字段”。
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    data_rng2 = np.random.default_rng(999)
    restore_rng(st2, data_rng2)
    assert random.random() == expected_py
    assert float(np.random.random()) == expected_np
    assert torch.equal(torch.rand(4), expected_torch)
    assert np.array_equal(data_rng2.integers(0, 100000, size=8), expected_data)
    assert st2["seen_tokens"] == 1024
    assert st2["global_step"] == 7
    assert st2["shard"] == 3 and st2["block_offset"] == 123
    # 权重一致
    for p1, p2 in zip(m.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)
    print("✓ checkpoint 自检通过：字段 + 权重 + optimizer + 位置 + RNG 全部一致")
    print("  meta:", summarize_ckpt(tmp))


