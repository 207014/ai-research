"""M2：EngineGPU 的原子 checkpoint / 精确续跑。

这是纯工程设施，不改变生命规则：
- 保存只发生在显式 checkpoint 时，允许把状态从 GPU 搬回 host；
- 恢复只覆盖已经存在的 GPU 状态，不添加/删除粒子，不修改基因；
- 动力学随机数是 `(seed, step, pid, channel)` 的计数器 RNG，因此恢复 `t` 与 `pid` 后
  不需要依赖 Python/NumPy RNG 的隐式执行历史。

格式：同一目录下 `checkpoint_<step>.npz` + `checkpoint_<step>.json`，最后原子更新
`latest.json`。若进程在写一半时崩溃，旧 `latest.json` 仍指向上一个完整 checkpoint。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config
from .engine_gpu import EngineGPU


FORMAT_VERSION = 4
SUPPORTED_FORMAT_VERSIONS = {1, 2, 3, 4}

PARTICLE_FIELDS = (
    "pos_x", "pos_y", "energy", "alive", "w", "marker", "u", "theta", "sigma",
    "age", "pid", "lineage", "genome_len", "genome_words", "program_state",
)
FIELD_FIELDS = ("resource", "target", "marker_a", "marker_b", "damage", "persistent_substrate")


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _checkpoint_paths(root: str | os.PathLike[str], step: int) -> tuple[Path, Path]:
    d = Path(root)
    stem = f"checkpoint_{int(step):012d}"
    return d / f"{stem}.npz", d / f"{stem}.json"


def persistent_state_numpy(engine: EngineGPU) -> dict[str, np.ndarray]:
    """取回影响未来动力学/正式观测的持久状态。仅用于 checkpoint/测试。"""
    arrays: dict[str, np.ndarray] = {}
    for name in PARTICLE_FIELDS:
        arrays[f"particle__{name}"] = getattr(engine.parts, name).to_numpy()
    for name in FIELD_FIELDS:
        arrays[f"field__{name}"] = getattr(engine.fields, name).to_numpy()
    # free_list/free_count 下一步会重建，但一并保存，保证 checkpoint 是完整引擎快照。
    arrays["engine__free_list"] = engine.free_list.to_numpy()
    arrays["engine__free_count"] = engine.free_count.to_numpy()
    arrays["engine__pid_counter"] = engine.pid_counter.to_numpy()
    arrays["engine__div_dense_counter"] = engine.div_dense_counter.to_numpy()
    return arrays


def save_checkpoint(
    engine: EngineGPU,
    root: str | os.PathLike[str],
    *,
    keep: int | None = None,
) -> dict[str, Any]:
    """保存一个完整 checkpoint，并仅在全部写完/校验后更新 `latest.json`。"""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    state_path, meta_path = _checkpoint_paths(root_path, engine.t)
    state_tmp = state_path.with_name(state_path.name + ".tmp")

    arrays = persistent_state_numpy(engine)
    with open(state_tmp, "wb") as fh:
        # 不压缩：checkpoint 是长期运行热路径，优先降低 CPU 开销。
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(state_tmp, state_path)
    state_sha = _sha256(state_path)

    meta: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "step": int(engine.t),
        "config": engine.cfg.to_dict(),
        "marker_is_a": bool(engine.fields.marker_is_a),
        "state_file": state_path.name,
        "state_sha256": state_sha,
        "rng_contract": "counter(seed, step, pid, channel); numpy RNG is initialization-only",
    }
    _atomic_json(meta_path, meta)
    latest = {
        "format_version": FORMAT_VERSION,
        "step": int(engine.t),
        "meta_file": meta_path.name,
        "state_file": state_path.name,
        "state_sha256": state_sha,
    }
    _atomic_json(root_path / "latest.json", latest)

    if keep is not None and int(keep) > 0:
        _prune_checkpoints(root_path, keep=int(keep), preserve_step=int(engine.t))
    return latest


def _prune_checkpoints(root: Path, keep: int, preserve_step: int) -> None:
    metas: list[tuple[int, Path]] = []
    for p in root.glob("checkpoint_*.json"):
        try:
            step = int(p.stem.split("_")[-1])
        except ValueError:
            continue
        metas.append((step, p))
    metas.sort()
    keep_steps = {step for step, _ in metas[-keep:]}
    keep_steps.add(int(preserve_step))
    for step, mp in metas:
        if step in keep_steps:
            continue
        sp, _ = _checkpoint_paths(root, step)
        try:
            mp.unlink()
        except FileNotFoundError:
            pass
        try:
            sp.unlink()
        except FileNotFoundError:
            pass


def load_checkpoint(meta_path: str | os.PathLike[str]) -> EngineGPU:
    """从一个已完成 checkpoint 创建新的 EngineGPU，并覆盖全部持久状态。"""
    meta_path = Path(meta_path)
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    checkpoint_version = int(meta.get("format_version", -1))
    if checkpoint_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(f"不支持 checkpoint format_version={meta.get('format_version')}")
    state_path = meta_path.parent / meta["state_file"]
    actual_sha = _sha256(state_path)
    if actual_sha != meta.get("state_sha256"):
        raise IOError(
            f"checkpoint SHA256 不匹配：expected={meta.get('state_sha256')} actual={actual_sha}"
        )

    cfg = Config.from_dict(meta["config"])
    eng = EngineGPU(cfg)
    with np.load(state_path, allow_pickle=False) as data:
        for name in PARTICLE_FIELDS:
            key = f"particle__{name}"
            if key in data:
                getattr(eng.parts, name).from_numpy(np.ascontiguousarray(data[key]))
            elif checkpoint_version == 1 and name in {"genome_len", "genome_words"}:
                # M2 旧 checkpoint 没有开放 genome；按关闭状态恢复，保持向后兼容。
                getattr(eng.parts, name).fill(0)
            elif checkpoint_version < 3 and name == "program_state":
                # M3 及更早 checkpoint 没有跨时间内部状态；按全零恢复。
                getattr(eng.parts, name).fill(0.0)
            else:
                raise KeyError(f"checkpoint 缺少持久字段 {key}")
        for name in FIELD_FIELDS:
            key = f"field__{name}"
            if key in data:
                getattr(eng.fields, name).from_numpy(np.ascontiguousarray(data[key]))
            elif checkpoint_version < 4 and name == "persistent_substrate":
                eng.fields.persistent_substrate.fill(0.0)
            else:
                raise KeyError(f"checkpoint 缺少持久字段 {key}")
        eng.free_list.from_numpy(np.ascontiguousarray(data["engine__free_list"]))
        eng.free_count.from_numpy(np.ascontiguousarray(data["engine__free_count"]))
        eng.pid_counter.from_numpy(np.ascontiguousarray(data["engine__pid_counter"]))
        eng.div_dense_counter.from_numpy(np.ascontiguousarray(data["engine__div_dense_counter"]))

    eng.fields.marker_is_a = bool(meta["marker_is_a"])
    eng.t = int(meta["step"])
    # 所有 scratch 都会在下一 step 重算；清零只为避免诊断时误读旧初始化值。
    eng.eligible.fill(0)
    eng.fields.reset_step_buffers()
    eng.parts.starved.fill(0)
    eng.parts.hurt.fill(0)
    eng.parts.program_state_delta.fill(0.0)
    eng.parts.program_state_write_amount.fill(0.0)
    eng.parts.program_substrate_write.fill(0.0)
    eng.parts.program_substrate_write_amount.fill(0.0)
    eng.fields.persistent_substrate_delta.fill(0.0)
    return eng


def load_latest(root: str | os.PathLike[str]) -> EngineGPU:
    root_path = Path(root)
    with open(root_path / "latest.json", encoding="utf-8") as fh:
        latest = json.load(fh)
    return load_checkpoint(root_path / latest["meta_file"])


def state_digest(engine: EngineGPU) -> str:
    """测试/审计用：持久状态逐字节摘要；不在 production 每步调用。"""
    h = hashlib.sha256()
    h.update(str(int(engine.t)).encode("ascii"))
    h.update(b"A" if engine.fields.marker_is_a else b"B")
    arrays = persistent_state_numpy(engine)
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode("utf-8"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(repr(a.shape).encode("ascii"))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()

