"""轻量只读观察快照。

模拟进程低频写入；观察窗口只从磁盘读取。
这里的任何数据都不会写回 EngineGPU，也不会参与选择、死亡、分裂或遗传。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

PREVIEW_FORMAT_VERSION = 1
PREVIEW_FIELD_MAX = 256
MOTION_FORMAT_VERSION = 1


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _preview_field(a: np.ndarray, world_grid: int, max_grid: int = PREVIEW_FIELD_MAX) -> tuple[np.ndarray, int]:
    """观察层降采样；不修改模拟场。返回数据和步长。"""
    stride = max(1, int(math.ceil(int(world_grid) / int(max_grid))))
    if a.ndim == 2:
        return np.ascontiguousarray(a[::stride, ::stride]), stride
    if a.ndim == 3:
        return np.ascontiguousarray(a[:, ::stride, ::stride]), stride
    raise ValueError(f"不支持的观察场维度: {a.ndim}")


def _basic_stats(engine, alive: np.ndarray, genome_len: np.ndarray) -> dict[str, Any]:
    idx = np.flatnonzero(alive)
    div_total, div_dense = engine.division_counts()
    if idx.size == 0:
        return {
            "人口": 0,
            "累计分裂": int(div_total),
            "密集区分裂": int(div_dense),
            "基因最短": None,
            "基因中位": None,
            "基因最长": None,
        }
    lengths = genome_len[idx]
    return {
        "人口": int(idx.size),
        "累计分裂": int(div_total),
        "密集区分裂": int(div_dense),
        "基因最短": int(np.min(lengths)),
        "基因中位": float(np.median(lengths)),
        "基因最长": int(np.max(lengths)),
    }


def write_preview_snapshot(
    engine,
    world_dir: str | os.PathLike[str],
    *,
    world_id: str,
    display_name: str,
    extra_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """覆盖式写一个最新观察快照。

    这是低频 host 观察点。文件永远只保留“最新一帧”，避免长期吞硬盘。
    """
    root = Path(world_dir)
    root.mkdir(parents=True, exist_ok=True)
    p = engine.parts

    alive_all = p.alive.to_numpy().astype(bool)
    idx = np.flatnonzero(alive_all)
    genome_len_all = p.genome_len.to_numpy().astype(np.int32)

    arrays: dict[str, np.ndarray] = {
        "x": p.pos_x.to_numpy()[idx].astype(np.float32, copy=False),
        "y": p.pos_y.to_numpy()[idx].astype(np.float32, copy=False),
        "energy": p.energy.to_numpy()[idx].astype(np.float32, copy=False),
        "vx": p.vx.to_numpy()[idx].astype(np.float32, copy=False),
        "vy": p.vy.to_numpy()[idx].astype(np.float32, copy=False),
        "marker": p.marker.to_numpy()[idx].astype(np.int16, copy=False),
        "age": p.age.to_numpy()[idx].astype(np.int32, copy=False),
        "pid": p.pid.to_numpy()[idx].astype(np.int32, copy=False),
        "lineage": p.lineage.to_numpy()[idx].astype(np.int32, copy=False),
        "u": p.u.to_numpy()[idx].astype(np.float32, copy=False),
        "theta": p.theta.to_numpy()[idx].astype(np.float32, copy=False),
        "sigma": p.sigma.to_numpy()[idx].astype(np.float32, copy=False),
        "w": p.w.to_numpy()[idx].astype(np.float32, copy=False),
        "genome_len": genome_len_all[idx].astype(np.int16, copy=False),
        "genome_words": p.genome_words.to_numpy()[idx].astype(np.uint32, copy=False),
    }
    if bool(engine.cfg.genome_program_enabled):
        arrays.update(
            {
                "program_move_x": p.program_move_x.to_numpy()[idx].astype(np.float32, copy=False),
                "program_move_y": p.program_move_y.to_numpy()[idx].astype(np.float32, copy=False),
                "program_u_log": p.program_u_log.to_numpy()[idx].astype(np.float32, copy=False),
                "program_emit_log": p.program_emit_log.to_numpy()[idx].astype(np.float32, copy=False),
            }
        )
    if bool(engine.cfg.persistent_state_enabled):
        arrays["program_state"] = p.program_state.to_numpy()[idx].astype(np.float32, copy=False)
    if bool(engine.cfg.persistent_substrate_enabled):
        arrays["program_substrate_write"] = p.program_substrate_write.to_numpy()[idx].astype(
            np.float32, copy=False
        )

    resource, stride = _preview_field(engine.fields.resource_numpy().astype(np.float32), engine.cfg.grid)
    marker_field, stride2 = _preview_field(engine.fields.marker_numpy().astype(np.float32), engine.cfg.grid)
    damage, stride3 = _preview_field(engine.fields.damage.to_numpy().astype(np.float32), engine.cfg.grid)
    if not (stride == stride2 == stride3):
        raise AssertionError("观察场降采样步长不一致")
    arrays["resource"] = resource
    arrays["marker_field"] = marker_field
    arrays["damage"] = damage
    if bool(engine.cfg.persistent_substrate_enabled):
        substrate, stride4 = _preview_field(
            engine.fields.persistent_substrate.to_numpy().astype(np.float32), engine.cfg.grid
        )
        if stride4 != stride:
            raise AssertionError("持久 substrate 观察场降采样步长不一致")
        arrays["persistent_substrate"] = substrate

    state_path = root / "latest.npz"
    state_tmp = root / "latest.npz.tmp"
    with open(state_tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(state_tmp, state_path)

    stats = _basic_stats(engine, alive_all, genome_len_all)
    if extra_stats:
        stats.update(extra_stats)
    meta = {
        "format_version": PREVIEW_FORMAT_VERSION,
        "world_id": str(world_id),
        "display_name": str(display_name),
        "step": int(engine.t),
        "seed": int(engine.cfg.seed),
        "world_grid": int(engine.cfg.grid),
        "field_stride": int(stride),
        "field_shape": [int(resource.shape[-2]), int(resource.shape[-1])],
        "population": int(idx.size),
        "stats": stats,
        "state_file": state_path.name,
        "observer_only": True,
    }
    _atomic_json(root / "latest.json", meta)
    return meta


def write_motion_snapshot(engine, world_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """写高频轻量运动帧。

    只搬运画面连续运动必需的数据，不搬资源场、marker 场、完整 genome 或内部状态。
    文件是瞬时观察数据，不用于 checkpoint，因此只做原子 replace，不做 fsync。
    """
    root = Path(world_dir)
    root.mkdir(parents=True, exist_ok=True)
    p = engine.parts

    alive = p.alive.to_numpy().astype(bool)
    idx = np.flatnonzero(alive)
    arrays = {
        "format_version": np.asarray([MOTION_FORMAT_VERSION], dtype=np.int16),
        "step": np.asarray([int(engine.t)], dtype=np.int64),
        "x": p.pos_x.to_numpy()[idx].astype(np.float32, copy=False),
        "y": p.pos_y.to_numpy()[idx].astype(np.float32, copy=False),
        "vx": p.vx.to_numpy()[idx].astype(np.float32, copy=False),
        "vy": p.vy.to_numpy()[idx].astype(np.float32, copy=False),
        "marker": p.marker.to_numpy()[idx].astype(np.int16, copy=False),
        "pid": p.pid.to_numpy()[idx].astype(np.int32, copy=False),
        "genome_len": p.genome_len.to_numpy()[idx].astype(np.int16, copy=False),
    }

    path = root / "motion.npz"
    tmp = root / "motion.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)
    return {"step": int(engine.t), "population": int(idx.size), "state_file": path.name}


def load_motion(world_dir: str | os.PathLike[str]) -> tuple[int, dict[str, np.ndarray]]:
    root = Path(world_dir)
    generations = sorted(root.glob("motion_*.npz"), key=lambda p: p.name)
    path = generations[-1] if generations else root / "motion.npz"
    with np.load(path, allow_pickle=False) as data:
        version = int(np.asarray(data["format_version"])[0])
        if version != MOTION_FORMAT_VERSION:
            raise ValueError(f"不支持的运动帧版本: {version}")
        step = int(np.asarray(data["step"])[0])
        required = ("x", "y", "vx", "vy", "marker", "pid", "genome_len")
        arrays = {key: np.ascontiguousarray(data[key]) for key in required}
        # M5 may add lightweight observer-only fields without changing the legacy motion format.
        for key in (
            "phase", "energy", "body_mass", "body_radius", "construction_relation",
            "bond_a_pid", "bond_b_pid", "bond_strength", "bond_last_flow",
        ):
            if key in data:
                arrays[key] = np.ascontiguousarray(data[key])
    return step, arrays


def latest_motion_path(world_dir: str | os.PathLike[str]) -> Path:
    """Return the newest immutable M5 motion generation, or the legacy fixed motion path."""
    root = Path(world_dir)
    generations = sorted(root.glob("motion_*.npz"), key=lambda p: p.name)
    return generations[-1] if generations else root / "motion.npz"


def load_preview(world_dir: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    root = Path(world_dir)
    with open(root / "latest.json", encoding="utf-8-sig") as fh:
        meta = json.load(fh)
    if int(meta.get("format_version", -1)) != PREVIEW_FORMAT_VERSION:
        raise ValueError(f"不支持的观察快照版本: {meta.get('format_version')}")
    state_path = root / str(meta["state_file"])
    with np.load(state_path, allow_pickle=False) as data:
        arrays = {k: np.ascontiguousarray(data[k]) for k in data.files}
    return meta, arrays


def discover_preview_worlds(root: str | os.PathLike[str]) -> list[dict[str, Any]]:
    base = Path(root)
    if not base.exists():
        return []
    rows: list[dict[str, Any]] = []
    for meta_path in base.rglob("latest.json"):
        try:
            with open(meta_path, encoding="utf-8-sig") as fh:
                meta = json.load(fh)
            if int(meta.get("format_version", -1)) != PREVIEW_FORMAT_VERSION:
                continue
            # Only observer snapshots belong in the live-view world list. Checkpoints also use a
            # file named latest.json, but they are recovery metadata and do not contain viewport
            # fields such as world_grid/display_name. Treating them as previews used to make the
            # GUI crash at startup when a checkpoint directory existed below the preview root.
            if meta.get("observer_only") is not True or "world_grid" not in meta:
                continue
            state_file = meta_path.parent / str(meta.get("state_file", "latest.npz"))
            if not state_file.exists():
                continue
            rows.append({**meta, "world_dir": str(meta_path.parent)})
        except Exception:
            continue
    rows.sort(key=lambda x: (str(x.get("display_name", "")), str(x.get("world_id", ""))))
    return rows
