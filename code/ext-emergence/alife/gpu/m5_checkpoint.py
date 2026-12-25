"""M5 exact checkpoint / recovery.

This is engineering infrastructure only. It does not change M5 physics.

M5 differs from the legacy EngineGPU checkpoint because a future trajectory depends on
nascent-construction progress and the dynamic bond graph. Those are therefore first-class
persistent state here.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .m5_config import M5Config
from .m5_engine import M5Engine


FORMAT_VERSION = 1

UNIT_FIELDS = (
    "phase",
    "pos_x",
    "pos_y",
    "vel_x",
    "vel_y",
    "energy",
    "pid",
    "age",
    "genome_len",
    "genome_lo",
    "genome_hi",
    "state",
    # These two are outputs of step t but physical inputs to step t+1.
    "surface_signal",
    "last_bond_net_flow",
    # Nascent construction is persistent physical state, not a transient event.
    "builder_slot",
    "builder_pid",
    "build_start_step",
    "copy_progress",
    "copy_target_len",
    "copy_base_len",
    "copy_struct_kind",
    "copy_struct_pos",
    "copy_dup_src",
    "copy_dup_len",
    "seed_energy_reserved",
)

FIELD_FIELDS = (
    "resource",
    "target",
    "damage",
    "chemical_a",
    "chemical_b",
    "free_matter",
    "persistent_substrate",
)

BOND_FIELDS = (
    "alive",
    "a",
    "b",
    "strength",
    "rest_length",
    "last_flow",
)

ENGINE_COUNTER_FIELDS = (
    "pid_counter",
    "unit_capacity_blocked",
    "genome_capacity_blocked",
    "bond_capacity_blocked",
)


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
            block = fh.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _paths(root: str | os.PathLike[str], step: int) -> tuple[Path, Path]:
    d = Path(root)
    stem = f"m5_checkpoint_{int(step):012d}"
    return d / f"{stem}.npz", d / f"{stem}.json"


def persistent_state_numpy(engine: M5Engine) -> dict[str, np.ndarray]:
    """Return every state component that can affect future M5 dynamics or exact audit history."""
    arrays: dict[str, np.ndarray] = {}
    for name in UNIT_FIELDS:
        arrays[f"unit__{name}"] = getattr(engine.units, name).to_numpy()
    for name in FIELD_FIELDS:
        arrays[f"field__{name}"] = getattr(engine.fields, name).to_numpy()
    for name in BOND_FIELDS:
        arrays[f"bond__{name}"] = getattr(engine.bonds, name).to_numpy()
    for name in ENGINE_COUNTER_FIELDS:
        arrays[f"engine__{name}"] = getattr(engine, name).to_numpy()
    return arrays


def save_checkpoint(
    engine: M5Engine,
    root: str | os.PathLike[str],
    *,
    keep: int | None = None,
) -> dict[str, Any]:
    """Atomically save a complete M5 checkpoint and then update latest.json."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    state_path, meta_path = _paths(root_path, engine.t)
    state_tmp = state_path.with_name(state_path.name + ".tmp")

    arrays = persistent_state_numpy(engine)
    with open(state_tmp, "wb") as fh:
        # Long-run checkpoint hot path: avoid compression CPU cost.
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(state_tmp, state_path)
    state_sha = _sha256(state_path)

    meta: dict[str, Any] = {
        "engine": "M5Engine",
        "format_version": FORMAT_VERSION,
        "step": int(engine.t),
        "config": engine.cfg.to_dict(),
        "chemical_is_a": bool(engine.fields.chemical_is_a),
        "state_file": state_path.name,
        "state_sha256": state_sha,
        "rng_contract": "counter(seed, step, pid, channel); numpy RNG is initialization-only",
    }
    _atomic_json(meta_path, meta)
    latest = {
        "engine": "M5Engine",
        "format_version": FORMAT_VERSION,
        "step": int(engine.t),
        "meta_file": meta_path.name,
        "state_file": state_path.name,
        "state_sha256": state_sha,
    }
    _atomic_json(root_path / "latest.json", latest)

    if keep is not None and int(keep) > 0:
        _prune(root_path, keep=int(keep), preserve_step=int(engine.t))
    return latest


def _prune(root: Path, keep: int, preserve_step: int) -> None:
    metas: list[tuple[int, Path]] = []
    for p in root.glob("m5_checkpoint_*.json"):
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
        sp, _ = _paths(root, step)
        try:
            mp.unlink()
        except FileNotFoundError:
            pass
        try:
            sp.unlink()
        except FileNotFoundError:
            pass


def load_checkpoint(meta_path: str | os.PathLike[str]) -> M5Engine:
    """Create a new M5Engine and exactly restore all persistent state."""
    meta_path = Path(meta_path)
    with open(meta_path, encoding="utf-8-sig") as fh:
        meta = json.load(fh)
    if meta.get("engine") != "M5Engine":
        raise ValueError(f"不是 M5 checkpoint：engine={meta.get('engine')!r}")
    if int(meta.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(f"不支持 M5 checkpoint format_version={meta.get('format_version')}")

    state_path = meta_path.parent / meta["state_file"]
    actual_sha = _sha256(state_path)
    if actual_sha != meta.get("state_sha256"):
        raise IOError(
            f"M5 checkpoint SHA256 不匹配：expected={meta.get('state_sha256')} actual={actual_sha}"
        )

    cfg = M5Config.from_dict(meta["config"])
    eng = M5Engine(cfg, seed_ancestor_program=False)
    with np.load(state_path, allow_pickle=False) as data:
        for name in UNIT_FIELDS:
            key = f"unit__{name}"
            if key not in data:
                raise KeyError(f"M5 checkpoint 缺少持久字段 {key}")
            getattr(eng.units, name).from_numpy(np.ascontiguousarray(data[key]))
        for name in FIELD_FIELDS:
            key = f"field__{name}"
            if key not in data:
                raise KeyError(f"M5 checkpoint 缺少持久字段 {key}")
            getattr(eng.fields, name).from_numpy(np.ascontiguousarray(data[key]))
        for name in BOND_FIELDS:
            key = f"bond__{name}"
            if key not in data:
                raise KeyError(f"M5 checkpoint 缺少持久字段 {key}")
            getattr(eng.bonds, name).from_numpy(np.ascontiguousarray(data[key]))
        for name in ENGINE_COUNTER_FIELDS:
            key = f"engine__{name}"
            if key not in data:
                raise KeyError(f"M5 checkpoint 缺少持久字段 {key}")
            getattr(eng, name).from_numpy(np.ascontiguousarray(data[key]))

    eng.fields.chemical_is_a = bool(meta["chemical_is_a"])
    eng.t = int(meta["step"])

    # Derived/transient state is rebuilt or cleared. Never clear surface_signal or
    # last_bond_net_flow here: they are explicitly persisted because step t+1 reads them.
    eng.fields.reset_step_buffers()
    eng.units.scratch.fill(0.0)
    eng.units.state_delta.fill(0.0)
    eng.units.state_write_amount.fill(0.0)
    eng.units.contact_pressure.fill(0.0)
    eng.units.contact_signal_sum.fill(0.0)
    eng.units.contact_force_x.fill(0.0)
    eng.units.contact_force_y.fill(0.0)
    eng.units.contact_damage.fill(0.0)
    eng.units.bonded_signal_sum.fill(0.0)
    eng.units.bond_load_sum.fill(0.0)
    eng.units.bond_force_x.fill(0.0)
    eng.units.bond_force_y.fill(0.0)
    eng.units.force_x.fill(0.0)
    eng.units.force_y.fill(0.0)
    eng.units.uptake_drive.fill(0.0)
    eng.units.chemical_emit.fill(0.0)
    eng.units.substrate_write.fill(0.0)
    eng.units.bond_affinity.fill(0.0)
    eng.units.bond_energy_potential.fill(0.0)
    eng.units.build_effort.fill(0.0)
    eng.units.build_offset_x.fill(0.0)
    eng.units.build_offset_y.fill(0.0)
    eng.units.template_weight.fill(0.0)
    eng.units.substrate_write_amount.fill(0.0)
    eng.units.chemical_emit_amount.fill(0.0)
    eng.units.requested_uptake.fill(0.0)
    eng.new_build_slots.fill(-1)
    eng.new_build_count[0] = 0
    eng._rebuild_structural_indices()
    return eng


def load_latest(root: str | os.PathLike[str]) -> M5Engine:
    root_path = Path(root)
    with open(root_path / "latest.json", encoding="utf-8-sig") as fh:
        latest = json.load(fh)
    return load_checkpoint(root_path / latest["meta_file"])


def state_digest(engine: M5Engine) -> str:
    """Byte-exact digest of all persistent M5 state used by checkpoint validation."""
    h = hashlib.sha256()
    h.update(str(int(engine.t)).encode("ascii"))
    h.update(b"A" if engine.fields.chemical_is_a else b"B")
    arrays = persistent_state_numpy(engine)
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode("utf-8"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(repr(a.shape).encode("ascii"))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()
