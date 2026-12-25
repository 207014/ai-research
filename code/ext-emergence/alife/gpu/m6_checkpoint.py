"""Exact M6 checkpoint/recovery for continuous long runs.

Only state that can affect a future M6 step (plus cumulative engineering-censorship counters)
is persisted.  Geometric contacts, junction adjacency, gradients and other step scratch are
reconstructed after load and never treated as hidden biology.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .m6_config import M6Config
from .m6_engine import M6Engine
from .m6_units import LEGACY_INERT, LEGACY_NASCENT, STRUCTURE
from . import m6_construction_kernels as buildk

FORMAT_VERSION = 5
SUPPORTED_FORMAT_VERSIONS = (1, 2, 3, 4, 5)

UNIT_FIELDS = (
    "phase","pos_x","pos_y","vel_x","vel_y","work_energy","material","pid","birth_step",
    "genome_len","genome_lo","genome_hi","state",
    # Previous-step physical outputs read by the next step.
    "surface_signal","last_junction_energy_flow","last_material_flow","interface_state",
    # Persistent budding/copy state.
    "builder_slot","builder_pid","copy_progress","copy_target_len",
    "copy_base_len","copy_struct_kind","copy_struct_pos","copy_dup_src","copy_dup_len",
    # Persistent finite-bandwidth hereditary-fragment sessions.
    "fragment_source_slot","fragment_source_pid","fragment_progress","fragment_target_len","fragment_copy_credit",
    "fragment_source_start","fragment_receiver_pos","fragment_mode","fragment_interface_kind",
    "fragment_interface_slot",
    "fragment_buffer_lo","fragment_buffer_hi",
)

FIELD_FIELDS = (
    "free_material","detrital_energy","signal_a","signal_b","persistent_substrate",
    "pump_fractional_credit",
)

JUNCTION_FIELDS = (
    "alive","a","b","strength","permeability","rest_length","last_energy_flow",
)

COUNTER_FIELDS = (
    ("construction", "pid_counter"),
    ("construction", "unit_capacity_blocked"),
    ("construction", "genome_capacity_blocked"),
    ("hgt", "genome_capacity_blocked"),
    ("contacts", "capacity_blocked"),
    ("junctions", "capacity_blocked"),
)


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _paths(root: Path, step: int) -> tuple[Path, Path]:
    stem = f"m6_checkpoint_{int(step):012d}"
    return root / f"{stem}.npz", root / f"{stem}.json"


def persistent_state_numpy(engine: M6Engine) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for name in UNIT_FIELDS:
        arrays[f"unit__{name}"] = getattr(engine.units, name).to_numpy()
    for name in FIELD_FIELDS:
        arrays[f"field__{name}"] = getattr(engine.fields, name).to_numpy()
    for name in JUNCTION_FIELDS:
        arrays[f"junction__{name}"] = getattr(engine.junctions, name).to_numpy()
    for owner_name, field_name in COUNTER_FIELDS:
        arrays[f"counter__{owner_name}__{field_name}"] = getattr(getattr(engine, owner_name), field_name).to_numpy()
    return arrays


def state_digest(engine: M6Engine) -> str:
    h = hashlib.sha256()
    h.update(str(int(engine.t)).encode("ascii"))
    h.update(b"A" if engine.fields.signal_is_a else b"B")
    for name, arr in sorted(persistent_state_numpy(engine).items()):
        a = np.ascontiguousarray(arr)
        h.update(name.encode("utf-8")); h.update(str(a.dtype).encode("ascii")); h.update(repr(a.shape).encode("ascii"))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def _validate_nonnegative_identity_state(arrays: dict[str, np.ndarray], step: int) -> None:
    """Enforce E11's non-negative 64-bit identity/time coordinate domain."""
    if int(step) < 0:
        raise ValueError("M6 step must be non-negative")
    for key in (
        "unit__pid",
        "unit__builder_pid",
        "unit__fragment_source_pid",
        "unit__birth_step",
    ):
        if key in arrays and np.any(np.asarray(arrays[key]) < 0):
            raise ValueError(f"M6 v5 identity/time field must be non-negative: {key}")


def save_checkpoint(engine: M6Engine, root: str | os.PathLike[str], *, keep: int | None = 3) -> dict[str, Any]:
    root_path = Path(root); root_path.mkdir(parents=True, exist_ok=True)
    state_path, meta_path = _paths(root_path, engine.t)
    arrays = persistent_state_numpy(engine)
    _validate_nonnegative_identity_state(arrays, int(engine.t))
    tmp = state_path.with_name(state_path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, state_path)
    sha = _sha256(state_path)
    meta = {
        "engine": "M6Engine",
        "format_version": FORMAT_VERSION,
        "step": int(engine.t),
        "config": engine.cfg.to_dict(),
        "signal_is_a": bool(engine.fields.signal_is_a),
        "state_file": state_path.name,
        "state_sha256": sha,
        "rng_contract": (
            "m6-counter64(seed,step64,pid64,channel): low/high 32-bit words are folded into "
            "the frozen 32-bit hash primitive; initialization standing variation is persisted"
        ),
    }
    _atomic_json(meta_path, meta)
    latest = {
        "engine":"M6Engine","format_version":FORMAT_VERSION,"step":int(engine.t),
        "meta_file":meta_path.name,"state_file":state_path.name,"state_sha256":sha,
    }
    _atomic_json(root_path / "latest.json", latest)
    if keep is not None and int(keep) > 0:
        metas: list[tuple[int, Path]] = []
        for p in root_path.glob("m6_checkpoint_*.json"):
            try: metas.append((int(p.stem.split("_")[-1]), p))
            except ValueError: pass
        metas.sort(); keep_steps = {s for s, _ in metas[-int(keep):]}; keep_steps.add(int(engine.t))
        for s, mp in metas:
            if s in keep_steps: continue
            sp, _ = _paths(root_path, s)
            for p in (mp, sp):
                try: p.unlink()
                except FileNotFoundError: pass
    return latest


def _clear_derived_after_load(engine: M6Engine) -> None:
    u, f, c, j, cons, hgt = (
        engine.units, engine.fields, engine.contacts, engine.junctions, engine.construction, engine.hgt
    )
    f.reset_step_buffers()
    engine.spatial.clear_derived()
    f.body_presence_raw.fill(0.0); f.body_presence.fill(0.0); f.body_presence_grad.fill(0.0)
    f.material_grad.fill(0.0); f.signal_grad.fill(0.0)
    f.pump_system_energy_added[None] = 0.0; f.pump_external_energy_draw[None] = 0.0; f.explicit_energy_dissipated[None] = 0.0
    # clear one-step compute/action scratch; preserve surface_signal/interface_state/last flows above.
    for field_name in (
        "scratch","state_delta","state_write_amount","contact_pressure","contact_signal_sum",
        "junction_signal_sum","junction_load_sum","contact_force_x","contact_force_y",
        "junction_force_x","junction_force_y","force_x","force_y","material_transport",
        "material_convert","signal_emit","substrate_write","junction_affinity","junction_energy_potential",
        "material_potential","interface_barrier","surface_work","build_effort","build_offset_x",
        "build_offset_y","build_matter_allocation","template_weight","fragment_potential",
        "fragment_permeability","detrital_energy_uptake","transport_request_micro","transport_actual_micro",
        "conversion_request_micro","conversion_actual_micro","detrital_request","detrital_actual",
    ):
        getattr(u, field_name).fill(0)
    c.count[0] = 0; c.a.fill(-1); c.b.fill(-1); c.distance.fill(0.0); c.overlap.fill(0.0)
    c.permeability.fill(0.0); c.desired_material_flow.fill(0); c.actual_material_flow.fill(0); c.donor_demand.fill(0)
    c.pair_count.fill(0); c.pair_offset.fill(0)
    cons.build_request_material.fill(0); cons.build_actual_material.fill(0); cons.builder_demand.fill(0); cons.builder_total_demand.fill(0)
    hgt.candidate_source.fill(-1); hgt.candidate_source_pid.fill(0); hgt.candidate_kind.fill(0)
    hgt.candidate_slot.fill(-1); hgt.candidate_drive.fill(0.0)
    buildk.rebuild_step_slot_index(
        u.phase, u.active_slots, u.active_count, cons.free_units, cons.free_count, u.N
    )
    engine._rebuild_junction_index()


def _restore_field_prefix(field, saved: np.ndarray) -> None:
    """Restore an old persistent field into an equal-or-larger engineering allocation.

    Extra capacity keeps the freshly constructed field defaults (EMPTY slots, -1 sentinel
    references, zeroed material, etc.).  This lets storage grow without creating biology.
    """
    saved = np.ascontiguousarray(saved)
    current = field.to_numpy()
    if current.shape == saved.shape:
        # Always restore through the current field dtype. This makes checkpoint migrations
        # such as v1 int32 PID -> v2 int64 PID explicit instead of relying on backend-specific
        # implicit dtype conversion in Taichi.from_numpy().
        current[...] = saved
        field.from_numpy(np.ascontiguousarray(current))
        return
    if current.ndim != saved.ndim or any(s > c for s, c in zip(saved.shape, current.shape)):
        raise ValueError(f"checkpoint field shape cannot expand {saved.shape} -> {current.shape}")
    slices = tuple(slice(0, int(s)) for s in saved.shape)
    current[slices] = saved
    field.from_numpy(np.ascontiguousarray(current))


def load_checkpoint(
    meta_path: str | os.PathLike[str],
    *,
    capacity_overrides: dict[str, int] | None = None,
) -> M6Engine:
    meta_path = Path(meta_path)
    with open(meta_path, encoding="utf-8-sig") as fh: meta = json.load(fh)
    if meta.get("engine") != "M6Engine": raise ValueError(f"不是 M6 checkpoint: {meta.get('engine')!r}")
    format_version = int(meta.get("format_version", -1))
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError("不支持的 M6 checkpoint format_version")
    checkpoint_step = int(meta.get("step", -1))
    if checkpoint_step < 0:
        raise ValueError("M6 checkpoint step must be non-negative")
    state_path = meta_path.parent / meta["state_file"]
    actual = _sha256(state_path)
    if actual != meta.get("state_sha256"): raise IOError("M6 checkpoint SHA256 不匹配")
    cfg_data = dict(meta["config"])
    if capacity_overrides:
        for key in ("n_max", "max_contacts", "max_junctions"):
            if key not in capacity_overrides:
                continue
            old = int(cfg_data[key]); new = int(capacity_overrides[key])
            if new < old:
                raise ValueError(f"engineering capacity cannot shrink: {key} {old}->{new}")
            cfg_data[key] = new
    cfg = M6Config.from_dict(cfg_data)
    eng = M6Engine(cfg, seed_ancestor_program=False, standing_variation=False)
    with np.load(state_path, allow_pickle=False) as data:
        for name in UNIT_FIELDS:
            key = f"unit__{name}"
            if key in data:
                saved = np.asarray(data[key])
                if name in ("pid", "birth_step"):
                    if np.any(saved < 0):
                        raise ValueError(f"M6 checkpoint contains negative identity/time field: {key}")
                elif name in ("builder_pid", "fragment_source_pid"):
                    if format_version < 5:
                        # E11-v5 migration: old formats used negative i64 relation sentinels.
                        # Relation validity already lives in builder/source slot + mode fields,
                        # so normalize only that representation boundary into the new domain.
                        saved = np.asarray(saved, dtype=np.int64).copy()
                        saved[saved < 0] = 0
                    elif np.any(saved < 0):
                        raise ValueError(f"M6 v5 checkpoint contains negative relation PID: {key}")
                _restore_field_prefix(getattr(eng.units, name), saved)
            elif name == "birth_step" and format_version < 4:
                old_age_key = "unit__age"
                if old_age_key not in data:
                    raise KeyError(f"M6 checkpoint missing required field {old_age_key}")
                old_age = np.asarray(data[old_age_key], dtype=np.int64)
                birth_step = np.maximum(np.int64(0), np.int64(checkpoint_step) - old_age)
                _restore_field_prefix(eng.units.birth_step, birth_step)
            elif name == "fragment_copy_credit" and format_version < 3:
                # v1/v2 had no fractional HGT information state. E13 starts migrated open
                # sessions with zero accumulated credit; all other session identity/progress
                # fields retain their exact checkpoint values.
                eng.units.fragment_copy_credit.fill(0.0)
            else:
                raise KeyError(f"M6 checkpoint missing required field {key}")
        for name in FIELD_FIELDS:
            _restore_field_prefix(getattr(eng.fields, name), data[f"field__{name}"])
        for name in JUNCTION_FIELDS:
            _restore_field_prefix(getattr(eng.junctions, name), data[f"junction__{name}"])
        for owner_name, field_name in COUNTER_FIELDS:
            _restore_field_prefix(
                getattr(getattr(eng, owner_name), field_name),
                data[f"counter__{owner_name}__{field_name}"],
            )
    if format_version == 1:
        # Checkpoint-v1 encoded lifecycle labels in phase. In the occupancy-only model, any old
        # material-bearing NASCENT/INERT slot is simply a STRUCTURE; construction relation state
        # is already persisted independently in builder/copy fields.
        phase = eng.units.phase.to_numpy()
        phase[(phase == LEGACY_NASCENT) | (phase == LEGACY_INERT)] = STRUCTURE
        eng.units.phase.from_numpy(phase)
    eng.fields.signal_is_a = bool(meta["signal_is_a"])
    eng.t = checkpoint_step
    _clear_derived_after_load(eng)
    if format_version >= 5:
        _validate_nonnegative_identity_state(persistent_state_numpy(eng), int(eng.t))
    return eng


def load_latest(
    root: str | os.PathLike[str],
    *,
    capacity_overrides: dict[str, int] | None = None,
) -> M6Engine:
    root_path = Path(root)
    with open(root_path / "latest.json", encoding="utf-8-sig") as fh: latest = json.load(fh)
    return load_checkpoint(
        root_path / latest["meta_file"],
        capacity_overrides=capacity_overrides,
    )
