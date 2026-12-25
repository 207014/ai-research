"""Exact CNO checkpoint/recovery with storage-only capacity growth."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .cno_config import CNOConfig
from .cno_engine import CNOEngine, MAX_COORDINATE_I64
from . import cno_kernels as ck

FORMAT_VERSION = 2
SUPPORTED_FORMAT_VERSIONS = (1, 2)

UNIT_PERSISTENT_FIELDS = (
    "phase", "pid", "birth_step", "pos_x", "pos_y", "vel_x", "vel_y",
    "work_energy", "material", "order_micro", "order_decay_credit", "decompose_credit",
    "genome_len", "genome_lo", "genome_hi", "pc", "cycle_fraction",
    "work_register", "long_memory", "junction_surface_signal",
    "repro_progress", "repro_target_len", "repro_base_len", "repro_start_step",
    "repro_fidelity_level",
    "repro_struct_kind", "repro_struct_pos", "repro_dup_src",
    "repro_child_fraction", "repro_offset_x", "repro_offset_y",
    "repro_buffer_lo", "repro_buffer_hi",
    "pid_counter_lo", "pid_counter_hi",
)

JUNCTION_PERSISTENT_FIELDS = (
    "alive", "a", "b", "a_pid", "b_pid", "order_micro", "decay_credit",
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
    stem = f"cno_checkpoint_{int(step):012d}"
    return root / f"{stem}.npz", root / f"{stem}.json"


def persistent_state_numpy(engine: CNOEngine) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in UNIT_PERSISTENT_FIELDS:
        out[f"unit__{name}"] = getattr(engine.units, name).to_numpy()
    for name in JUNCTION_PERSISTENT_FIELDS:
        out[f"junction__{name}"] = getattr(engine.junctions, name).to_numpy()
    out["field__free_material"] = engine.fields.free_material.to_numpy()
    out["field__signal_current"] = engine.fields.signal_current().to_numpy()
    out["field__thermal_current"] = engine.fields.thermal_current().to_numpy()
    out["field__pump_credit"] = engine.fields.pump_credit.to_numpy()
    # Audit state does not affect biology and is excluded from state_digest(), but it must be
    # covered by the checkpoint payload SHA so an exact restart cannot silently change the
    # historical energy boundary integral.
    out["audit__cumulative_external_pump_energy_in"] = np.asarray(
        engine.fields.cumulative_external_pump_energy_in.to_numpy(), dtype=np.float64
    )
    out["audit__cumulative_external_thermal_energy_out"] = np.asarray(
        engine.fields.cumulative_external_thermal_energy_out.to_numpy(), dtype=np.float64
    )
    return out


def state_digest(engine: CNOEngine) -> str:
    """Hash logical scientific state, excluding tail engineering allocation and audit counters."""
    h = hashlib.sha256()
    h.update(str(int(engine.t)).encode("ascii"))
    cfg = engine.cfg.to_dict()
    for key in ("n_max", "genome_max_instructions", "working_registers", "max_junctions", "steps"):
        cfg.pop(key, None)
    h.update(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    u = engine.units
    phase = u.phase.to_numpy()
    occupied = np.flatnonzero(phase == 1).astype(np.int32)
    h.update(b"occupied_slots")
    h.update(occupied.tobytes(order="C"))
    scalar_fields = ("pid_counter_lo", "pid_counter_hi")
    for name in scalar_fields:
        a = np.ascontiguousarray(getattr(u, name).to_numpy())
        h.update(name.encode("ascii")); h.update(a.tobytes(order="C"))

    per_slot_fields = (
        "pid", "birth_step", "pos_x", "pos_y", "vel_x", "vel_y", "work_energy",
        "material", "order_micro", "order_decay_credit", "decompose_credit",
        "genome_len", "pc", "cycle_fraction", "junction_surface_signal",
        "repro_progress", "repro_target_len", "repro_base_len", "repro_start_step",
        "repro_fidelity_level",
        "repro_struct_kind", "repro_struct_pos", "repro_dup_src",
        "repro_child_fraction", "repro_offset_x", "repro_offset_y",
    )
    for name in per_slot_fields:
        a = np.ascontiguousarray(getattr(u, name).to_numpy()[occupied])
        h.update(name.encode("ascii")); h.update(str(a.dtype).encode("ascii")); h.update(a.tobytes(order="C"))

    genome_lo = u.genome_lo.to_numpy(); genome_hi = u.genome_hi.to_numpy(); memory = u.long_memory.to_numpy()
    work_register = u.work_register.to_numpy(); order = u.order_micro.to_numpy()
    buffer_lo = u.repro_buffer_lo.to_numpy(); buffer_hi = u.repro_buffer_hi.to_numpy()
    lengths = u.genome_len.to_numpy(); progress = u.repro_progress.to_numpy()
    for p in occupied.tolist():
        L = max(0, int(lengths[p]))
        P = max(0, int(progress[p]))
        R = engine.cfg.working_register_capacity_slots(int(order[p]))
        if R > u.R:
            raise ValueError("scientific state requires working-register storage beyond current allocation")
        h.update(b"carrier_program")
        # repro_target_len is already hashed as per-slot metadata.  Only the physically written
        # buffer prefix is scientific state; target tail storage is neither written nor causal.
        h.update(np.asarray([p, L, P, R], dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(work_register[p, :R]).tobytes())
        h.update(np.ascontiguousarray(genome_lo[p, :L]).tobytes())
        h.update(np.ascontiguousarray(genome_hi[p, :L]).tobytes())
        h.update(np.ascontiguousarray(memory[p, :L]).tobytes())
        h.update(np.ascontiguousarray(buffer_lo[p, :P]).tobytes())
        h.update(np.ascontiguousarray(buffer_hi[p, :P]).tobytes())

    # Edge slots are engineering storage.  Scientific junction identity is the canonical
    # endpoint-PID pair plus its future-relevant interface order/decay state.
    j = engine.junctions
    alive = j.alive.to_numpy() != 0
    a_pid = j.a_pid.to_numpy(); b_pid = j.b_pid.to_numpy()
    edge_order = j.order_micro.to_numpy(); decay_credit = j.decay_credit.to_numpy()
    records: list[tuple[int, int, int, float]] = []
    for e in np.flatnonzero(alive).tolist():
        pa = int(a_pid[e]); pb = int(b_pid[e])
        if pb < pa:
            pa, pb = pb, pa
        records.append((pa, pb, int(edge_order[e]), float(np.float32(decay_credit[e]))))
    records.sort(key=lambda r: (r[0], r[1]))
    h.update(b"junction_records")
    h.update(np.asarray([len(records)], dtype=np.int64).tobytes())
    for pa, pb, order_micro, credit in records:
        h.update(np.asarray([pa, pb, order_micro], dtype=np.int64).tobytes())
        h.update(np.asarray([credit], dtype=np.float32).tobytes())

    for name, a in (
        ("free_material", engine.fields.free_material.to_numpy()),
        ("signal", engine.fields.signal_current().to_numpy()),
        ("thermal", engine.fields.thermal_current().to_numpy()),
        ("pump_credit", engine.fields.pump_credit.to_numpy()),
    ):
        arr = np.ascontiguousarray(a)
        h.update(name.encode("ascii")); h.update(str(arr.dtype).encode("ascii")); h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def _validate_persistent(engine: CNOEngine, arrays: dict[str, np.ndarray] | None = None) -> None:
    if not (0 <= int(engine.t) <= MAX_COORDINATE_I64):
        raise ValueError("CNO step must lie in non-negative signed-i64 coordinate domain")
    if arrays is None:
        arrays = persistent_state_numpy(engine)
    for key in ("unit__pid", "unit__birth_step", "unit__repro_start_step"):
        if np.any(np.asarray(arrays[key]) < 0):
            raise ValueError(f"CNO non-negative coordinate violated: {key}")
    phase = np.asarray(arrays["unit__phase"])
    if np.any((phase != 0) & (phase != 1)):
        raise ValueError("CNO runtime phase must be EMPTY/STRUCTURE only")
    material = np.asarray(arrays["unit__material"], dtype=np.int64)
    q = material.sum(axis=1)
    order = np.asarray(arrays["unit__order_micro"], dtype=np.int64)
    if np.any(material < 0) or np.any(order < 0) or np.any(order > q):
        raise ValueError("CNO material/order invariant violated")
    if np.any((phase == 0) != (q == 0)) or np.any((phase == 1) != (q > 0)):
        raise ValueError("CNO occupancy invariant violated")
    active_pid = np.asarray(arrays["unit__pid"], dtype=np.int64)[phase == 1]
    if np.unique(active_pid).size != active_pid.size:
        raise ValueError("duplicate active PID")
    lo = int(np.asarray(arrays["unit__pid_counter_lo"]).reshape(-1)[0])
    hi = int(np.asarray(arrays["unit__pid_counter_hi"]).reshape(-1)[0])
    next_pid = (hi << 32) | lo
    if next_pid > (1 << 63):
        raise ValueError("next-PID counter exceeds terminal 2^63 sentinel")
    if active_pid.size and any(int(v) >= next_pid for v in active_pid.tolist()):
        raise ValueError("active PID must be below monotone next-PID counter")
    genome_len = np.asarray(arrays["unit__genome_len"], dtype=np.int64)
    progress = np.asarray(arrays["unit__repro_progress"], dtype=np.int64)
    target = np.asarray(arrays["unit__repro_target_len"], dtype=np.int64)
    base_len = np.asarray(arrays["unit__repro_base_len"], dtype=np.int64)
    fidelity = np.asarray(arrays["unit__repro_fidelity_level"], dtype=np.int64)
    if np.any(genome_len < 0):
        raise ValueError("negative genome length")
    if np.any(genome_len > int(engine.cfg.genome_max_instructions)):
        raise ValueError("genome length exceeds current engineering allocation")
    if np.any(progress < 0) or np.any(target < 0) or np.any(base_len < 0):
        raise ValueError("negative reproduction heredity coordinate")
    if np.any(progress > target):
        raise ValueError("reproduction progress exceeds target")
    if np.any(progress > int(engine.cfg.genome_max_instructions)):
        raise ValueError("written reproduction buffer exceeds current engineering allocation")
    if np.any(fidelity < 0) or np.any(fidelity > 32):
        raise ValueError("reproduction fidelity level must lie in [0,32]")
    if np.any((target <= 0) & (fidelity != 0)):
        raise ValueError("closed reproduction session retains fidelity metadata")
    # target_len is metadata and may legally be one instruction beyond the current allocation;
    # only a physically permitted write beyond allocation is engineering censorship.
    work_register = np.asarray(arrays["unit__work_register"], dtype=np.float32)
    long_memory = np.asarray(arrays["unit__long_memory"], dtype=np.float32)
    for p in np.flatnonzero(phase == 1):
        hcap = engine.cfg.hereditary_capacity_slots(int(order[p]))
        if int(genome_len[p]) + int(progress[p]) > hcap:
            raise ValueError("hereditary state exceeds O-derived physical substrate")
        o_mass = np.float32(order[p]) / np.float32(engine.cfg.material_scale)
        r_access = engine.cfg.working_register_capacity_slots(int(order[p]))
        if r_access > int(engine.cfg.working_registers):
            raise ValueError("O-derived working-memory hardware exceeds engineering allocation")
        m_access = min(
            int(genome_len[p]),
            max(0, int(np.floor(np.float32(engine.cfg.long_memory_slots_per_order_mass) * o_mass))),
        )
        if np.any(np.abs(work_register[p, r_access:]) > 1e-7):
            raise ValueError("working-memory state exists outside current O hardware")
        if np.any(np.abs(long_memory[p, m_access:int(genome_len[p])]) > 1e-7):
            raise ValueError("long-memory state exists outside current O hardware")

    alive = np.asarray(arrays["junction__alive"]) != 0
    ja = np.asarray(arrays["junction__a"], dtype=np.int64)
    jb = np.asarray(arrays["junction__b"], dtype=np.int64)
    jo = np.asarray(arrays["junction__order_micro"], dtype=np.int64)
    incident = np.zeros(phase.shape[0], dtype=np.int64)
    for edge in np.flatnonzero(alive):
        p = int(ja[edge]); qslot = int(jb[edge])
        if not (0 <= p < phase.shape[0] and 0 <= qslot < phase.shape[0]) or p == qslot:
            raise ValueError("invalid junction endpoint in persistent state")
        if int(jo[edge]) <= 0 or int(jo[edge]) > int(engine.cfg.junction_order_scale):
            raise ValueError("junction order outside physical range")
        incident[p] += int(jo[edge])
        incident[qslot] += int(jo[edge])
    for p in np.flatnonzero(phase == 1):
        acap = engine.cfg.junction_anchor_capacity_micro(int(order[p]))
        if int(incident[p]) > acap:
            raise ValueError("junction state exceeds O-derived endpoint anchor substrate")


def save_checkpoint(engine: CNOEngine, root: str | os.PathLike[str], *, keep: int | None = 3) -> dict[str, Any]:
    if engine.transition_rejected_reason is not None:
        raise ValueError("cannot checkpoint a rejected CNO transition")
    engine.assert_host_invariants()
    root_path = Path(root); root_path.mkdir(parents=True, exist_ok=True)
    arrays = persistent_state_numpy(engine)
    _validate_persistent(engine, arrays)
    state_path, meta_path = _paths(root_path, int(engine.t))
    tmp = state_path.with_name(state_path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, state_path)
    sha = _sha256(state_path)
    meta = {
        "engine": "CNOEngine",
        "format_version": FORMAT_VERSION,
        "step": int(engine.t),
        "config": engine.cfg.to_dict(),
        "state_file": state_path.name,
        "state_sha256": sha,
        "cumulative_external_pump_energy_in": float(engine.fields.cumulative_external_pump_energy_in[None]),
        "cumulative_external_thermal_energy_out": float(engine.fields.cumulative_external_thermal_energy_out[None]),
    }
    _atomic_json(meta_path, meta)
    latest = {
        "engine": "CNOEngine", "format_version": FORMAT_VERSION, "step": int(engine.t),
        "meta_file": meta_path.name, "state_file": state_path.name, "state_sha256": sha,
    }
    _atomic_json(root_path / "latest.json", latest)
    if keep is not None and int(keep) > 0:
        metas: list[tuple[int, Path]] = []
        for p in root_path.glob("cno_checkpoint_*.json"):
            try:
                metas.append((int(p.stem.split("_")[-1]), p))
            except ValueError:
                pass
        metas.sort()
        keep_steps = {s for s, _ in metas[-int(keep):]}; keep_steps.add(int(engine.t))
        for s, mp in metas:
            if s in keep_steps:
                continue
            sp, _ = _paths(root_path, s)
            for p in (mp, sp):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
    return latest


def _restore_prefix(field, saved: np.ndarray) -> None:
    saved = np.ascontiguousarray(saved)
    current = field.to_numpy()
    if saved.ndim != current.ndim or any(s > c for s, c in zip(saved.shape, current.shape)):
        raise ValueError(f"checkpoint field cannot restore {saved.shape} into {current.shape}")
    slices = tuple(slice(0, int(s)) for s in saved.shape)
    current[slices] = saved
    field.from_numpy(np.ascontiguousarray(current))


def _clear_derived_after_load(engine: CNOEngine) -> None:
    u, f = engine.units, engine.fields
    # These values have no causal persistence at a step boundary.
    for name in (
        "local_heat", "executed_instructions", "request_move_x", "request_move_y",
        "request_transport", "request_conversion", "request_signal", "request_junction_signal",
        "request_junction_affinity", "junction_input", "junction_strength_sum",
        "junction_order_sum_micro", "junction_target_slot", "junction_growth_proposal_micro",
        "junction_growth_demand_micro", "request_repair",
        "request_reproduce", "request_repro_offset_x", "request_repro_offset_y",
        "request_child_fraction", "transport_request_micro", "transport_actual_micro",
        "conversion_request_micro", "conversion_actual_micro",
    ):
        getattr(u, name).fill(0)
    u.junction_target_slot.fill(-1)
    # Engineering censorship detectors are process-local instrumentation, not world state.
    u.unit_capacity_blocked.fill(0)
    u.genome_capacity_blocked.fill(0)
    u.work_register_capacity_blocked.fill(0)
    u.pid_domain_exhausted.fill(0)
    engine.junctions.capacity_blocked.fill(0)
    f.free_grad.fill(0.0); f.transport_demand.fill(0)
    f.signal_delta.fill(0.0); f.signal_grad.fill(0.0)
    f.signal_next().fill(0.0)
    f.thermal_next().fill(0.0)
    f.external_pump_energy_in[None] = 0.0
    f.external_thermal_energy_out[None] = 0.0
    ck.rebuild_slot_index(u.phase, u.active_slots, u.active_count, u.free_slots, u.free_count, u.N)


def load_checkpoint(
    meta_path: str | os.PathLike[str], *, capacity_overrides: dict[str, int] | None = None,
) -> CNOEngine:
    meta_path = Path(meta_path)
    with open(meta_path, encoding="utf-8-sig") as fh:
        meta = json.load(fh)
    version = int(meta.get("format_version", -1))
    if meta.get("engine") != "CNOEngine" or version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError("not a supported CNO checkpoint")
    step = int(meta.get("step", -1))
    if step < 0:
        raise ValueError("negative CNO checkpoint step")
    state_path = meta_path.parent / str(meta["state_file"])
    if _sha256(state_path) != meta.get("state_sha256"):
        raise IOError("CNO checkpoint SHA256 mismatch")

    cfg_data = dict(meta["config"])
    if capacity_overrides:
        for key in ("n_max", "genome_max_instructions", "working_registers", "max_junctions"):
            if key not in capacity_overrides:
                continue
            old = int(cfg_data[key]); new = int(capacity_overrides[key])
            if new < old:
                raise ValueError(f"engineering capacity cannot shrink: {key} {old}->{new}")
            cfg_data[key] = new
    engine = CNOEngine(CNOConfig.from_dict(cfg_data), seed_ancestor=False)
    with np.load(state_path, allow_pickle=False) as data:
        saved_pid_counter_lo = None
        saved_pid_counter_hi = None
        for name in UNIT_PERSISTENT_FIELDS:
            if version < 2 and name == "repro_fidelity_level":
                # v1 used fixed external mutation rates.  Its exact session-equivalent state in
                # the v2 replication law is fidelity level zero.
                engine.units.repro_fidelity_level.fill(0)
                continue
            saved = np.asarray(data[f"unit__{name}"])
            if name == "pid_counter_lo":
                saved_pid_counter_lo = int(saved.reshape(-1)[0])
            elif name == "pid_counter_hi":
                saved_pid_counter_hi = int(saved.reshape(-1)[0])
            else:
                _restore_prefix(getattr(engine.units, name), saved)
        if saved_pid_counter_lo is None or saved_pid_counter_hi is None:
            raise ValueError("checkpoint missing next-PID counter halves")
        engine.units.set_pid_counter_host(
            (saved_pid_counter_hi << 32) | saved_pid_counter_lo
        )
        for name in JUNCTION_PERSISTENT_FIELDS:
            _restore_prefix(getattr(engine.junctions, name), np.asarray(data[f"junction__{name}"]))
        _restore_prefix(engine.fields.free_material, np.asarray(data["field__free_material"]))
        # Canonicalize logical current fields into A.  Buffer identity is not biology.
        engine.fields.signal_a.fill(0.0); engine.fields.signal_b.fill(0.0)
        engine.fields.thermal_a.fill(0.0); engine.fields.thermal_b.fill(0.0)
        _restore_prefix(engine.fields.signal_a, np.asarray(data["field__signal_current"]))
        _restore_prefix(engine.fields.thermal_a, np.asarray(data["field__thermal_current"]))
        _restore_prefix(engine.fields.pump_credit, np.asarray(data["field__pump_credit"]))
        # Taichi scalar fields have logical shape=(), while the Vulkan backend serializes
        # scalar to_numpy() as one element.  Restore the scalar value explicitly instead of
        # pretending it is an ordinary shaped field; audit remains SHA-protected by the NPZ.
        engine.fields.cumulative_external_pump_energy_in[None] = float(
            np.asarray(data["audit__cumulative_external_pump_energy_in"], dtype=np.float64).reshape(-1)[0]
        )
        engine.fields.cumulative_external_thermal_energy_out[None] = float(
            np.asarray(data["audit__cumulative_external_thermal_energy_out"], dtype=np.float64).reshape(-1)[0]
        )
    engine.fields.signal_is_a = True
    engine.fields.thermal_is_a = True
    engine.t = step
    engine.expected_material_micro = int(engine.cfg.total_material_micro())
    _clear_derived_after_load(engine)
    _validate_persistent(engine)
    engine.assert_host_invariants()
    return engine


def load_latest(
    root: str | os.PathLike[str], *, capacity_overrides: dict[str, int] | None = None,
) -> CNOEngine:
    root_path = Path(root)
    with open(root_path / "latest.json", encoding="utf-8-sig") as fh:
        latest = json.load(fh)
    return load_checkpoint(root_path / latest["meta_file"], capacity_overrides=capacity_overrides)
