"""Observer-only M5 snapshots compatible with the existing single-window live viewer.

No observer-derived connected-component id is ever written back to M5Engine.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .m5_units import ACTIVE, EMPTY, NASCENT
from .preview import (
    MOTION_FORMAT_VERSION,
    PREVIEW_FIELD_MAX,
    PREVIEW_FORMAT_VERSION,
    _atomic_json,
    _preview_field,
)


def _observer_json_best_effort(path: Path, obj: dict[str, Any]) -> bool:
    """Publish an observer pointer without ever killing the simulation on Windows file locks.

    Observer metadata is disposable. If the viewer happens to hold the old JSON open, retry briefly;
    if Windows still refuses the replace, keep the previous pointer and let the next observer frame
    try again. Physics must never depend on the viewer releasing a file handle.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    import json

    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    for _ in range(8):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(0.002)
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


def _prune_observer_generations(root: Path, pattern: str, *, keep: int = 4) -> None:
    """Bound observer disk use; a frame currently held by the viewer is simply skipped."""
    files = sorted(root.glob(pattern), key=lambda p: p.name)
    for path in files[:-max(1, int(keep))]:
        try:
            path.unlink()
        except OSError:
            # Windows may keep the file open in the viewer. It is harmless and can be pruned later.
            pass


def _component_labels(pids: np.ndarray, bond_a_pid: np.ndarray, bond_b_pid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Observer-only deterministic bond connected components.

    Component id is the minimum PID in the component, so it is stable under snapshot ordering.
    """
    pids = np.asarray(pids, dtype=np.int64)
    index = {int(pid): i for i, pid in enumerate(pids)}
    parent = np.arange(len(pids), dtype=np.int32)

    def find(i: int) -> int:
        while int(parent[i]) != i:
            parent[i] = parent[int(parent[i])]
            i = int(parent[i])
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri == rj:
            return
        # deterministic root choice by smaller PID
        if int(pids[ri]) <= int(pids[rj]):
            parent[rj] = ri
        else:
            parent[ri] = rj

    for a, b in zip(np.asarray(bond_a_pid), np.asarray(bond_b_pid)):
        ia = index.get(int(a)); ib = index.get(int(b))
        if ia is not None and ib is not None:
            union(ia, ib)

    roots = np.asarray([find(i) for i in range(len(pids))], dtype=np.int32)
    comp_id = np.asarray([int(pids[int(r)]) for r in roots], dtype=np.int64)
    counts: dict[int, int] = {}
    for cid in comp_id:
        counts[int(cid)] = counts.get(int(cid), 0) + 1
    comp_size = np.asarray([counts[int(cid)] for cid in comp_id], dtype=np.int32)
    return comp_id, comp_size


def _alive_bond_arrays(engine) -> dict[str, np.ndarray]:
    alive = engine.bonds.alive.to_numpy().astype(bool)
    a_slot = engine.bonds.a.to_numpy()[alive].astype(np.int32, copy=False)
    b_slot = engine.bonds.b.to_numpy()[alive].astype(np.int32, copy=False)
    pid = engine.units.pid.to_numpy().astype(np.int64)
    valid = (a_slot >= 0) & (b_slot >= 0)
    a_slot = a_slot[valid]; b_slot = b_slot[valid]
    return {
        "bond_a_pid": pid[a_slot].astype(np.int64, copy=False),
        "bond_b_pid": pid[b_slot].astype(np.int64, copy=False),
        "bond_strength": engine.bonds.strength.to_numpy()[alive][valid].astype(np.float32, copy=False),
        "bond_rest_length": engine.bonds.rest_length.to_numpy()[alive][valid].astype(np.float32, copy=False),
        "bond_last_flow": engine.bonds.last_flow.to_numpy()[alive][valid].astype(np.float32, copy=False),
    }


def _m5_stats(engine, idx: np.ndarray, genome_len: np.ndarray, bonds: dict[str, np.ndarray], comp_id: np.ndarray) -> dict[str, Any]:
    phase = engine.units.phase.to_numpy()
    active = int(np.count_nonzero(phase == ACTIVE))
    nascent = int(np.count_nonzero(phase == NASCENT))
    lengths = genome_len[idx]
    caps = engine.capacity_counters_host()
    if lengths.size:
        lo, med, hi = int(lengths.min()), float(np.median(lengths)), int(lengths.max())
    else:
        lo = med = hi = None
    return {
        "活动单元": active,
        "构造中单元": nascent,
        "连接数": int(len(bonds["bond_a_pid"])),
        "连通分量": int(len(np.unique(comp_id))) if comp_id.size else 0,
        "自由物质量子": int(engine.fields.free_matter.to_numpy().astype(np.int64).sum(dtype=np.int64)),
        "基因最短": lo,
        "基因中位": med,
        "基因最长": hi,
        "单元容量截断": int(caps["unit"]),
        "基因容量截断": int(caps["genome"]),
        "连接容量截断": int(caps["bond"]),
    }


def write_m5_preview_snapshot(
    engine,
    world_dir: str | os.PathLike[str],
    *,
    world_id: str,
    display_name: str,
    extra_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(world_dir); root.mkdir(parents=True, exist_ok=True)
    u, f = engine.units, engine.fields
    phase_all = u.phase.to_numpy().astype(np.int8)
    idx = np.flatnonzero(phase_all != EMPTY)
    genome_len_all = u.genome_len.to_numpy().astype(np.int32)
    bonds = _alive_bond_arrays(engine)
    visible_pids = u.pid.to_numpy()[idx].astype(np.int64, copy=False)
    comp_id, comp_size = _component_labels(visible_pids, bonds["bond_a_pid"], bonds["bond_b_pid"])

    arrays: dict[str, np.ndarray] = {
        "x": u.pos_x.to_numpy()[idx].astype(np.float32, copy=False),
        "y": u.pos_y.to_numpy()[idx].astype(np.float32, copy=False),
        "energy": u.energy.to_numpy()[idx].astype(np.float32, copy=False),
        "vx": u.vel_x.to_numpy()[idx].astype(np.float32, copy=False),
        "vy": u.vel_y.to_numpy()[idx].astype(np.float32, copy=False),
        "pid": visible_pids,
        "age": u.age.to_numpy()[idx].astype(np.int32, copy=False),
        "phase": phase_all[idx].astype(np.int8, copy=False),
        # Compatibility color channel only: 0=ACTIVE, 1=NASCENT. It is not species/marker identity.
        "marker": (phase_all[idx] - 1).astype(np.int16, copy=False),
        "genome_len": genome_len_all[idx].astype(np.int16, copy=False),
        "genome_lo": u.genome_lo.to_numpy()[idx].astype(np.uint32, copy=False),
        "genome_hi": u.genome_hi.to_numpy()[idx].astype(np.uint32, copy=False),
        "program_state": u.state.to_numpy()[idx].astype(np.float32, copy=False),
        "surface_signal": u.surface_signal.to_numpy()[idx].astype(np.float32, copy=False),
        "last_bond_net_flow": u.last_bond_net_flow.to_numpy()[idx].astype(np.float32, copy=False),
        "bond_load_sum": u.bond_load_sum.to_numpy()[idx].astype(np.float32, copy=False),
        "bond_affinity": u.bond_affinity.to_numpy()[idx].astype(np.float32, copy=False),
        "bond_energy_potential": u.bond_energy_potential.to_numpy()[idx].astype(np.float32, copy=False),
        "build_effort": u.build_effort.to_numpy()[idx].astype(np.float32, copy=False),
        "build_offset_x": u.build_offset_x.to_numpy()[idx].astype(np.float32, copy=False),
        "build_offset_y": u.build_offset_y.to_numpy()[idx].astype(np.float32, copy=False),
        "template_weight": u.template_weight.to_numpy()[idx].astype(np.float32, copy=False),
        "builder_pid": u.builder_pid.to_numpy()[idx].astype(np.int64, copy=False),
        "copy_progress": u.copy_progress.to_numpy()[idx].astype(np.int16, copy=False),
        "copy_target_len": u.copy_target_len.to_numpy()[idx].astype(np.int16, copy=False),
        "component_id": comp_id,
        "component_size": comp_size,
        **bonds,
    }

    resource, stride = _preview_field(f.resource.to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    damage, stride2 = _preview_field(f.damage.to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    chemical, stride3 = _preview_field(f.chemical_current().to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    substrate, stride4 = _preview_field(f.persistent_substrate.to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    matter, stride5 = _preview_field(f.free_matter.to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    if len({stride, stride2, stride3, stride4, stride5}) != 1:
        raise AssertionError("M5 观察场降采样步长不一致")
    arrays.update({
        "resource": resource,
        "damage": damage,
        "marker_field": chemical,
        "persistent_substrate": substrate,
        "free_matter": matter,
    })

    # M5 uses immutable generation files. Never replace an NPZ that the live viewer may currently
    # have open; Windows rejects that operation and used to terminate the simulation.
    generation = f"{int(engine.t):012d}_{time.time_ns()}"
    state_path = root / f"preview_{generation}.npz"
    with open(state_path, "wb") as fh:
        np.savez(fh, **arrays); fh.flush(); os.fsync(fh.fileno())

    stats = _m5_stats(engine, idx, genome_len_all, bonds, comp_id)
    if extra_stats: stats.update(extra_stats)
    meta = {
        "format_version": PREVIEW_FORMAT_VERSION,
        "engine": "M5Engine",
        "world_id": str(world_id), "display_name": str(display_name),
        "step": int(engine.t), "seed": int(engine.cfg.seed), "world_grid": int(engine.cfg.grid),
        "unit_radius": float(engine.cfg.unit_radius),
        "field_stride": int(stride), "field_shape": [int(resource.shape[-2]), int(resource.shape[-1])],
        "population": int(idx.size), "stats": stats, "state_file": state_path.name,
        "observer_only": True,
    }
    _observer_json_best_effort(root / "latest.json", meta)
    _prune_observer_generations(root, "preview_*.npz", keep=4)
    return meta


def write_m5_motion_snapshot(engine, world_dir: str | os.PathLike[str]) -> dict[str, Any]:
    root = Path(world_dir); root.mkdir(parents=True, exist_ok=True)
    u = engine.units
    phase_all = u.phase.to_numpy().astype(np.int8)
    idx = np.flatnonzero(phase_all != EMPTY)
    bonds = _alive_bond_arrays(engine)
    arrays = {
        "format_version": np.asarray([MOTION_FORMAT_VERSION], dtype=np.int16),
        "step": np.asarray([int(engine.t)], dtype=np.int64),
        "x": u.pos_x.to_numpy()[idx].astype(np.float32, copy=False),
        "y": u.pos_y.to_numpy()[idx].astype(np.float32, copy=False),
        "vx": u.vel_x.to_numpy()[idx].astype(np.float32, copy=False),
        "vy": u.vel_y.to_numpy()[idx].astype(np.float32, copy=False),
        "energy": u.energy.to_numpy()[idx].astype(np.float32, copy=False),
        "pid": u.pid.to_numpy()[idx].astype(np.int64, copy=False),
        "phase": phase_all[idx].astype(np.int8, copy=False),
        "marker": (phase_all[idx] - 1).astype(np.int16, copy=False),
        "genome_len": u.genome_len.to_numpy()[idx].astype(np.int16, copy=False),
        "bond_a_pid": bonds["bond_a_pid"], "bond_b_pid": bonds["bond_b_pid"],
        "bond_strength": bonds["bond_strength"], "bond_last_flow": bonds["bond_last_flow"],
    }
    generation = f"{int(engine.t):012d}_{time.time_ns()}"
    path = root / f"motion_{generation}.npz"
    with open(path, "wb") as fh:
        np.savez(fh, **arrays)
    _prune_observer_generations(root, "motion_*.npz", keep=4)
    return {"step": int(engine.t), "population": int(idx.size), "state_file": path.name}
