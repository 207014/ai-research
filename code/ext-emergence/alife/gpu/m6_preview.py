"""Observer-only M6 snapshots for the disk-only live viewer.

Nothing derived here is written back to M6Engine. The observer sees physical compartments,
variable mass, junctions, environmental material, signals and persistent substrate only.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import m6_ecology_kernels as ecok
from .m6_units import EMPTY, STRUCTURE
from .m5_preview import _component_labels, _observer_json_best_effort, _prune_observer_generations
from .preview import MOTION_FORMAT_VERSION, PREVIEW_FIELD_MAX, PREVIEW_FORMAT_VERSION, _preview_field


def _motion_capture(engine) -> dict[str, Any]:
    """Pack current display state on GPU, then copy four contiguous arrays to the host."""
    body_float, body_int, junction_int, junction_float = engine.observer.pack_motion(
        engine.units, engine.junctions, engine.construction, engine.cfg
    )

    phase_all = body_int[:, 1].astype(np.int8, copy=False)
    idx = np.flatnonzero(phase_all != EMPTY)
    pid = body_int[:, 0].astype(np.int64, copy=False)
    alive = junction_int[:, 0] != 0
    junction_values = junction_float[alive]
    junctions = {
        "bond_a_pid": junction_int[alive, 1].astype(np.int64, copy=False),
        "bond_b_pid": junction_int[alive, 2].astype(np.int64, copy=False),
        "bond_strength": junction_values[:, 0].astype(np.float32, copy=False),
        "bond_rest_length": junction_values[:, 1].astype(np.float32, copy=False),
        "bond_last_flow": junction_values[:, 2].astype(np.float32, copy=False),
        "junction_permeability": junction_values[:, 3].astype(np.float32, copy=False),
    }
    return {
        "idx": idx,
        "phase_all": phase_all,
        "pid_all": pid,
        "genome_len_all": body_int[:, 2].astype(np.int32, copy=False),
        "construction_relation_all": body_int[:, 3].astype(np.int8, copy=False),
        "builder_pid_all": body_int[:, 4].astype(np.int64, copy=False),
        "slot_all": body_int[:, 5].astype(np.int32, copy=False),
        "x_all": body_float[:, 0],
        "y_all": body_float[:, 1],
        "vx_all": body_float[:, 2],
        "vy_all": body_float[:, 3],
        "energy_all": body_float[:, 4],
        "body_mass_all": body_float[:, 5],
        "body_radius_all": body_float[:, 6],
        "junctions": junctions,
    }


def _junction_arrays(engine) -> dict[str, np.ndarray]:
    return _motion_capture(engine)["junctions"]


def _stats(engine, idx: np.ndarray, genome_len: np.ndarray, junctions: dict[str, np.ndarray], comp_id: np.ndarray) -> dict[str, Any]:
    phase = engine.units.phase.to_numpy()
    builder_slot = engine.units.builder_slot.to_numpy()
    constructing = (phase == STRUCTURE) & (builder_slot >= 0)
    lengths = genome_len[idx]
    caps = engine.capacity_counters_host()
    free_micro = int(engine.fields.free_material.to_numpy().astype(np.int64).sum(dtype=np.int64))
    if lengths.size:
        lo, med, hi = int(lengths.min()), float(np.median(lengths)), int(lengths.max())
    else:
        lo = med = hi = None
    return {
        "物质结构": int(np.count_nonzero(phase == STRUCTURE)),
        "构造复制关系": int(np.count_nonzero(constructing)),
        "连接数": int(len(junctions["bond_a_pid"])),
        "连通分量": int(len(np.unique(comp_id))) if comp_id.size else 0,
        "自由物质量子": free_micro,
        "累计构造后代": int(engine.construction.pid_counter[0]) - int(engine.cfg.n_init),
        "基因最短": lo,
        "基因中位": med,
        "基因最长": hi,
        "单元容量截断": int(caps["unit"]),
        "基因容量截断": int(caps["genome"]),
        "接触容量截断": int(caps["contact"]),
        "连接容量截断": int(caps["junction"]),
    }


def write_m6_preview_snapshot(engine, world_dir: str | os.PathLike[str], *, world_id: str, display_name: str) -> dict[str, Any]:
    root = Path(world_dir); root.mkdir(parents=True, exist_ok=True)
    u, f = engine.units, engine.fields
    capture = _motion_capture(engine)
    phase_all = capture["phase_all"]
    idx = capture["idx"]
    builder_pid_all = capture["builder_pid_all"]
    construction_relation_all = capture["construction_relation_all"]
    genome_len_all = capture["genome_len_all"]
    junctions = capture["junctions"]
    slots = capture["slot_all"][idx]
    pids = capture["pid_all"][idx]
    comp_id, comp_size = _component_labels(pids, junctions["bond_a_pid"], junctions["bond_b_pid"])
    material_all = u.material.to_numpy().astype(np.int32)
    body_mass_all = capture["body_mass_all"]
    body_radius_all = capture["body_radius_all"]
    birth_step_all = u.birth_step.to_numpy().astype(np.int64, copy=False)
    age_all = np.maximum(np.int64(0), np.int64(engine.t) - birth_step_all)

    arrays: dict[str, np.ndarray] = {
        "x": capture["x_all"][idx].astype(np.float32, copy=False),
        "y": capture["y_all"][idx].astype(np.float32, copy=False),
        "energy": capture["energy_all"][idx].astype(np.float32, copy=False),
        "vx": capture["vx_all"][idx].astype(np.float32, copy=False),
        "vy": capture["vy_all"][idx].astype(np.float32, copy=False),
        "pid": pids,
        "age": age_all[slots].astype(np.int64, copy=False),
        "phase": phase_all[idx].astype(np.int8, copy=False),
        "marker": np.zeros(idx.size, dtype=np.int16),
        "construction_relation": construction_relation_all[idx].astype(np.int8, copy=False),
        "body_mass": body_mass_all[idx].astype(np.float32, copy=False),
        "body_radius": body_radius_all[idx].astype(np.float32, copy=False),
        "material": material_all[slots].astype(np.int32, copy=False),
        "genome_len": genome_len_all[idx].astype(np.int16, copy=False),
        "genome_lo": u.genome_lo.to_numpy()[slots].astype(np.uint32, copy=False),
        "genome_hi": u.genome_hi.to_numpy()[slots].astype(np.uint32, copy=False),
        "program_state": u.state.to_numpy()[slots].astype(np.float32, copy=False),
        "surface_signal": u.surface_signal.to_numpy()[slots].astype(np.float32, copy=False),
        "last_bond_net_flow": u.last_junction_energy_flow.to_numpy()[slots].astype(np.float32, copy=False),
        "last_material_flow": u.last_material_flow.to_numpy()[slots].astype(np.int32, copy=False),
        "bond_load_sum": u.junction_load_sum.to_numpy()[slots].astype(np.float32, copy=False),
        "bond_affinity": u.junction_affinity.to_numpy()[slots].astype(np.float32, copy=False),
        "bond_energy_potential": u.junction_energy_potential.to_numpy()[slots].astype(np.float32, copy=False),
        "interface_state": u.interface_state.to_numpy()[slots].astype(np.float32, copy=False),
        "build_effort": u.build_effort.to_numpy()[slots].astype(np.float32, copy=False),
        "build_offset_x": u.build_offset_x.to_numpy()[slots].astype(np.float32, copy=False),
        "build_offset_y": u.build_offset_y.to_numpy()[slots].astype(np.float32, copy=False),
        "template_weight": u.template_weight.to_numpy()[slots].astype(np.float32, copy=False),
        "fragment_potential": u.fragment_potential.to_numpy()[slots].astype(np.float32, copy=False),
        "fragment_permeability": u.fragment_permeability.to_numpy()[slots].astype(np.float32, copy=False),
        "builder_pid": builder_pid_all[idx].astype(np.int64, copy=False),
        "copy_progress": u.copy_progress.to_numpy()[slots].astype(np.int16, copy=False),
        "copy_target_len": u.copy_target_len.to_numpy()[slots].astype(np.int16, copy=False),
        "fragment_source_pid": u.fragment_source_pid.to_numpy()[slots].astype(np.int64, copy=False),
        "fragment_progress": u.fragment_progress.to_numpy()[slots].astype(np.int16, copy=False),
        "fragment_target_len": u.fragment_target_len.to_numpy()[slots].astype(np.int16, copy=False),
        "fragment_copy_credit": u.fragment_copy_credit.to_numpy()[slots].astype(np.float32, copy=False),
        "fragment_mode": u.fragment_mode.to_numpy()[slots].astype(np.int8, copy=False),
        "component_id": comp_id,
        "component_size": comp_size,
        **junctions,
    }

    # E14: core dynamics only materialize body-presence on the reaction support. A full
    # scientific preview is an observer request, so render the exact same dense convolution
    # here instead of forcing every physical step to compute unused cells.
    span = max(1, int(math.ceil(float(engine.cfg.body_presence_radius))))
    ecok.smooth_body_presence_dense_observer(
        f.body_presence_raw, f.body_presence,
        int(engine.cfg.grid), span, float(engine.cfg.body_presence_radius),
    )

    free = f.free_material.to_numpy().astype(np.float32)
    # Viewer compatibility: "resource" is the highest-potential free material state S0.
    resource, stride = _preview_field(free[0], engine.cfg.grid, PREVIEW_FIELD_MAX)
    total_free, stride2 = _preview_field(free.sum(axis=0), engine.cfg.grid, PREVIEW_FIELD_MAX)
    signals, stride3 = _preview_field(f.signal_current().to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    substrate, stride4 = _preview_field(f.persistent_substrate.to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    detrital, stride5 = _preview_field(f.detrital_energy.to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    presence, stride6 = _preview_field(f.body_presence.to_numpy().astype(np.float32), engine.cfg.grid, PREVIEW_FIELD_MAX)
    if len({stride, stride2, stride3, stride4, stride5, stride6}) != 1:
        raise AssertionError("M6 observer field stride mismatch")
    arrays.update({
        "resource": resource,
        "damage": detrital,
        "marker_field": signals,
        "persistent_substrate": substrate,
        "free_matter": total_free,
        "body_presence": presence,
    })

    generation = f"{int(engine.t):012d}_{time.time_ns()}"
    state_path = root / f"preview_{generation}.npz"
    with open(state_path, "wb") as fh:
        np.savez(fh, **arrays); fh.flush(); os.fsync(fh.fileno())
    stats = _stats(engine, idx, genome_len_all, junctions, comp_id)
    meta = {
        "format_version": PREVIEW_FORMAT_VERSION,
        "engine": "M6Engine",
        "world_id": str(world_id), "display_name": str(display_name),
        "step": int(engine.t), "seed": int(engine.cfg.seed), "world_grid": int(engine.cfg.grid),
        "unit_radius": float(engine.cfg.base_radius),
        "material_scale": int(engine.cfg.material_scale),
        "field_stride": int(stride), "field_shape": [int(resource.shape[-2]), int(resource.shape[-1])],
        "population": int(idx.size), "stats": stats, "state_file": state_path.name,
        "observer_only": True,
    }
    _observer_json_best_effort(root / "latest.json", meta)
    _prune_observer_generations(root, "preview_*.npz", keep=4)
    return meta


def write_m6_motion_snapshot(engine, world_dir: str | os.PathLike[str]) -> dict[str, Any]:
    root = Path(world_dir); root.mkdir(parents=True, exist_ok=True)
    capture = _motion_capture(engine)
    phase_all = capture["phase_all"]
    idx = capture["idx"]
    junctions = capture["junctions"]
    arrays = {
        "format_version": np.asarray([MOTION_FORMAT_VERSION], dtype=np.int16),
        "step": np.asarray([int(engine.t)], dtype=np.int64),
        "x": capture["x_all"][idx].astype(np.float32, copy=False),
        "y": capture["y_all"][idx].astype(np.float32, copy=False),
        "vx": capture["vx_all"][idx].astype(np.float32, copy=False),
        "vy": capture["vy_all"][idx].astype(np.float32, copy=False),
        "energy": capture["energy_all"][idx].astype(np.float32, copy=False),
        "pid": capture["pid_all"][idx].astype(np.int64, copy=False),
        "phase": phase_all[idx].astype(np.int8, copy=False),
        "marker": np.zeros(idx.size, dtype=np.int16),
        "construction_relation": capture["construction_relation_all"][idx].astype(np.int8, copy=False),
        "genome_len": capture["genome_len_all"][idx].astype(np.int16, copy=False),
        "body_mass": capture["body_mass_all"][idx].astype(np.float32, copy=False),
        "body_radius": capture["body_radius_all"][idx].astype(np.float32, copy=False),
        "bond_a_pid": junctions["bond_a_pid"], "bond_b_pid": junctions["bond_b_pid"],
        "bond_strength": junctions["bond_strength"], "bond_last_flow": junctions["bond_last_flow"],
    }
    generation = f"{int(engine.t):012d}_{time.time_ns()}"
    path = root / f"motion_{generation}.npz"
    with open(path, "wb") as fh:
        np.savez(fh, **arrays)
    _prune_observer_generations(root, "motion_*.npz", keep=4)
    return {"step": int(engine.t), "population": int(idx.size), "state_file": path.name}
