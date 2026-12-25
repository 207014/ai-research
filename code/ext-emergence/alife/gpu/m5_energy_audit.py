"""Independent host-side M5 energy / matter accounting helpers.

The production engine is intentionally not instrumented. Audit tests isolate one physical path at
a time, run the real complete M5 step, and compare before/after state against equations recomputed
here in CPU float64 / integer arithmetic.
"""
from __future__ import annotations

import numpy as np

from .m5_units import EMPTY


def stored_energy_f64(engine) -> float:
    """Resource free energy + energy stored in ACTIVE/NASCENT material units."""
    phase = engine.units.phase.to_numpy()
    energy = engine.units.energy.to_numpy().astype(np.float64)
    resource = engine.fields.resource.to_numpy().astype(np.float64)
    return float(resource.sum(dtype=np.float64) + energy[phase != EMPTY].sum(dtype=np.float64))


def matter_total_int(engine) -> int:
    """Exact integer construction-matter ledger: free quanta + occupied unit slots."""
    phase = engine.units.phase.to_numpy()
    free = engine.fields.free_matter.to_numpy().astype(np.int64)
    return int(free.sum(dtype=np.int64) + np.count_nonzero(phase != EMPTY))


def f64_resource_regen_delta(resource_before: np.ndarray, target: np.ndarray, rate: float) -> float:
    resource_before = np.asarray(resource_before, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return float(float(rate) * (target - resource_before).sum(dtype=np.float64))


def f64_active_cost(
    *,
    maintenance: float,
    genome_len: int,
    exec_cost_per_instruction: float,
    movement_cost: float,
    vx: float,
    vy: float,
    state_write_cost: float,
    state_write_amount: float,
    substrate_write_cost: float,
    substrate_write_amount: float,
    chemical_emit_cost: float,
    chemical_emit_amount: float,
    contact_damage: float,
    environment_damage: float,
) -> float:
    return float(
        float(maintenance)
        + float(exec_cost_per_instruction) * max(int(genome_len), 0)
        + float(movement_cost) * float(np.hypot(float(vx), float(vy)))
        + float(state_write_cost) * float(state_write_amount)
        + float(substrate_write_cost) * float(substrate_write_amount)
        + float(chemical_emit_cost) * float(chemical_emit_amount)
        + float(contact_damage)
        + float(environment_damage)
    )


def residual(actual_delta: float, expected_delta: float) -> float:
    return float(float(actual_delta) - float(expected_delta))
