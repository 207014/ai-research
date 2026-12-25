"""CNO v1 scientific configuration.

CNO is a separate world from M6.  These parameters are physical scales or engineering
allocations; none of them names a species, reward, task, role, or high-level behavior.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np


@dataclass
class CNOConfig:
    # world / engineering allocation
    seed: int = 77001
    grid: int = 128
    steps: int = 20000
    n_init: int = 512
    n_max: int = 4096
    max_junctions: int = 8192
    genome_max_instructions: int = 64
    working_registers: int = 8
    signal_channels: int = 2
    material_states: int = 4

    # exact material ledger
    material_scale: int = 1024
    total_material_mass: float = 2048.0
    init_body_mass: float = 1.0
    init_body_state: int = 0
    initial_free_state: int = 3

    # chemical free-energy ladder
    chemical_potential_s0: float = 1.00
    chemical_potential_s1: float = 0.72
    chemical_potential_s2: float = 0.43
    chemical_potential_s3: float = 0.15
    conversion_cap_mass: float = 0.02
    conversion_loss_per_mass: float = 0.01
    transport_cap_mass: float = 0.02
    transport_work_cost_per_mass: float = 0.002

    # external moving pump: S3 -> S0 only
    pump_center_x0: float = 17.5
    pump_center_y0: float = 31.5
    pump_velocity_x: float = 0.25
    pump_velocity_y: float = 0.125
    pump_radius: float = 5.0
    pump_rate_mass_per_cell: float = 0.01

    # low-entropy organization
    initial_order_fraction: float = 0.80
    order_energy_per_mass: float = 0.20
    order_decay_rate: float = 0.001
    repair_cap_mass: float = 0.02
    repair_loss_per_mass: float = 0.01
    decomposition_rate: float = 0.02

    # compute / memory physics
    compute_cycles_per_order_mass: float = 4.0
    hereditary_slots_per_order_mass: int = 128
    working_registers_per_order_mass: float = 8.0
    long_memory_slots_per_order_mass: float = 32.0
    compute_base_cost: float = 0.00005
    sensor_read_cost: float = 0.00002
    work_register_read_cost: float = 0.000005
    work_register_write_cost: float = 0.00001
    long_memory_read_cost: float = 0.00001
    long_memory_write_cost: float = 0.00005
    working_memory_retention: float = 0.90
    long_memory_retention: float = 0.999

    # work / motion
    init_work_energy: float = 0.20
    move_scale: float = 0.30
    movement_cost_per_mass_distance: float = 0.002
    max_move_distance: float = 1.0

    # Persistent local information junction. J is interface organization, not body matter.
    base_radius: float = 0.35
    reference_mass: float = 1.0
    junction_radius_factor: float = 1.5
    junction_order_scale: int = 1024
    junction_anchor_strength_per_order_mass: int = 4
    junction_order_energy_per_unit: float = 0.02
    junction_growth_loss_per_unit: float = 0.005
    junction_order_decay_rate: float = 0.01
    junction_growth_cap_fraction: float = 0.05
    junction_signal_scale: float = 0.10
    junction_signal_cost_per_unit: float = 0.0005

    # signal field
    signal_diffusion: float = 0.20
    signal_decay: float = 0.98
    signal_emit_scale: float = 0.02
    signal_emit_cost_per_unit: float = 0.0002

    # thermal field
    thermal_diffusion: float = 0.10
    thermal_retention: float = 0.995

    # reproduction / heredity
    reproduction_copy_bandwidth: int = 2
    reproduction_copy_cost_per_instruction: float = 0.0002
    reproduction_fidelity_work_per_level: float = 0.0002
    reproduction_radius: float = 0.90
    mutation_source_remap_rate: float = 0.004
    mutation_destination_remap_rate: float = 0.004
    mutation_gain_step_rate: float = 0.008
    mutation_bias_step_rate: float = 0.008
    mutation_predicate_remap_rate: float = 0.004
    mutation_insert_rate: float = 0.003
    mutation_delete_rate: float = 0.003
    mutation_duplicate_rate: float = 0.002

    def __post_init__(self) -> None:
        # Scientific parameters must denote finite physical scales.  NaN/Inf are not world
        # states and must never be allowed to enter f32 reservoirs or geometry.
        f32_max = 3.4028234663852886e38
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError(f"{f.name} must be finite")
                if abs(value) > f32_max:
                    raise ValueError(f"{f.name} exceeds finite f32 kernel domain")

        # These integers cross the Python -> Taichi signed-i32 boundary as dimensions,
        # selectors, loop bounds or exact scale constants.  Prove the representation once at
        # configuration creation rather than scattering overflow guards through physics kernels.
        for name in (
            "grid", "n_init", "n_max", "max_junctions", "genome_max_instructions",
            "working_registers", "signal_channels", "material_states", "material_scale",
            "hereditary_slots_per_order_mass", "junction_order_scale",
            "junction_anchor_strength_per_order_mass", "reproduction_copy_bandwidth",
        ):
            value = int(getattr(self, name))
            if not (0 <= value <= 0x7FFFFFFF):
                raise ValueError(f"{name} must fit non-negative signed-i32 kernel domain")
        if not (-0x80000000 <= int(self.seed) <= 0x7FFFFFFF):
            raise ValueError("seed must fit signed-i32 RNG domain")
        if self.grid <= 0:
            raise ValueError("grid must be > 0")
        if self.steps < 0:
            raise ValueError("steps must be >= 0")
        if self.n_max <= 0:
            raise ValueError("n_max must be > 0")
        if not (0 <= self.n_init <= self.n_max):
            raise ValueError("n_init must be in [0,n_max]")
        if self.genome_max_instructions <= 0:
            raise ValueError("genome_max_instructions must be > 0")
        if self.max_junctions <= 0:
            raise ValueError("max_junctions must be > 0")
        if self.working_registers <= 0:
            raise ValueError("working_registers must be > 0")
        if self.signal_channels <= 0:
            raise ValueError("signal_channels must be > 0")
        if self.material_states != 4:
            raise ValueError("CNO v1 freezes material_states=4")
        if self.material_scale <= 0:
            raise ValueError("material_scale must be > 0")
        if self.hereditary_slots_per_order_mass <= 0:
            raise ValueError("hereditary_slots_per_order_mass must be > 0")
        if self.junction_anchor_strength_per_order_mass <= 0:
            raise ValueError("junction_anchor_strength_per_order_mass must be > 0")
        if self.total_material_mass < 0.0:
            raise ValueError("total_material_mass must be >= 0")
        if self.init_body_mass <= 0:
            raise ValueError("init_body_mass must be > 0")
        body_micro = self.mass_to_micro(self.init_body_mass)
        total_micro = self.total_material_micro()
        if body_micro <= 0:
            raise ValueError("init_body_mass must quantize to at least one material microquantum")
        if total_micro < self.n_init * body_micro:
            raise ValueError("insufficient exact microquantized material for initial structures")
        # A legal trajectory may concentrate all conserved material into one body/channel or
        # one environmental cell.  i32 material fields are therefore exact only if the entire
        # conserved ledger fits a single signed-i32 inventory.
        if total_micro > 0x7FFFFFFF:
            raise ValueError("total material microquanta exceed exact i32 inventory domain")
        for name in (
            "transport_cap_mass", "conversion_cap_mass", "repair_cap_mass",
            "pump_rate_mass_per_cell",
        ):
            if self.mass_cap_to_micro(float(getattr(self, name))) > 0x7FFFFFFF:
                raise ValueError(f"{name} exceeds signed-i32 per-step microquantum domain")
        eps = self.chemical_potentials()
        if not all(eps[k] > eps[k + 1] for k in range(3)):
            raise ValueError("chemical potentials must satisfy S0>S1>S2>S3")
        if not (0 <= self.init_body_state < 4 and 0 <= self.initial_free_state < 4):
            raise ValueError("material state must be in [0,3]")
        for name in (
            "initial_order_fraction", "order_decay_rate", "decomposition_rate",
            "working_memory_retention", "long_memory_retention", "signal_decay",
            "thermal_retention", "mutation_source_remap_rate", "mutation_destination_remap_rate",
            "mutation_gain_step_rate", "mutation_bias_step_rate", "mutation_predicate_remap_rate",
            "mutation_insert_rate", "mutation_delete_rate", "mutation_duplicate_rate",
        ):
            v = float(getattr(self, name))
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{name} must be in [0,1]")
        if self.mutation_insert_rate + self.mutation_delete_rate + self.mutation_duplicate_rate > 1.0:
            raise ValueError("structural mutation rates must sum to <=1")
        for name in (
            "order_energy_per_mass", "repair_cap_mass", "repair_loss_per_mass",
            "compute_cycles_per_order_mass", "working_registers_per_order_mass",
            "long_memory_slots_per_order_mass", "compute_base_cost", "sensor_read_cost",
            "work_register_read_cost", "work_register_write_cost", "long_memory_read_cost",
            "long_memory_write_cost", "move_scale", "movement_cost_per_mass_distance",
            "max_move_distance", "signal_emit_scale", "signal_emit_cost_per_unit",
            "init_work_energy",
            "base_radius", "reference_mass", "junction_radius_factor",
            "junction_order_energy_per_unit", "junction_growth_loss_per_unit",
            "junction_signal_scale", "junction_signal_cost_per_unit",
            "transport_cap_mass", "transport_work_cost_per_mass", "conversion_cap_mass",
            "conversion_loss_per_mass", "pump_radius", "pump_rate_mass_per_cell",
            "reproduction_copy_cost_per_instruction", "reproduction_fidelity_work_per_level",
            "reproduction_radius",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be >=0")
        if any(float(getattr(self, name)) > 0.0 for name in (
            "mutation_source_remap_rate", "mutation_destination_remap_rate",
            "mutation_gain_step_rate", "mutation_bias_step_rate",
            "mutation_predicate_remap_rate", "mutation_insert_rate",
            "mutation_delete_rate", "mutation_duplicate_rate",
        )) and self.reproduction_fidelity_work_per_level <= 0.0:
            raise ValueError(
                "reproduction_fidelity_work_per_level must be >0 when copy mutation noise exists"
            )
        if self.reproduction_copy_bandwidth <= 0:
            raise ValueError("reproduction_copy_bandwidth must be >0")
        if self.reference_mass <= 0.0:
            raise ValueError("reference_mass must be >0")
        if self.junction_order_scale <= 0:
            raise ValueError("junction_order_scale must be >0")
        if self.junction_order_scale > 0x7FFFFFFF:
            raise ValueError("junction_order_scale exceeds signed-i32 interface domain")
        max_h = self.hereditary_capacity_slots(total_micro)
        if max_h > 0x7FFFFFFF:
            raise ValueError("world hereditary substrate exceeds signed-i32 slot domain")
        max_anchor = self.junction_anchor_capacity_micro(total_micro)
        if max_anchor > 0x7FFFFFFF:
            raise ValueError("world junction anchor substrate exceeds signed-i32 exact domain")
        if self.working_register_capacity_slots(total_micro) > 0x7FFFFFFF:
            raise ValueError("world working-memory substrate exceeds signed-i32 slot domain")
        initial_order_micro = min(
            body_micro,
            int(math.floor(body_micro * float(self.initial_order_fraction) + 1e-9)),
        )
        if self.working_register_capacity_slots(initial_order_micro) > int(self.working_registers):
            raise ValueError("initial working_registers engineering allocation is too small for initial O")
        if not (0.0 <= self.junction_order_decay_rate <= 1.0):
            raise ValueError("junction_order_decay_rate must be in [0,1]")
        if not (0.0 <= self.junction_growth_cap_fraction <= 1.0):
            raise ValueError("junction_growth_cap_fraction must be in [0,1]")
        if not (0.0 <= self.signal_diffusion <= 1.0 and 0.0 <= self.thermal_diffusion <= 1.0):
            raise ValueError("diffusion coefficients must be in [0,1]")

    def chemical_potentials(self) -> tuple[float, float, float, float]:
        return (
            float(self.chemical_potential_s0), float(self.chemical_potential_s1),
            float(self.chemical_potential_s2), float(self.chemical_potential_s3),
        )

    def mass_to_micro(self, mass: float) -> int:
        return int(round(float(mass) * int(self.material_scale)))

    def mass_cap_to_micro(self, mass: float) -> int:
        return int(math.floor(max(0.0, float(mass)) * int(self.material_scale) + 1e-12))

    def micro_to_mass(self, micro: int) -> float:
        return float(int(micro)) / float(self.material_scale)

    def total_material_micro(self) -> int:
        return self.mass_to_micro(self.total_material_mass)

    def hereditary_capacity_slots(self, order_micro: int) -> int:
        return (
            max(0, int(order_micro)) * int(self.hereditary_slots_per_order_mass)
        ) // int(self.material_scale)

    def junction_anchor_capacity_micro(self, order_micro: int) -> int:
        return (
            max(0, int(order_micro))
            * int(self.junction_anchor_strength_per_order_mass)
            * int(self.junction_order_scale)
        ) // int(self.material_scale)

    def working_register_capacity_slots(self, order_micro: int) -> int:
        # This is a scientific integer boundary, so host validation/checkpoint logic must use
        # the same operation order and f32 rounding as the Taichi kernels.
        o_mass = np.float32(max(0, int(order_micro))) / np.float32(self.material_scale)
        slots_real = np.float32(self.working_registers_per_order_mass) * o_mass
        if not np.isfinite(slots_real):
            return 0x80000000
        return max(0, int(np.floor(slots_real)))

    @staticmethod
    def mutation_threshold_u32(rate: float) -> int:
        """Map one base mutation probability onto the exact 2^32 counter-RNG event lattice."""
        p = min(1.0, max(0.0, float(rate)))
        return min(1 << 32, max(0, int(math.floor(p * float(1 << 32)))))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CNOConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(data).items() if k in valid})
