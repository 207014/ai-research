"""M6 material-ecology configuration.

M6 is intentionally independent from M5Config.  In particular, there is no fixed
"one matter quantum == one body" assumption and no legacy w/u/theta/sigma axis.
Scientific long-run scales are preregistered separately; these defaults only make
mechanism tests and interactive worlds concrete.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class M6Config:
    # ---- world / engineering capacity ----
    seed: int = 0
    grid: int = 192
    steps: int = 8000
    n_init: int = 1200
    n_max: int = 6000
    max_contacts: int = 120000  # engineering preallocation only; blocked events are counted
    max_junctions: int = 24000
    genome_max_instructions: int = 192
    signal_channels: int = 3
    material_states: int = 4  # frozen M6 theory: S0<->S1<->S2<->S3

    # ---- fixed-point material ledger ----
    material_scale: int = 1024  # integer microquanta per mass unit
    total_material_mass: float = 6000.0
    init_body_mass: float = 1.0
    # Maximum mass that one positive construction request can split into a new local
    # compartment in one step.  This is a rate/cap, not a minimum viable birth mass.
    construction_seed_cap_mass: float = 0.08
    # Maximum passive material leakage per step when structural maintenance is completely
    # unpaid. This is a continuous physical decay rate, not a viability/death threshold.
    structure_leak_cap_mass: float = 0.01

    # ---- chemical potential ladder ----
    # Equal-mass states, strictly descending potential.
    chemical_potential_s0: float = 1.00
    chemical_potential_s1: float = 0.72
    chemical_potential_s2: float = 0.43
    chemical_potential_s3: float = 0.15
    initial_body_state: int = 0
    initial_free_state: int = 0
    environment_pump_rate: float = 0.0005
    environment_pump_loss: float = 0.05
    conversion_cap_mass: float = 0.02
    conversion_loss_per_mass: float = 0.01
    transport_cap_mass: float = 0.02
    transport_work_cost_per_mass: float = 0.002

    # ---- work energy / maintenance ----
    init_work_energy: float = 0.20
    maintenance_per_mass: float = 0.0008
    state_write_cost_per_unit: float = 0.00001

    # ---- motion / geometry ----
    base_radius: float = 0.45
    reference_mass: float = 1.0
    force_scale: float = 0.20
    movement_cost: float = 0.0004
    v_max: float = 1.0
    noise: float = 0.02
    contact_padding: float = 0.10
    repulsion_k: float = 0.20

    # ---- body-presence field ----
    body_presence_radius: float = 4.0

    # ---- diffusive signal / persistent substrate ----
    signal_diffusion: float = 0.25
    signal_decay: float = 0.97
    signal_emit_scale: float = 0.02
    signal_emit_cost_per_unit: float = 0.0002
    substrate_write_scale: float = 1.0
    substrate_write_cost_per_unit: float = 0.00001

    # ---- interface / junction ----
    interface_barrier_base: float = 0.50
    barrier_work_scale: float = 1.0
    barrier_cost_per_unit: float = 0.0002
    surface_work_cost_per_unit: float = 0.0005
    material_potential_cost_per_unit: float = 0.0002
    junction_energy_potential_cost_per_unit: float = 0.0002
    fragment_potential_cost_per_unit: float = 0.0002
    fragment_permeability_cost_per_unit: float = 0.0002
    contact_material_flux_k: float = 0.02
    contact_material_flux_cap_mass: float = 0.02
    junction_radius_factor: float = 1.20
    junction_break_distance_factor: float = 2.0
    junction_spring_k: float = 0.15
    junction_create_cost: float = 0.002
    junction_maintenance_cost: float = 0.00002
    junction_energy_flux_k: float = 0.01
    junction_energy_flux_max: float = 0.02
    junction_energy_flux_loss: float = 0.05
    junction_material_conductance_bonus: float = 1.0

    # ---- detrital energy ----
    # Fraction of a structure's remaining work reservoir released locally when its real body
    # material reaches exactly zero. The rest is explicit dissipation.
    leaked_work_recovery_efficiency: float = 0.80
    detrital_uptake_efficiency: float = 0.80
    detrital_decay: float = 0.995
    detrital_uptake_cap: float = 0.02
    detrital_uptake_cost_per_unit: float = 0.001

    # ---- construction / heredity ----
    construction_radius: float = 0.90
    build_material_cap_mass: float = 0.04
    copy_bandwidth_instructions: int = 4
    copy_cost_per_instruction: float = 0.0005

    # M6 frozen mutation law.
    copy_point_error_rate: float = 0.002
    copy_channel_remap_rate: float = 0.010
    copy_insert_rate: float = 0.025
    copy_delete_rate: float = 0.035
    copy_duplicate_rate: float = 0.004
    standing_variation_copy_rounds: int = 4

    # ---- hereditary fragment transfer ----
    fragment_copy_bandwidth_instructions: int = 1
    fragment_copy_cost_per_instruction: float = 0.0005

    def __post_init__(self) -> None:
        if self.grid <= 0:
            raise ValueError("grid 必须 > 0")
        if not (0 <= self.n_init <= self.n_max):
            raise ValueError("n_init 必须位于 [0,n_max]")
        if self.max_junctions <= 0:
            raise ValueError("max_junctions 必须 > 0")
        if self.max_contacts <= 0:
            raise ValueError("max_contacts 必须 > 0")
        if self.genome_max_instructions <= 0:
            raise ValueError("genome_max_instructions 必须 > 0")
        if self.material_states != 4:
            raise ValueError("M6 理论已冻结 material_states=4")
        if self.material_scale <= 0:
            raise ValueError("material_scale 必须 > 0")
        if self.reference_mass <= 0 or self.base_radius <= 0:
            raise ValueError("reference_mass/base_radius 必须 > 0")
        if self.init_body_mass <= 0:
            raise ValueError("init_body_mass 必须 > 0")
        if self.construction_seed_cap_mass <= 0:
            raise ValueError("construction_seed_cap_mass 必须 > 0")
        if self.structure_leak_cap_mass < 0:
            raise ValueError("structure_leak_cap_mass 必须 >= 0")
        if self.total_material_mass + 1e-12 < self.n_init * self.init_body_mass:
            raise ValueError("total_material_mass 不足以初始化所有 body")
        if self.copy_bandwidth_instructions <= 0 or self.fragment_copy_bandwidth_instructions <= 0:
            raise ValueError("copy bandwidth 必须 > 0")
        if self.standing_variation_copy_rounds < 0:
            raise ValueError("standing_variation_copy_rounds 必须 >= 0")

        eps = self.chemical_potentials()
        if not all(eps[i] > eps[i + 1] for i in range(3)):
            raise ValueError("M6 chemical potentials 必须严格递减 S0>S1>S2>S3")
        if not (0 <= self.initial_body_state < 4 and 0 <= self.initial_free_state < 4):
            raise ValueError("initial material state 必须位于 [0,3]")

        for name in (
            "copy_point_error_rate",
            "copy_channel_remap_rate",
            "copy_insert_rate",
            "copy_delete_rate",
            "copy_duplicate_rate",
            "leaked_work_recovery_efficiency",
            "detrital_uptake_efficiency",
            "detrital_decay",
            "junction_energy_flux_loss",
        ):
            value = float(getattr(self, name))
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} 必须位于 [0,1]")
        if self.copy_insert_rate + self.copy_delete_rate + self.copy_duplicate_rate > 1.0:
            raise ValueError("insert/delete/duplicate 结构 mutation 概率之和必须 <= 1")

    def chemical_potentials(self) -> tuple[float, float, float, float]:
        return (
            float(self.chemical_potential_s0),
            float(self.chemical_potential_s1),
            float(self.chemical_potential_s2),
            float(self.chemical_potential_s3),
        )

    def mass_to_micro(self, mass: float) -> int:
        return int(round(float(mass) * int(self.material_scale)))

    def mass_cap_to_micro(self, mass: float) -> int:
        """Largest fixed-point amount that does not exceed a physical mass upper bound."""
        scaled = max(0.0, float(mass)) * int(self.material_scale)
        return int(math.floor(scaled + 1.0e-12))

    def micro_to_mass(self, micro: int) -> float:
        return float(int(micro)) / float(self.material_scale)

    def total_material_micro(self) -> int:
        return self.mass_to_micro(self.total_material_mass)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "M6Config":
        data = dict(data)
        # Checkpoint-v1 compatibility: old worlds stored this number as a minimum seed.
        # E8 reinterprets the same numerical scale as a per-step construction cap.
        if "construction_seed_cap_mass" not in data and "construction_seed_mass" in data:
            data["construction_seed_cap_mass"] = data["construction_seed_mass"]
        if "structure_leak_cap_mass" not in data and "inert_release_mass" in data:
            data["structure_leak_cap_mass"] = data["inert_release_mass"]
        if "leaked_work_recovery_efficiency" not in data and "detrital_leak_efficiency" in data:
            data["leaked_work_recovery_efficiency"] = data["detrital_leak_efficiency"]
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})
