"""M6 world fields: conserved material states, detrital work energy, signals and traces."""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .m6_config import M6Config


class M6Fields:
    def __init__(self, cfg: M6Config):
        init_vulkan()
        self.cfg = cfg
        G, K, C = int(cfg.grid), int(cfg.material_states), int(cfg.signal_channels)
        self.G, self.K, self.C = G, K, C

        # Exact conserved matter ledger. Chemical state may change; total integer microquanta may not.
        self.free_material = ti.field(dtype=ti.i32, shape=(K, G, G))

        # Work energy released by leaking bodies/carcasses. This is not matter and dissipates.
        self.detrital_energy = ti.field(dtype=ti.f32, shape=(G, G))

        # Identity-free short-range body-presence field derived from compartment mass.
        self.body_presence_raw = ti.field(dtype=ti.f32, shape=(G, G))
        self.body_presence = ti.field(dtype=ti.f32, shape=(G, G))
        self.body_presence_grad = ti.field(dtype=ti.f32, shape=(2, G, G))

        # Local gradients for each free-material state.
        self.material_grad = ti.field(dtype=ti.f32, shape=(K, 2, G, G))

        # Generic diffusive signals.
        self.signal_a = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.signal_b = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.signal_is_a = True
        self.signal_grad = ti.field(dtype=ti.f32, shape=(C, 2, G, G))

        # Persistent local world state retained from M4/M5.
        self.persistent_substrate = ti.field(dtype=ti.f32, shape=(G, G))

        # Step buffers.  E14 keeps only buffers with an actual producer/consumer path.
        self.signal_delta = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.substrate_delta = ti.field(dtype=ti.f32, shape=(G, G))
        self.material_uptake_demand = ti.field(dtype=ti.i32, shape=(K, G, G))
        self.detrital_demand = ti.field(dtype=ti.f32, shape=(G, G))
        self.detrital_scale = ti.field(dtype=ti.f32, shape=(G, G))

        # Fractional environment-pump requests accumulate here so small fixed-point cells do
        # not silently receive zero pumping forever. Only actual integer microquanta move.
        self.pump_fractional_credit = ti.field(dtype=ti.f32, shape=(G, G))

        # External-pump bookkeeping follows M6_THEORY_ERRATA.md: stored energy added to
        # the world and total source draw (including boundary loss) are different numbers.
        self.pump_system_energy_added = ti.field(dtype=ti.f64, shape=())
        self.pump_external_energy_draw = ti.field(dtype=ti.f64, shape=())
        self.explicit_energy_dissipated = ti.field(dtype=ti.f64, shape=())

        self._initialize()

    def _initialize(self) -> None:
        cfg = self.cfg
        G, K = self.G, self.K
        total_micro = int(cfg.total_material_micro())
        body_micro = int(cfg.mass_to_micro(cfg.init_body_mass)) * int(cfg.n_init)
        free_micro = total_micro - body_micro
        if free_micro < 0:
            raise ValueError("M6 初始自由物质出现负数")

        material = np.zeros((K, G, G), dtype=np.int32)
        if free_micro:
            # Deterministic integer distribution: quotient to all cells, remainder to seeded permutation.
            state = int(cfg.initial_free_state)
            cells = G * G
            q, r = divmod(int(free_micro), cells)
            material[state].fill(np.int32(q))
            if r:
                rng = np.random.default_rng(int(cfg.seed) * 1000003 + 61001)
                order = rng.permutation(cells)[:r]
                flat = material[state].reshape(-1)
                flat[order] += 1

        self.free_material.from_numpy(material)
        self.detrital_energy.fill(0.0)
        self.body_presence_raw.fill(0.0)
        self.body_presence.fill(0.0)
        self.body_presence_grad.fill(0.0)
        self.material_grad.fill(0.0)
        self.signal_a.fill(0.0)
        self.signal_b.fill(0.0)
        self.persistent_substrate.fill(0.0)
        self.pump_fractional_credit.fill(0.0)
        self.pump_system_energy_added[None] = 0.0
        self.pump_external_energy_draw[None] = 0.0
        self.explicit_energy_dissipated[None] = 0.0
        self.reset_step_buffers()

    def signal_current(self):
        return self.signal_a if self.signal_is_a else self.signal_b

    def signal_next(self):
        return self.signal_b if self.signal_is_a else self.signal_a

    def swap_signal(self) -> None:
        self.signal_is_a = not self.signal_is_a

    def reset_step_buffers(self) -> None:
        """Full derived-buffer reset for initialization/checkpoint recovery only."""
        self.signal_delta.fill(0.0)
        self.substrate_delta.fill(0.0)
        self.material_uptake_demand.fill(0)
        self.detrital_demand.fill(0.0)
        self.detrital_scale.fill(1.0)

    def free_material_micro_host(self) -> int:
        return int(self.free_material.to_numpy().astype(np.int64).sum(dtype=np.int64))

    def free_material_by_state_host(self) -> np.ndarray:
        a = self.free_material.to_numpy().astype(np.int64)
        return a.sum(axis=(1, 2), dtype=np.int64)

    def detrital_energy_host(self) -> float:
        return float(self.detrital_energy.to_numpy().astype(np.float64).sum(dtype=np.float64))
