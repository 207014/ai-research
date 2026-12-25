"""CNO v1 world fields: exact material, information signal, and low-grade thermal energy."""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .cno_config import CNOConfig


class CNOFields:
    def __init__(self, cfg: CNOConfig):
        init_vulkan()
        self.cfg = cfg
        G, C = int(cfg.grid), int(cfg.signal_channels)
        self.G, self.C = G, C

        self.free_material = ti.field(dtype=ti.i32, shape=(4, G, G))
        self.free_grad = ti.field(dtype=ti.f32, shape=(4, 2, G, G))
        # Demand is not conserved inventory: many structures may request the same local stock
        # simultaneously.  Keep exact inventories i32, but accumulate requests in i64 so the
        # proportional settlement cannot overflow before it compares against real stock.
        self.transport_demand = ti.field(dtype=ti.i64, shape=(4, G, G))

        self.signal_a = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.signal_b = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.signal_delta = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.signal_grad = ti.field(dtype=ti.f32, shape=(C, 2, G, G))
        self.signal_is_a = True

        self.thermal_a = ti.field(dtype=ti.f32, shape=(G, G))
        self.thermal_b = ti.field(dtype=ti.f32, shape=(G, G))
        self.thermal_is_a = True

        # Fractional external-pump capacity is persistent; unused integer capacity is not banked.
        self.pump_credit = ti.field(dtype=ti.f32, shape=(G, G))
        self.external_pump_energy_in = ti.field(dtype=ti.f64, shape=())
        self.external_thermal_energy_out = ti.field(dtype=ti.f64, shape=())
        # Audit-only boundary integrals. They are never exposed to microcode and therefore are
        # not scientific state, but they survive checkpoint/restart so energy closure can be
        # verified at any persistence boundary without replaying the full history.
        self.cumulative_external_pump_energy_in = ti.field(dtype=ti.f64, shape=())
        self.cumulative_external_thermal_energy_out = ti.field(dtype=ti.f64, shape=())

        self._initialize(cfg)

    def _initialize(self, cfg: CNOConfig) -> None:
        G = self.G
        free = np.zeros((4, G, G), dtype=np.int32)
        remaining = int(cfg.total_material_micro()) - int(cfg.n_init) * int(cfg.mass_to_micro(cfg.init_body_mass))
        if remaining < 0:
            raise ValueError("negative initial free material")
        state = int(cfg.initial_free_state)
        cells = G * G
        q, r = divmod(remaining, cells)
        free[state, :, :] = q
        if r:
            flat = free[state].reshape(-1)
            flat[:r] += 1
        self.free_material.from_numpy(free)
        self.free_grad.fill(0.0); self.transport_demand.fill(0)
        self.signal_a.fill(0.0); self.signal_b.fill(0.0); self.signal_delta.fill(0.0); self.signal_grad.fill(0.0)
        self.thermal_a.fill(0.0); self.thermal_b.fill(0.0)
        self.pump_credit.fill(0.0)
        self.external_pump_energy_in[None] = 0.0
        self.external_thermal_energy_out[None] = 0.0
        self.cumulative_external_pump_energy_in[None] = 0.0
        self.cumulative_external_thermal_energy_out[None] = 0.0

    def signal_current(self):
        return self.signal_a if self.signal_is_a else self.signal_b

    def signal_next(self):
        return self.signal_b if self.signal_is_a else self.signal_a

    def swap_signal(self) -> None:
        self.signal_is_a = not self.signal_is_a

    def thermal_current(self):
        return self.thermal_a if self.thermal_is_a else self.thermal_b

    def thermal_next(self):
        return self.thermal_b if self.thermal_is_a else self.thermal_a

    def swap_thermal(self) -> None:
        self.thermal_is_a = not self.thermal_is_a

    def free_material_micro_host(self) -> int:
        return int(self.free_material.to_numpy().astype(np.int64).sum(dtype=np.int64))
