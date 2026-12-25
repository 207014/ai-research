"""M5 world fields: free energy, free matter, chemicals, damage, persistent substrate."""
from __future__ import annotations

import numpy as np
import taichi as ti
from scipy.ndimage import gaussian_filter

from . import init_vulkan
from . import kernels as legacy_kernels
from .m5_config import M5Config


class M5Fields:
    def __init__(self, cfg: M5Config):
        init_vulkan()
        self.cfg = cfg
        G, C = int(cfg.grid), int(cfg.chemical_channels)
        self.G, self.C = G, C

        self.resource = ti.field(dtype=ti.f32, shape=(G, G))
        self.target = ti.field(dtype=ti.f32, shape=(G, G))
        self.damage = ti.field(dtype=ti.f32, shape=(G, G))
        self.chemical_a = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.chemical_b = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.chemical_is_a = True
        self.grad = ti.field(dtype=ti.f32, shape=(C + 1, 2, G, G))

        # Exact material ledger: one integer quantum equals one primitive unit body.
        self.free_matter = ti.field(dtype=ti.i32, shape=(G, G))

        # M4B retained physical state.
        self.persistent_substrate = ti.field(dtype=ti.f32, shape=(G, G))
        self.substrate_delta = ti.field(dtype=ti.f32, shape=(G, G))

        # Deterministic uptake / chemical write buffers.
        self.resource_demand = ti.field(dtype=ti.f32, shape=(G, G))
        self.resource_scale = ti.field(dtype=ti.f32, shape=(G, G))
        self.chemical_delta = ti.field(dtype=ti.f32, shape=(C, G, G))

        self._initialize_numpy()

    def _initialize_numpy(self) -> None:
        cfg = self.cfg
        G = self.G
        rng = np.random.default_rng(int(cfg.seed) * 1000003 + 17)

        noise = rng.standard_normal((G, G))
        noise = gaussian_filter(noise, sigma=max(1.0, G / 32.0), mode="wrap")
        scale = float(np.abs(noise).max()) + 1e-12
        target = cfg.resource_base * (1.0 + cfg.resource_patch * noise / scale)
        target = np.clip(target, 0.05, None).astype(np.float32)
        resource = (target * cfg.init_resource_frac).astype(np.float32)

        d = rng.standard_normal((G, G))
        d = gaussian_filter(d, sigma=max(1.0, G / 16.0), mode="wrap")
        d -= d.min()
        d /= float(d.max()) + 1e-12
        damage = np.clip(
            cfg.damage_base * (1.0 + cfg.damage_patch * (2.0 * d - 1.0)),
            0.0,
            None,
        ).astype(np.float32)

        free_quanta = int(cfg.total_matter_quanta) - int(cfg.n_init)
        matter = np.zeros((G, G), dtype=np.int32)
        if free_quanta > 0:
            # Each quantum remains indivisible; random locations are an initial condition, not dynamics.
            cells = rng.integers(0, G * G, size=free_quanta, dtype=np.int64)
            np.add.at(matter.ravel(), cells, 1)

        self.target.from_numpy(target)
        self.resource.from_numpy(resource)
        self.damage.from_numpy(damage)
        self.chemical_a.fill(0.0)
        self.chemical_b.fill(0.0)
        self.free_matter.from_numpy(matter)
        self.persistent_substrate.fill(0.0)
        self.reset_step_buffers()

    def chemical_current(self):
        return self.chemical_a if self.chemical_is_a else self.chemical_b

    def reset_step_buffers(self) -> None:
        self.resource_demand.fill(0.0)
        self.resource_scale.fill(1.0)
        self.chemical_delta.fill(0.0)
        self.substrate_delta.fill(0.0)

    def step_regen(self) -> None:
        legacy_kernels.regen(self.resource, self.target, self.G, self.cfg.resource_regen)

    def step_diffuse_chemicals(self) -> None:
        src = self.chemical_a if self.chemical_is_a else self.chemical_b
        dst = self.chemical_b if self.chemical_is_a else self.chemical_a
        legacy_kernels.diffuse_decay(
            src,
            dst,
            self.G,
            self.C,
            self.cfg.chemical_diffusion,
            self.cfg.chemical_decay,
        )
        self.chemical_is_a = not self.chemical_is_a

    def compute_gradients(self) -> None:
        legacy_kernels.gradients(
            self.resource,
            self.chemical_current(),
            self.grad,
            self.G,
            self.C,
        )

    def total_matter_quanta_host(self) -> int:
        return int(self.free_matter.to_numpy().astype(np.int64).sum())
