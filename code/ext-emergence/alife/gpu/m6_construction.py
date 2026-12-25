"""M6 construction bookkeeping for real-mass budding and finite-bandwidth heredity."""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .m6_config import M6Config


class _PidCounterHostView:
    """Single-value host/checkpoint view over the two-word device PID counter."""

    def __init__(self, owner: "M6Construction"):
        self.owner = owner

    def __getitem__(self, index: int) -> int:
        if int(index) != 0:
            raise IndexError(index)
        return self.owner.pid_counter_host()

    def __setitem__(self, index: int, value: int) -> None:
        if int(index) != 0:
            raise IndexError(index)
        self.owner.set_pid_counter_host(int(value))

    def to_numpy(self) -> np.ndarray:
        return np.asarray([self.owner.pid_counter_host()], dtype=np.int64)

    def from_numpy(self, values: np.ndarray) -> None:
        a = np.asarray(values).reshape(-1)
        if a.size != 1:
            raise ValueError(f"pid_counter checkpoint shape must contain one value, got {a.shape}")
        self.owner.set_pid_counter_host(int(a[0]))


class M6Construction:
    def __init__(self, cfg: M6Config):
        init_vulkan()
        N = int(cfg.n_max)
        self.N = N
        self.free_units = ti.field(dtype=ti.i32, shape=N)
        self.free_count = ti.field(dtype=ti.i32, shape=1)
        # Taichi/Vulkan 1.7.4 can alias an i64 scalar with neighboring i32 scalars. Keep the
        # monotonic 63-bit coordinate as two exact u32 device words; host/checkpoint code sees
        # one int64 value through pid_counter above.
        self.pid_counter_lo = ti.field(dtype=ti.u32, shape=1)
        self.pid_counter_hi = ti.field(dtype=ti.u32, shape=1)
        self.pid_counter = _PidCounterHostView(self)
        self.unit_capacity_blocked = ti.field(dtype=ti.i32, shape=1)
        self.genome_capacity_blocked = ti.field(dtype=ti.i32, shape=1)

        # Child-directed material requests. Demand is accumulated by donor/state before commit.
        self.build_request_material = ti.field(dtype=ti.i32, shape=(N, 4))
        self.build_actual_material = ti.field(dtype=ti.i32, shape=(N, 4))
        self.builder_demand = ti.field(dtype=ti.i32, shape=(N, 4))
        self.builder_total_demand = ti.field(dtype=ti.i32, shape=N)

        self.free_units.from_numpy(np.arange(N, dtype=np.int32))
        self.free_count[0] = N
        self.set_pid_counter_host(int(cfg.n_init))
        self.unit_capacity_blocked[0] = 0
        self.genome_capacity_blocked[0] = 0
        self.build_request_material.fill(0)
        self.build_actual_material.fill(0)
        self.builder_demand.fill(0)
        self.builder_total_demand.fill(0)

    def pid_counter_host(self) -> int:
        return (int(self.pid_counter_hi[0]) << 32) | int(self.pid_counter_lo[0])

    def set_pid_counter_host(self, value: int) -> None:
        value = int(value)
        if value < 0 or value >= (1 << 63):
            raise ValueError("M6 pid counter must stay in non-negative signed-64 range")
        self.pid_counter_lo.from_numpy(np.asarray([value & 0xFFFFFFFF], dtype=np.uint32))
        self.pid_counter_hi.from_numpy(np.asarray([(value >> 32) & 0xFFFFFFFF], dtype=np.uint32))

    def blocked_host(self) -> dict[str, int]:
        return {
            "unit": int(self.unit_capacity_blocked[0]),
            "genome": int(self.genome_capacity_blocked[0]),
        }
