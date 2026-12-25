"""Persistent CNO v1 local information junction storage.

Junction slots are engineering allocation only.  Scientific identity is endpoint PID pair plus
interface-order state, never the storage slot number.
"""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .cno_config import CNOConfig


class CNOJunctions:
    def __init__(self, cfg: CNOConfig):
        init_vulkan()
        self.B = int(cfg.max_junctions)
        self.N = int(cfg.n_max)
        self.C = int(cfg.signal_channels)

        self.alive = ti.field(dtype=ti.i32, shape=self.B)
        self.a = ti.field(dtype=ti.i32, shape=self.B)
        self.b = ti.field(dtype=ti.i32, shape=self.B)
        self.a_pid = ti.field(dtype=ti.i64, shape=self.B)
        self.b_pid = ti.field(dtype=ti.i64, shape=self.B)
        self.order_micro = ti.field(dtype=ti.i32, shape=self.B)
        self.decay_credit = ti.field(dtype=ti.f32, shape=self.B)

        # Engineering censorship detector; a boolean-like flag, never scientific state.
        self.capacity_blocked = ti.field(dtype=ti.i32, shape=1)

        self.alive.fill(0)
        self.a.fill(-1); self.b.fill(-1)
        self.a_pid.fill(0); self.b_pid.fill(0)
        self.order_micro.fill(0); self.decay_credit.fill(0.0)
        self.capacity_blocked.fill(0)

    def count_host(self) -> int:
        return int(np.count_nonzero(self.alive.to_numpy() != 0))

    def order_micro_host(self) -> int:
        alive = self.alive.to_numpy() != 0
        return int(self.order_micro.to_numpy()[alive].astype(np.int64).sum(dtype=np.int64))
