"""Transient candidate bookkeeping for M6 hereditary-fragment interfaces."""
from __future__ import annotations

import taichi as ti

from . import init_vulkan
from .m6_config import M6Config


class M6HGT:
    def __init__(self, cfg: M6Config):
        init_vulkan()
        N = int(cfg.n_max)
        self.N = N
        self.candidate_source = ti.field(dtype=ti.i32, shape=N)
        self.candidate_source_pid = ti.field(dtype=ti.i64, shape=N)
        self.candidate_kind = ti.field(dtype=ti.i32, shape=N)  # 0 none, 1 contact, 2 junction
        self.candidate_slot = ti.field(dtype=ti.i32, shape=N)  # stable only for junctions
        self.candidate_drive = ti.field(dtype=ti.f32, shape=N)
        self.genome_capacity_blocked = ti.field(dtype=ti.i32, shape=1)
        self.candidate_source.fill(-1)
        self.candidate_source_pid.fill(0)
        self.candidate_kind.fill(0)
        self.candidate_slot.fill(-1)
        self.candidate_drive.fill(0.0)
        self.genome_capacity_blocked[0] = 0
