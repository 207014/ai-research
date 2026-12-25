"""GPU 主循环（v2）：全部状态与逐粒子逻辑都在 GPU；分裂/突变/空槽回收也是 GPU kernel。

与 v1 的区别：v1 把分裂记账放在 host（每步回传 alive/energy），v2 用
`mark_eligible → rebuild_free → divide_serial` 三个 kernel 在 GPU 内完成，
EngineGPU.step() 里**没有任何 to_numpy() 回传**（观测除外）。

约束（与 CPU reference 的差异必须写明）：
- GPU f32 + 计数器 RNG；CPU 是 f64 + numpy RNG，轨迹必然分叉，验收看统计/生态结论；
- `divide_serial` 用串行循环保证"父代升序、空槽升序"的确定性分配；
- 不做能量账本（GPU f32 无法满足 CPU 的 <1e-9 账本，账本另在 CPU f64 复核）。
"""

from __future__ import annotations

import numpy as np
import taichi as ti

from ..config import Config
from ..world import Fields
from . import init_vulkan
from .fields import GPUFields
from .particles import GPUParticles
from . import kernels


class EngineGPU:
    def __init__(self, cfg: Config):
        init_vulkan()
        self.cfg = cfg
        if cfg.genome_program_enabled and not cfg.open_genome_enabled:
            raise ValueError("genome_program_enabled=True 要求 open_genome_enabled=True")
        if cfg.persistent_state_enabled and not cfg.genome_program_enabled:
            raise ValueError("persistent_state_enabled=True 要求 genome_program_enabled=True")
        if cfg.persistent_substrate_enabled and not cfg.genome_program_enabled:
            raise ValueError("persistent_substrate_enabled=True 要求 genome_program_enabled=True")
        self.rng = np.random.default_rng(cfg.seed)
        cpu_fields = Fields(cfg, np.random.default_rng(cfg.seed * 1000003 + 17))
        self.fields = GPUFields(cfg)
        self.fields.load_from_cpu_fields(cpu_fields)
        self.parts = GPUParticles(cfg)
        self._init_particles()
        self.t = 0
        self.div_total = 0
        N = int(cfg.n_max)
        self.eligible = ti.field(dtype=ti.i32, shape=N)
        self.free_list = ti.field(dtype=ti.i32, shape=N)
        self.free_count = ti.field(dtype=ti.i32, shape=1)
        self.pid_counter = ti.field(dtype=ti.i32, shape=1)
        self.div_dense_counter = ti.field(dtype=ti.i32, shape=1)
        free0 = np.zeros(N, dtype=np.int32)
        free0[: N - int(cfg.n_init)] = np.arange(int(cfg.n_init), N, dtype=np.int32)
        self.free_list.from_numpy(free0)
        self.free_count[0] = int(N - cfg.n_init)
        self.pid_counter[0] = int(cfg.n_init)
        self.div_dense_counter[0] = 0

    def _init_particles(self) -> None:
        cfg, rng, p = self.cfg, self.rng, self.parts
        n, N, C = int(cfg.n_init), int(cfg.n_max), int(cfg.markers)
        x = np.zeros(N); y = np.zeros(N); energy = np.zeros(N)
        w = np.zeros((N, C + 1)); marker = np.zeros(N, np.int32)
        u = np.zeros(N); theta = np.zeros(N); sigma = np.zeros(N)
        age = np.zeros(N, np.int32); pid = np.zeros(N, np.int32); lineage = np.zeros(N, np.int32)
        alive = np.zeros(N, np.int32)
        genome_len = np.zeros(N, np.int32)
        genome_words = np.zeros((N, int(cfg.genome_max_words)), np.uint32)

        x[:n] = rng.random(n) * cfg.grid
        y[:n] = rng.random(n) * cfg.grid
        energy[:n] = cfg.init_energy
        w[:n] = rng.normal(0.0, cfg.init_w_std, (n, C + 1))
        marker[:n] = rng.integers(0, C, n)
        u[:n] = cfg.init_u
        theta[:n] = cfg.init_theta
        sigma[:n] = cfg.init_sigma
        pid[:n] = np.arange(n)
        lineage[:n] = np.arange(n)
        alive[:n] = 1
        if cfg.open_genome_enabled:
            genome_len[:n] = int(cfg.genome_init_words)

        p.pos_x.from_numpy(x.astype(np.float32))
        p.pos_y.from_numpy(y.astype(np.float32))
        p.energy.from_numpy(energy.astype(np.float32))
        p.w.from_numpy(w.astype(np.float32))
        p.marker.from_numpy(marker.astype(np.int32))
        p.u.from_numpy(u.astype(np.float32))
        p.theta.from_numpy(theta.astype(np.float32))
        p.sigma.from_numpy(sigma.astype(np.float32))
        p.age.from_numpy(age)
        p.pid.from_numpy(pid)
        p.lineage.from_numpy(lineage)
        p.alive.from_numpy(alive)
        p.genome_len.from_numpy(genome_len)
        p.genome_words.from_numpy(genome_words)
        p.program_state.fill(0.0)
        p.program_state_delta.fill(0.0)
        p.program_state_write_amount.fill(0.0)
        p.program_substrate_write.fill(0.0)
        p.program_substrate_write_amount.fill(0.0)

    # ---------- 一步（全 GPU，无 host 记账） ----------

    def step(self) -> None:
        cfg = self.cfg
        p = self.parts
        p.step_particle_phase(self.fields, self.t)
        p.apply_death()
        kernels.mark_eligible(p.alive, p.energy, p.theta, self.eligible, p.N)
        kernels.rebuild_free(p.alive, self.free_list, self.free_count, p.N)
        before = 0  # 分母只用于统计，不参与规则
        kernels.divide_serial(
            p.alive, self.eligible, p.energy, p.theta,
            p.w, p.marker, p.u, p.sigma,
            p.pid, p.lineage, p.age, p.pos_x, p.pos_y,
            self.free_list, self.free_count, self.pid_counter,
            self.fields.nb, self.div_dense_counter, int(cfg.dense_div_nb),
            p.N, float(self.fields.G), p.C, int(cfg.seed), int(self.t),
            cfg.division_cost, cfg.marker_mut_prob,
            cfg.w_min, cfg.w_max, cfg.u_min, cfg.u_max,
            cfg.theta_min, cfg.theta_max, cfg.sigma_min, cfg.sigma_max,
            p.genome_len, p.genome_words,
            p.program_state, int(bool(cfg.persistent_state_enabled)),
            int(bool(cfg.open_genome_enabled)), int(cfg.genome_max_words),
            cfg.genome_copy_cost_per_word,
            cfg.genome_point_rate, cfg.genome_insert_rate,
            cfg.genome_delete_rate, cfg.genome_duplicate_rate,
        )
        kernels.increment_age(p.alive, p.age, p.N)
        self.t += 1

    def alive_count(self) -> int:
        return int(self.parts.alive.to_numpy().sum())

    def division_counts(self) -> tuple[int, int]:
        """累计分裂数/密集区分裂数。只在采样或验收时回传两个标量。"""
        total = int(self.pid_counter[0]) - int(self.cfg.n_init)
        return total, int(self.div_dense_counter[0])
