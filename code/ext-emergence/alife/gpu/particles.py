"""全 GPU 粒子 SoA 状态与粒子相位封装。

数据布局（规约 §30）：每种属性一整排，不存 Python object。GPU-2~6 已全部接通：
局部读场、趋化/移动、摄取/分泌/成本/损伤、死亡均由本对象调用 kernel；分裂/突变/
空槽回收由 EngineGPU 调度。容量 `N` 只是工程上限，不是生命规则。

pid/lineage/age 是观察字段；生存规则禁止读取 lineage/age，pid 仅作为计数器 RNG 的稳定键，
用于让同 seed 的 GPU 运行不依赖线程调度顺序。
"""

from __future__ import annotations

import numpy as np
import taichi as ti

from ..config import Config
from . import init_vulkan
from . import kernels


class GPUParticles:
    def __init__(self, cfg: Config, capacity: int | None = None):
        init_vulkan()
        self.cfg = cfg
        self.C = int(cfg.markers)
        self.N = int(cfg.n_max if capacity is None else capacity)
        if self.N <= 0:
            raise ValueError("capacity 必须 > 0")
        n = self.N
        # 状态（GPU-2 只读使用 pos/alive）
        self.pos_x = ti.field(dtype=ti.f32, shape=n)
        self.pos_y = ti.field(dtype=ti.f32, shape=n)
        self.energy = ti.field(dtype=ti.f32, shape=n)
        self.alive = ti.field(dtype=ti.i32, shape=n)
        # 基因组占位（GPU-6 才计算）
        self.w = ti.field(dtype=ti.f32, shape=(n, self.C + 1))
        self.marker = ti.field(dtype=ti.i32, shape=n)
        self.u = ti.field(dtype=ti.f32, shape=n)
        self.theta = ti.field(dtype=ti.f32, shape=n)
        self.sigma = ti.field(dtype=ti.f32, shape=n)
        # M3A：不透明、可变长的 32-bit 遗传描述。MAX 只是显存预留上限。
        self.genome_max_words = int(cfg.genome_max_words)
        if self.genome_max_words <= 0:
            raise ValueError("genome_max_words 必须 > 0")
        if not (0 <= int(cfg.genome_init_words) <= self.genome_max_words):
            raise ValueError("genome_init_words 必须位于 [0, genome_max_words]")
        self.genome_len = ti.field(dtype=ti.i32, shape=n)
        self.genome_words = ti.field(dtype=ti.u32, shape=(n, self.genome_max_words))
        # M3B 单步工作区与动作输出：每次 eval 都重置，不进入 checkpoint，因此不是记忆。
        self.program_scratch = ti.field(dtype=ti.f32, shape=(n, 8))
        self.program_move_x = ti.field(dtype=ti.f32, shape=n)
        self.program_move_y = ti.field(dtype=ti.f32, shape=n)
        self.program_u_log = ti.field(dtype=ti.f32, shape=n)
        self.program_emit_log = ti.field(dtype=ti.f32, shape=n)
        # M4A：每个 genome 位置对应一个跨时间持续的内部物理状态。
        # state_delta / write_amount 只是单步提交缓冲，不进入 checkpoint。
        self.program_state = ti.field(dtype=ti.f32, shape=(n, self.genome_max_words))
        self.program_state_delta = ti.field(dtype=ti.f32, shape=(n, self.genome_max_words))
        self.program_state_write_amount = ti.field(dtype=ti.f32, shape=n)
        # M4B：对当前位置持久世界 substrate 的单步写入请求/计费量。
        self.program_substrate_write = ti.field(dtype=ti.f32, shape=n)
        self.program_substrate_write_amount = ti.field(dtype=ti.f32, shape=n)
        # 观测 id（只用于观察，禁止进入生存规则）
        self.age = ti.field(dtype=ti.i32, shape=n)
        self.pid = ti.field(dtype=ti.i32, shape=n)
        self.lineage = ti.field(dtype=ti.i32, shape=n)
        # 读场输出缓冲
        self.ix = ti.field(dtype=ti.i32, shape=n)
        self.iy = ti.field(dtype=ti.i32, shape=n)
        self.res_local = ti.field(dtype=ti.f32, shape=n)
        self.mk_local = ti.field(dtype=ti.f32, shape=(n, self.C))
        self.dmg_local = ti.field(dtype=ti.f32, shape=n)
        # GPU-3：趋化速度与位置更新
        self.vx = ti.field(dtype=ti.f32, shape=n)
        self.vy = ti.field(dtype=ti.f32, shape=n)
        # GPU-4：摄取/成本/损伤临时量与标志
        self.demand = ti.field(dtype=ti.f32, shape=n)
        self.cell_ix = ti.field(dtype=ti.i32, shape=n)
        self.cell_iy = ti.field(dtype=ti.i32, shape=n)
        self.cell_id = ti.field(dtype=ti.i32, shape=n)
        self.starved = ti.field(dtype=ti.i32, shape=n)
        self.hurt = ti.field(dtype=ti.i32, shape=n)

    # ---------- 初始化（只在对照/checkpoint 时搬运） ----------

    def load_from_cpu(self, parts) -> None:
        if int(parts.n_max) != self.N:
            raise ValueError(f"GPU 容量 {self.N} 与 CPU n_max {parts.n_max} 不一致；先对齐容量再对照")
        n = self.N
        self.pos_x.from_numpy(np.ascontiguousarray(parts.x.astype(np.float32)))
        self.pos_y.from_numpy(np.ascontiguousarray(parts.y.astype(np.float32)))
        self.energy.from_numpy(np.ascontiguousarray(parts.energy.astype(np.float32)))
        self.alive.from_numpy(np.ascontiguousarray(parts.alive.astype(np.int32)))
        self.w.from_numpy(np.ascontiguousarray(parts.w.astype(np.float32)))
        self.marker.from_numpy(np.ascontiguousarray(parts.marker.astype(np.int32)))
        self.u.from_numpy(np.ascontiguousarray(parts.u.astype(np.float32)))
        self.theta.from_numpy(np.ascontiguousarray(parts.theta.astype(np.float32)))
        self.sigma.from_numpy(np.ascontiguousarray(parts.sigma.astype(np.float32)))
        self.age.from_numpy(np.ascontiguousarray(parts.age.astype(np.int32)))
        self.pid.from_numpy(np.ascontiguousarray(parts.pid.astype(np.int32)))
        self.lineage.from_numpy(np.ascontiguousarray(parts.lineage.astype(np.int32)))
        # CPU 黄金参考没有 M3 开放 genome；CPU→GPU parity 时显式置空。
        self.genome_len.fill(0)
        self.genome_words.fill(0)
        self.program_state.fill(0.0)
        self.program_state_delta.fill(0.0)
        self.program_state_write_amount.fill(0.0)
        self.program_substrate_write.fill(0.0)
        self.program_substrate_write_amount.fill(0.0)
        for fld in (self.ix, self.iy, self.res_local, self.dmg_local):
            fld.fill(0)
        self.mk_local.fill(0.0)

    # ---------- GPU-2：读取局部场 ----------

    def read_fields(self, gpu_fields) -> None:
        """存活粒子读取所在格的资源 / 标记 / 损伤。只读，不写场。"""
        if int(gpu_fields.G) != int(self.cfg.grid) or int(gpu_fields.C) != int(self.C):
            raise ValueError(
                f"fields 配置不匹配：fields G={gpu_fields.G} C={gpu_fields.C}，"
                f"particles cfg grid={self.cfg.grid} C={self.C}"
            )
        kernels.read_local_fields(
            self.pos_x,
            self.pos_y,
            self.alive,
            gpu_fields.resource,
            gpu_fields.marker_current(),
            gpu_fields.damage,
            self.N,
            gpu_fields.G,
            self.C,
            self.ix,
            self.iy,
            self.res_local,
            self.mk_local,
            self.dmg_local,
        )

    # ---------- 取回结果（只用于对照/统计） ----------

    def local_numpy(self) -> dict:
        return {
            "alive": self.alive.to_numpy(),
            "ix": self.ix.to_numpy(),
            "iy": self.iy.to_numpy(),
            "resource": self.res_local.to_numpy(),
            "marker": self.mk_local.to_numpy(),
            "damage": self.dmg_local.to_numpy(),
        }

    # ---------- GPU-3 + GPU-4：一步粒子相位（regen → emit → diffuse → absorb → 移动 → 成本 → 损伤） ----------

    def step_particle_phase(self, gf, step: int, noise: float | None = None) -> None:
        """严格按 CPU engine.step 的场/粒子顺序执行一步（不含死亡与分裂）。

        不做 GPU-5 死亡、不做 GPU-6 分裂/突变；只更新位置、能量、速度，并记录 starved/hurt。
        """
        cfg = self.cfg
        nz = float(cfg.noise if noise is None else noise)
        gf.reset_step_buffers()

        # 1) 资源再生
        gf.step_regen()
        # M3B：在本步动作前读取当前局部物理量。scratch 每步清零，所以这里没有跨时间状态。
        if cfg.genome_program_enabled:
            gf.compute_gradients()
            kernels.eval_genome_program(
                self.pos_x, self.pos_y, self.energy, self.alive, self.marker,
                self.genome_len, self.genome_words,
                gf.resource, gf.marker_current(), gf.damage, gf.grad,
                self.program_scratch, self.program_move_x, self.program_move_y,
                self.program_u_log, self.program_emit_log, self.program_substrate_write,
                self.program_state, self.program_state_delta, self.program_state_write_amount,
                gf.persistent_substrate,
                int(bool(cfg.persistent_state_enabled)), int(bool(cfg.persistent_substrate_enabled)),
                self.N, gf.G, self.C, self.genome_max_words,
            )
            if cfg.persistent_substrate_enabled:
                kernels.accumulate_substrate_writes_serial(
                    self.pos_x, self.pos_y, self.alive, self.program_substrate_write,
                    self.program_substrate_write_amount, gf.persistent_substrate_delta,
                    self.N, gf.G, cfg.persistent_substrate_write_scale,
                )
                kernels.commit_substrate_writes(
                    gf.persistent_substrate, gf.persistent_substrate_delta, gf.G,
                )
        # 2) 分泌（原子加，必须在扩散前）
        if cfg.genome_program_enabled:
            kernels.emit_marker_serial_program(
                self.pos_x, self.pos_y, self.alive, self.marker, self.program_emit_log,
                gf.marker_current(), self.N, gf.G, cfg.emit_rate,
            )
        elif cfg.open_genome_enabled:
            kernels.emit_marker_serial(
                self.pos_x, self.pos_y, self.alive, self.marker, gf.marker_current(),
                self.N, gf.G, cfg.emit_rate,
            )
        else:
            kernels.emit_marker(
                self.pos_x, self.pos_y, self.alive, self.marker, gf.marker_current(),
                self.N, gf.G, cfg.emit_rate,
            )
        # 3) 扩散+衰减
        gf.step_diffuse()
        # 4) 吸收：需求汇总 → 按格缩放 → 实际摄取
        if cfg.genome_program_enabled:
            kernels.demand_sum_serial_program(
                self.pos_x, self.pos_y, self.alive, self.u, self.program_u_log, gf.resource,
                self.demand, self.cell_ix, self.cell_iy, self.cell_id, gf.cell_demand,
                self.N, gf.G, cfg.absorb_cap,
            )
        elif cfg.open_genome_enabled:
            kernels.demand_sum_serial(
                self.pos_x, self.pos_y, self.alive, self.u, gf.resource,
                self.demand, self.cell_ix, self.cell_iy, self.cell_id, gf.cell_demand,
                self.N, gf.G, cfg.absorb_cap,
            )
        else:
            kernels.demand_sum(
                self.pos_x, self.pos_y, self.alive, self.u, gf.resource,
                self.demand, self.cell_ix, self.cell_iy, self.cell_id, gf.cell_demand,
                self.N, gf.G, cfg.absorb_cap,
            )
        kernels.absorb_scale(gf.resource, gf.cell_demand, gf.absorb_scale, gf.G)
        if cfg.open_genome_enabled:
            kernels.absorb_apply_serial(
                self.alive, self.demand, self.cell_ix, self.cell_iy, gf.absorb_scale,
                gf.resource, self.energy, self.N,
            )
        else:
            kernels.absorb_apply(
                self.alive, self.demand, self.cell_ix, self.cell_iy, gf.absorb_scale,
                gf.resource, self.energy, self.N,
            )
        # 5) 梯度 + 6) 趋化/移动（先 clamp 后噪声，与 CPU 同序）
        gf.compute_gradients()
        kernels.taxis_velocity(
            self.pos_x, self.pos_y, self.alive, self.w, self.pid, gf.grad,
            self.N, gf.G, self.C + 1, cfg.v_max, cfg.force_scale, nz,
            int(cfg.seed), int(step), self.vx, self.vy,
        )
        if cfg.genome_program_enabled:
            kernels.add_program_velocity(
                self.alive, self.vx, self.vy, self.program_move_x, self.program_move_y,
                self.N, cfg.v_max,
            )
        kernels.move_particles(
            self.pos_x, self.pos_y, self.vx, self.vy, self.alive, self.N, float(gf.G)
        )
        # 7) 成本
        if cfg.genome_program_enabled:
            kernels.pay_costs_program(
                self.alive, self.vx, self.vy, self.energy, self.genome_len,
                self.program_emit_log, self.program_state_write_amount,
                self.program_substrate_write_amount, self.starved, self.N,
                cfg.maintenance, cfg.move_cost, cfg.emit_cost, cfg.genome_exec_cost_per_word,
                cfg.persistent_state_write_cost_per_unit,
                cfg.persistent_substrate_write_cost_per_unit,
            )
        else:
            kernels.pay_costs(
                self.alive, self.vx, self.vy, self.energy, self.starved, self.N,
                cfg.maintenance, cfg.move_cost, cfg.emit_cost,
            )
        # 8) 占据/邻域 + 损伤
        kernels.count_occupancy(self.pos_x, self.pos_y, self.alive, gf.occ, self.N, gf.G)
        kernels.neighbor_count(gf.occ, gf.nb, gf.G)
        kernels.damage_apply(
            self.pos_x, self.pos_y, self.alive, self.marker, self.energy,
            gf.marker_current(), gf.damage, gf.nb, self.hurt,
            self.N, gf.G, cfg.shield_half, cfg.nb_half,
        )

    def apply_death(self) -> None:
        """GPU-5：本步 starved 或 hurt 的粒子置死（不回收槽位，不做死亡能量账目）。"""
        kernels.kill(self.starved, self.hurt, self.alive, self.N)

    def state_numpy(self) -> dict:
        return {
            "x": self.pos_x.to_numpy(),
            "y": self.pos_y.to_numpy(),
            "energy": self.energy.to_numpy(),
            "alive": self.alive.to_numpy(),
            "vx": self.vx.to_numpy(),
            "vy": self.vy.to_numpy(),
            "starved": self.starved.to_numpy(),
            "hurt": self.hurt.to_numpy(),
        }
