"""M5 独立物理配置。

故意不继承旧 Config：M5 不允许 w/u/theta/sigma 等 Stage1 遗传旋钮继续作为隐藏行为轴。
这里的参数只描述世界尺度、守恒常数、局部作用半径和工程容量。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from typing import Any


@dataclass
class M5Config:
    # ---- 世界 / 工程容量 ----
    seed: int = 0
    grid: int = 192
    steps: int = 8000
    n_init: int = 1200
    n_max: int = 6000
    max_bonds: int = 24000
    genome_max_instructions: int = 128
    chemical_channels: int = 3

    # ---- 初始条件 ----
    init_energy: float = 0.30
    total_matter_quanta: int = 6000  # active + nascent + free matter 的总物质量子

    # ---- 自由能资源场 ----
    resource_base: float = 1.0
    resource_patch: float = 0.8
    resource_regen: float = 0.0006
    init_resource_frac: float = 1.0
    uptake_cap: float = 0.012
    uptake_scale: float = 0.012

    # ---- 化学场 ----
    chemical_diffusion: float = 0.25
    chemical_decay: float = 0.97
    chemical_emit_scale: float = 0.02
    chemical_emit_cost_per_unit: float = 0.0002

    # ---- 环境损伤 ----
    damage_base: float = 0.0035
    damage_patch: float = 0.6

    # ---- 基础耗散 / 运动 ----
    maintenance: float = 0.0015
    reaction_exec_cost_per_instruction: float = 0.00001
    state_write_cost_per_unit: float = 0.00001
    substrate_write_scale: float = 1.0
    substrate_write_cost_per_unit: float = 0.00001
    force_scale: float = 0.20
    # 对最终实际位移收费；来源可以是程序力、接触排斥或 bond 力，避免“弹力免费移动”。
    movement_cost: float = 0.0004
    v_max: float = 1.0
    noise: float = 0.02

    # ---- 接触力学 ----
    unit_radius: float = 0.45
    contact_radius: float = 1.00
    repulsion_k: float = 0.20
    contact_damage_k: float = 0.0005

    # ---- bond ----
    bond_radius: float = 1.10
    bond_rest_length: float = 0.90
    bond_spring_k: float = 0.15
    bond_break_distance: float = 1.80
    bond_create_cost: float = 0.002
    bond_maintenance_cost: float = 0.00002
    bond_flux_k: float = 0.01
    bond_flux_max: float = 0.02
    bond_flux_loss: float = 0.05
    bond_energy_floor: float = 0.0

    # ---- 构造 / 信息复制 ----
    construction_radius: float = 0.90
    construction_threshold: float = 0.5
    construction_start_cost: float = 0.01
    construction_energy_scale: float = 0.05
    construction_min_seed_energy: float = 0.02
    construction_max_seed_energy: float = 0.20
    copy_bandwidth_instructions: int = 4
    copy_cost_per_instruction: float = 0.0005
    copy_point_error_rate: float = 0.002
    copy_insert_rate: float = 0.001
    copy_delete_rate: float = 0.001
    copy_duplicate_rate: float = 0.001
    construction_timeout_steps: int = 2048

    # ---- M4 外部持久状态 ----
    persistent_substrate_enabled: bool = True

    def __post_init__(self) -> None:
        if self.grid <= 0:
            raise ValueError("grid 必须 > 0")
        if not (0 <= self.n_init <= self.n_max):
            raise ValueError("n_init 必须位于 [0,n_max]")
        if self.total_matter_quanta < self.n_init:
            raise ValueError("total_matter_quanta 不能小于初始 active unit 数")
        if self.total_matter_quanta > self.n_max:
            raise ValueError(
                "默认正式配置要求 total_matter_quanta <= n_max；否则工程容量会先于物理物质总量截断"
            )
        if self.max_bonds <= 0:
            raise ValueError("max_bonds 必须 > 0")
        if self.genome_max_instructions <= 0:
            raise ValueError("genome_max_instructions 必须 > 0")
        if self.copy_bandwidth_instructions <= 0:
            raise ValueError("copy_bandwidth_instructions 必须 > 0")
        if not (0.0 <= self.bond_flux_loss < 1.0):
            raise ValueError("bond_flux_loss 必须位于 [0,1)")
        for name in (
            "copy_point_error_rate",
            "copy_insert_rate",
            "copy_delete_rate",
            "copy_duplicate_rate",
        ):
            value = float(getattr(self, name))
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} 必须位于 [0,1]")
        structural_total = (
            float(self.copy_insert_rate)
            + float(self.copy_delete_rate)
            + float(self.copy_duplicate_rate)
        )
        if structural_total > 1.0:
            raise ValueError("insert/delete/duplicate 三种结构复制误差概率之和必须 <= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "M5Config":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})
