"""集中配置。主要参数都在这里；少量实现常量（子代位置抖动、并查集邻域等）
写在对应代码处，并在 RULES.md 的"实现细节"表里逐条列出，避免"参数藏在代码里"。

刻意不放进配置的东西（它们属于"被观察的涌现结构"，不属于规则）：
细胞、膜、组织、神经元、突触、适应度函数、全局评分。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
import json
from typing import Any


@dataclass
class Config:
    # ---- 世界 ----
    seed: int = 0
    grid: int = 192                 # 环面网格边长（单位：格）
    steps: int = 8000               # 一次实验的步数（与正式实验协议一致）
    # ---- 粒子 ----
    n_init: int = 1200              # 初始粒子数
    n_max: int = 6000               # 硬容量上限（空间有限的近似）
    init_energy: float = 0.30       # 初始储能
    markers: int = 3                # 标记（化学信号）种类数
    # ---- 资源场 ----
    resource_base: float = 1.0      # 资源目标场均值
    resource_patch: float = 0.8     # 静态斑块幅度（0 = 均匀）
    resource_regen: float = 0.0006  # 每步向目标场恢复比例
    init_resource_frac: float = 1.0  # 初始资源 = 目标场的这个比例（初始条件，不是规则）
    absorb_cap: float = 0.012       # 单粒子单步最大吸能
    # ---- 标记场（化学信号）----
    emit_rate: float = 0.02         # 每粒子每步沉积量（固定物理属性，非可进化策略）
    marker_diffusion: float = 0.25  # 每步扩散混合系数 k
    marker_decay: float = 0.97      # 每步保留比例
    # ---- 损伤场 ----
    damage_base: float = 0.0035    # 损伤基准（v0.2 标定值）
    damage_patch: float = 0.6      # 损伤空间不均匀幅度
    shield_half: float = 1.5        # 化学遮蔽半饱和浓度（自身标记浓度）
    nb_half: float = 2.0            # 接触遮蔽半饱和邻域粒子数（暴露度随邻居数下降）
    # ---- 能量成本 ----
    maintenance: float = 0.0015     # 每步维持成本（v0.2 标定值）
    move_cost: float = 0.0004       # 速度平方成本系数
    emit_cost: float = 0.0002       # 每步分泌成本（所有粒子固定）
    division_cost: float = 0.05     # 分裂损耗
    # ---- 运动 ----
    force_scale: float = 1.0        # 化学梯度 -> 速度的比例
    v_max: float = 1.0              # 每步最大位移（格）
    noise: float = 0.02             # 布朗噪声强度
    # ---- 基因组（可进化量，只有这五个）----
    init_w_std: float = 0.7         # 初始响应系数标准差
    init_u: float = 0.004           # 初始摄取率
    init_theta: float = 0.50        # 初始分裂阈值（能量）
    init_sigma: float = 0.02        # 初始突变率
    w_min: float = -4.0
    w_max: float = 4.0
    u_min: float = 0.0005
    u_max: float = 0.020
    theta_min: float = 0.05
    theta_max: float = 5.0
    sigma_min: float = 0.0005
    sigma_max: float = 0.30
    marker_mut_prob: float = 0.01   # 每次复制改变标记种类的概率
    # ---- M3A：开放遗传载体（默认关闭；关闭时不得改变 M2 行为）----
    open_genome_enabled: bool = False
    genome_max_words: int = 64       # 工程显存上限，不是生物学“最多 64 个基因”
    genome_init_words: int = 8       # 开放模式下初始遗传描述长度
    genome_point_rate: float = 0.0   # 每次出生发生一次 word 位翻转的概率
    genome_insert_rate: float = 0.0  # 每次出生插入一个随机 word 的概率
    genome_delete_rate: float = 0.0  # 每次出生删除一个 word 的概率
    genome_duplicate_rate: float = 0.0  # 每次出生重复一个连续片段的概率
    genome_copy_cost_per_word: float = 0.0  # 每复制一个 32-bit word 的额外能量成本
    # ---- M3B：最低层局部反应语义（默认关闭；scratch 每步清零，没有跨时间记忆）----
    genome_program_enabled: bool = False
    genome_exec_cost_per_word: float = 0.0  # 每步执行一个有效 word 的能量成本；正式值需另行标定
    # ---- M4A：跨时间内部物理状态（默认关闭；不是 memory/neuron 模块）----
    persistent_state_enabled: bool = False
    # 按实际 |state_new-state_old| 计费；正式尺度必须先预注册，机制测试可为 0。
    persistent_state_write_cost_per_unit: float = 0.0
    # ---- M4B：世界中的持久局部 substrate（默认关闭；不是“外部记忆/工具”模块）----
    persistent_substrate_enabled: bool = False
    # genome 输出乘这个物理尺度后成为当前位置的写入请求；场值固定夹在 [-1,1]。
    persistent_substrate_write_scale: float = 1.0
    # 按每个个体自己的 |写入请求| 计费；即使多个请求互相抵消，也各自支付物理作用成本。
    persistent_substrate_write_cost_per_unit: float = 0.0
    # ---- Stage 2A：接触能量转移（默认关闭；tau=0 必须与 stage1-frozen 逐位一致）----
    transfer_tau: float = 0.0       # 接触转移速率（0 = 关闭，旧行为不变）
    transfer_lambda: float = 0.1    # 转移损耗比例（每笔转移的损耗计入耗散）
    transfer_max_frac: float = 0.2  # 单粒子单步转出能量上限（相对自身能量，数值安全夹）
    # ---- 观测 ----
    dense_nb: int = 6               # "密集粒子"判定：3×3 邻域内粒子数下限（几何密度，不是能量/标记）
    sparse_nb: int = 2              # "稀疏粒子"判定：3×3 邻域内粒子数上限
    sample_every: int = 100         # 每多少步采样一次指标
    frame_every: int = 50           # 每多少步记录一帧（用于出图）
    record_frames: bool = False
    min_cluster: int = 30           # "大团簇"的最小粒子数
    persistence_steps: int = 300    # 原细胞持续性判定窗口
    persistence_min_follow: int = 20  # 持续性判定时后续同一团簇需达到的规模
    min_persist_frac: float = 0.5   # 300 步后原团簇 pid 仍落在同一团簇的最低比例
    min_boundary_ratio: float = 1.5  # 标记富集比阈值（原"边界比"）
    ring_width: int = 3             # 边界比的外环宽度
    dense_div_nb: int = 5           # 分裂局域化判定：父粒子 3×3 邻域内的粒子数阈值（不是占据格数）

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
