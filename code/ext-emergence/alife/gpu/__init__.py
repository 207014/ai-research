"""GPU 子系统（Taichi/Vulkan）。

规约约束（《培养皿》v1.0）：
- `alife/engine.py` 是永久 CPU reference，本目录不得反向修改它的世界规则；
- 迁移顺序固定：GPU-1 化学场 → GPU-2 粒子读场 → GPU-3 趋化/移动 → GPU-4 摄取/分泌/损伤/能量
  → GPU-5 死亡 → GPU-6 分裂/复制/突变；
- 不每步把完整状态搬回 CPU；只在 checkpoint/统计/渲染时同步；
- 粒子用固定槽位 MAX_PARTICLES + alive 标志，不动态 malloc；
- 随机数用 (global_seed, step, particle_id, channel) 计数器式哈希，保证同 seed 可复现；
- particle_id/parent_id/lineage_id 只用于观察，禁止进入生存规则。

当前进度：M1 已完成并通过正式验收。GPU-1~6 全部实现：化学场、粒子局部读场、
趋化/移动、摄取/分泌/成本/损伤、死亡、分裂/复制/突变/空槽回收全部在 Vulkan kernel；
`EngineGPU.step()` 无逐步 host 状态回传。正式观察只在采样点同步并复用 CPU Observer；
能量守恒由独立审计脚本用 CPU f64 重算 GPU f32 的实际状态变化。
"""

from __future__ import annotations


def init_vulkan() -> None:
    """初始化 Taichi Vulkan 后端（重复调用安全）。"""
    import taichi as ti

    try:
        arch = ti.lang.impl.current_cfg().arch
    except Exception:
        # 尚未初始化
        ti.init(arch=ti.vulkan)
        return
    if arch != ti.vulkan:
        raise RuntimeError(
            f"Taichi 已用其它 arch 初始化（{arch}），GPU 子系统需要 ti.vulkan"
        )
