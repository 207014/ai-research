"""T2 能力实验：多情境世界 + 绑定的主体类 B1/B2 + 迁移与反作弊判据。

预注册依据：`docs/T2理论关卡.md` v2（G3 双签：t1-critic 闭环、t1-deriver 闭环）。
**纯标准库**；网格与解析 floor 复用 T1 的机器（两世界结构同构）。

模块：
- `world`    8 情境 → 2 个平衡类；训练 {0,1,2,3} / holdout {4,5,6,7} 不相交
- `subject`  计数表主体（B1 不含情境身份 / B2 含情境身份），带 I1–I6 接口
- `runner`   训练 → 未见情境评估 + C0/K5/K6 + T-label/T-source + cluster bootstrap
"""

from __future__ import annotations

__all__ = ["world", "subject", "runner"]