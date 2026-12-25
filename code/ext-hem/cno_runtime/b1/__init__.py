"""B1 最小能力闭环：同一可恢复主体在延迟事件任务上的经验依赖改善。

严格对应 `docs/CNO-B1-完全执行计划书.md` §16 与 `docs/工作流程.md` 的 G1–G6。
纯标准库，零依赖；不含自然语言、M6、GPU、第三方模型或外部 reward。
"""

from __future__ import annotations

__all__ = ["experiment"]
