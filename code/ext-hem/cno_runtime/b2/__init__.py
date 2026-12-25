"""B2：多手共享主脑（Route Task v1）。

规格：`docs/B2理论关卡.md`（冻结）。

```text
world.py       隐藏路线任务（16 情境、64 条路线、ε=0.10 假成功、带成本）
brain.py       经验账本（append-only、幂等）+ 策略版本（可回滚）+ 验证门 + checkpoint
hand.py        手（独立主体：自己的状态、自己的 checkpoint、自己的恢复）
experiment.py  三组对照 A/B/C、指标、恢复验证、收据
```
"""

from __future__ import annotations
