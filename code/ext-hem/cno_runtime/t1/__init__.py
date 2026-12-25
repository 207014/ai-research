"""T1 仪器：最小世界、可识别性预检、四臂闭环逆熵、K1–K10 连续性、平凡构造回归。

严格按 `manifests/T1_manifest.json`（revision 10）与 `docs/T1-G4.1口径修订.md` 实现。
**纯标准库**：不 import torch/numpy，保证逐位可复算。

只读借用（不搬代码）自 `D:\\局部误差` 的判据设计：
- 闭环轨迹逆熵 + 冻结 / 随机动作 / 无动作三种对照（其 roadmap 行「闭环逆熵度量」）
- 可识别性预检（其把 held=0 定位为切分可识别性失败，而非表示失败）
- checkpoint 位级精度（其 `checkpoint_max_abs_diff = 0.0` 作为 K3 的标准）
"""

from __future__ import annotations

__all__ = ["spec", "world", "estimator", "instrument", "continuity", "runner"]