"""C1 学习器：2 状态贝叶斯滤波 + 在线 EM。

规格 `docs/C1-核心主体完全体-方案书.md` §4。

模型（充分小，可证收敛）：

```text
情境 c ∈ {0,1}：episode 内固定，episode 间独立均匀（环境会给 episode 边界，不给 c）
发射 q(c,a) = π      if a == c
            = 1 - π  otherwise
```

- 滤波：`log_odds += ln(q(1,a|o) / q(0,a|o))`，`π` 正确时这就是精确后验。
- EM：E 步用后验把每次观测摊到「对齐/不对齐」两组期望计数；M 步是单参数 π 的
  Laplace 极大似然 —— 因此在线 EM 在真模型类内收敛到真 π。
- `no_action` 臂：学习照做，但预测对被积掉的动作取均匀边缘 ⇒ 恒 0.5 ⇒ 损失恒 ln2。
- `frozen` 臂：不更新信念、不更新参数 ⇒ 预测恒 0.5 ⇒ 损失恒 ln2（零效应对照）。
- `prior_only`（仅诊断）：参数冻结在初值、信念照更新 ⇒ 量出「先验本身贡献了多少 Δ」。
"""

from __future__ import annotations

import math

from .state import (
    ALPHA,
    ARM_FROZEN,
    ARM_NO_ACTION,
    h2f,
    f2h,
)

_EPS = 1e-300


def sigmoid(value: float) -> float:
    """数值稳定的 logistic。"""
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def emission(pi: float, context: int, action: int) -> float:
    return pi if int(action) == int(context) else 1.0 - pi


def predict(state: dict, action: int, arm: str) -> float:
    """先验预测 P(o=1 | 已观测历史, a)。必须在观测之前调用。"""
    if arm == ARM_NO_ACTION:
        return 0.5
    if arm == ARM_FROZEN:
        return 0.5
    pi = h2f(state["pi"])
    post = sigmoid(h2f(state["belief_log_odds"]))
    return post * emission(pi, 1, action) + (1.0 - post) * emission(pi, 0, action)


def log_loss(p: float, observation: int) -> float:
    p = min(max(float(p), _EPS), 1.0 - 1e-16)
    return -math.log(p if int(observation) == 1 else 1.0 - p)


def learn(state: dict, action: int, observation: int, *, update_pi: bool = True) -> dict:
    """观测之后的一步：滤波 + （可选）EM 参数更新。返回新的状态字典。"""
    pi = h2f(state["pi"])
    q1 = emission(pi, 1, action)
    q0 = emission(pi, 0, action)
    like1 = q1 if observation == 1 else 1.0 - q1
    like0 = q0 if observation == 1 else 1.0 - q0
    log_odds = h2f(state["belief_log_odds"]) + math.log(like1 / like0)
    post = sigmoid(log_odds)

    counts = state["counts"]
    aligned_n = h2f(counts["aligned_n"])
    aligned_one = h2f(counts["aligned_one"])
    misaligned_n = h2f(counts["misaligned_n"])
    misaligned_one = h2f(counts["misaligned_one"])

    if action == 1:
        aligned_n += post
        aligned_one += post * observation
        misaligned_n += 1.0 - post
        misaligned_one += (1.0 - post) * observation
    else:
        aligned_n += 1.0 - post
        aligned_one += (1.0 - post) * observation
        misaligned_n += post
        misaligned_one += post * observation

    new = dict(state)
    new["belief_log_odds"] = f2h(log_odds)
    if update_pi:
        # M 步：对齐时的 1 与不对齐时的 0 都是「证据一致」，合并成一个 π 的极大似然。
        numerator = aligned_one + (misaligned_n - misaligned_one) + ALPHA
        denominator = aligned_n + misaligned_n + 2.0 * ALPHA
        new["pi"] = f2h(numerator / denominator)
        new["counts"] = {
            "aligned_n": f2h(aligned_n),
            "aligned_one": f2h(aligned_one),
            "misaligned_n": f2h(misaligned_n),
            "misaligned_one": f2h(misaligned_one),
        }
    return new


def posterior(state: dict) -> float:
    """诊断：当前对 c=1 的后验。"""
    return sigmoid(h2f(state["belief_log_odds"]))
