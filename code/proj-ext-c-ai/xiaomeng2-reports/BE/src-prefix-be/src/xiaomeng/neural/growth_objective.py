"""生长目标的**聚合契约**：从"原始单位逐维求和"到"逐维信息门"（F3 / T51）。

**问题**（T43-B、T51）

生长的留出误差一直是

```python
sum(abs(observed[i] - prediction[i]) for i in range(len(prediction)))
```

即**原始观察单位的逐维绝对值和**。而观察维的量级极度不均（138 维平均 |值| 0.1283、
10 维 86.44，相差 **674 倍**），于是这个目标约 98% 由那 10 个大幅维决定。生长忠实照办：
它给 `luma_mean` / `luma_std` 长出 basis 28.22 / 31.42、给 `ident_0_chroma` 长出 76.89
——**用结构拟合根本不动的维度**（这三个维的状态转移量严格为 0）。

**T51 的实测结论（三条都与直觉相反，必须先看）**

1. **按变化量大小加权（连续权重）反而更糟**：`obj` 的误差份额从 89.27% **升到 99.90%**、
   top10 占到 **100.00%**、有效维数 2.42 → **1.70**、148 维里 33 维权重恰好为 0。
   ⇒ 它把"少数维主导"换成了"少数维独占"。
2. **按声明尺度归一（路线 a）会把"预测不变化"变成最优**：归一化后
   `不变化 = 0.020644` 反而优于 1-近邻 `0.029815`——**目标里那点可学信号被洗掉了**。
3. **家族分组（路线 c）只能靠硬编码维名前缀**（`src/` 里不存在任何家族声明），
   且 `ori_*`（8 维）会独占 93.86% ⇒ 出局。

**本模块采用的形式（T51 §6.1 的 b4）**：把"信息"做成**二值门**，而不是连续权重。

```text
alive_c = 1  若  mean_{i ∈ support} |target_{i,c} − source_{i,c}| > 0
        = 0  否则
E = ( Σ_c alive_c · |observed_c − prediction_c| ) / ( Σ_c alive_c )
```

三条理由（全部有 T51 的实测支撑）：

- **保住可学信号**：kNN1 仍比"保持不变"低 20.08%；
- **让长在从不变化维上的结构由得分翻转成不得分**：`luma_mean` 26.6011 → **0.0**、
  `ident_0_chroma` 75.7037 → **0.0**（覆盖旧目标已接受改进量的 **13.09%**）；
- **不把目标交给另一批维**：`obj` 份额 89.27% → **90.52%**、有效维数 2.42 → 2.35，
  目标形状几乎不变。

**纪律**

- `alive` **只在 support 上估计**，holdout 用同一个掩码（与 `propose`/`evaluate`
  现有的"holdout 只以标记形式进入提议"的隔离纪律一致）；
- 掩码在**一轮生长开始时钉住**，该轮的 `error_before` 与 `error_after` 必须用**同一份**
  掩码，否则"改善量"会被口径变化污染；
- 分母是**活维数**而不是总维数：这样"逐条证据误差的量级"与"判据 `改进 > 标准误`"
  在活维候选上与旧口径**同尺度**（T51 §4.5：两边同时乘 `1/Σalive`，比较关系不变），
  而死维候选的改进恒为 0 ⇒ 直接被拒（这正是本门要拦的东西）；
- **默认仍是旧的原始单位和**（`RAW_UNIT_SUM`），既有判定逐位不变；
  换口径必须显式选择、并配新 `objective_version` + 新数据根。

**诚实边界**

- 本门**不修** 674 倍的量级不对齐（那属于"修表示"的独立任务），它只处理
  "完全不变化"的那 30~37 个维；
- 本门**不替代** F1/F2：T51 §6.2 实测在 b4 下那 10 个饱和通道仍占 90.52%；
- `alive` 由**有限窗口**决定，一个维只要在本窗口内没动过就退出目标，**没有重新进入的路径**
  —— 这是已知的窗口依赖，T51 §7 第 1 条已登记为未验证项。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

# 目标口径的版本标记。**必须**随判定一起落账：`dimension_order_digest` 对目标口径沉默
# （T51 §3.4），没有独立标记时新旧误差记录会被静默混算。
OBJECTIVE_VERSION_RAW_SUM = "dn-objective-raw-unit-sum-v1"
OBJECTIVE_VERSION_INFO_GATE = "dn-objective-per-dim-information-gate-v1"
OBJECTIVE_VERSIONS = (OBJECTIVE_VERSION_RAW_SUM, OBJECTIVE_VERSION_INFO_GATE)


class ObjectiveError(ValueError):
    """目标口径配置或输入不合法。"""


def dimension_mask_digest(alive: Sequence[bool]) -> str:
    """掩码的内容摘要（只由掩码本身决定，与任何运行时状态无关）。"""
    text = "".join("1" if flag else "0" for flag in alive)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def alive_dimensions(
    sources: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
) -> tuple[bool, ...]:
    """逐维判定"该维在这批证据上是否承载过状态转移"（严格 `> 0`）。

    ``sources`` / ``targets`` 是同长度的逐条证据向量序列（已经过与误差口径**相同的**
    分桶处理，因此第 c 项就是误差里第 c 项对应的那个量）。

    判据取严格大于 0：只要该维在这批证据里动过一次，它就留在目标里。取严格门而不是
    "小于某个阈值就算静止"，是为了**不引入任何新的阈值常数**——"动过没动过"是证据自己
    说的事，不需要我再定一个尺子。代价是数值静止与严格静止之间那条模糊带（T51 §7 第 1 条
    记的 `luma_std` 的 `mean|Δ| = 7.24e-16`）会被判成"活着"，这一条已在文档里写明。
    """
    if not sources or not targets:
        raise ObjectiveError("alive_dimensions needs at least one evidence row")
    if len(sources) != len(targets):
        raise ObjectiveError("sources and targets must have the same length")
    width = len(sources[0])
    if width < 1:
        raise ObjectiveError("evidence rows must be non-empty")
    for row in list(sources) + list(targets):
        if len(row) != width:
            raise ObjectiveError("all evidence rows must have the same width")
    alive: list[bool] = []
    for index in range(width):
        total = 0.0
        for row_index in range(len(sources)):
            total += abs(float(targets[row_index][index])
                         - float(sources[row_index][index]))
        alive.append(total > 0.0)
    return tuple(alive)


@dataclass(frozen=True)
class ErrorObjective:
    """一次生长循环里使用的**目标聚合契约**（不可变）。

    ``alive`` 的两种含义由 ``version`` 决定，不靠猜：

    - ``RAW_UNIT_SUM``：``alive`` 必须为 ``None``（对全部维求和，与修复前逐位相同）；
    - ``INFO_GATE``：``alive`` 为 ``None`` 表示**掩码尚未钉住** —— 此时 `aggregate`
      **抛错**（失败闭合，绝不用一个没定下来的口径去测误差）；掩码由
      `growth.DNErrorDrivenGrowth.pin_objective(support)` 在每轮开始时钉住。
    """

    version: str = OBJECTIVE_VERSION_RAW_SUM
    alive: tuple[bool, ...] | None = None

    def __post_init__(self) -> None:
        if self.version not in OBJECTIVE_VERSIONS:
            raise ObjectiveError(
                f"unknown objective version {self.version!r}; expected one of "
                f"{OBJECTIVE_VERSIONS}")
        if self.version == OBJECTIVE_VERSION_RAW_SUM and self.alive is not None:
            raise ObjectiveError(
                "the raw-unit-sum objective must not carry a per-dimension mask")
        if self.alive is not None and not any(self.alive):
            raise ObjectiveError(
                "the information-gate objective would sum over zero live "
                "dimensions; refusing to define an empty objective")

    @property
    def pinned(self) -> bool:
        """掩码是否已经钉住（``RAW_UNIT_SUM`` 恒为 True：它不需要掩码）。"""
        return self.alive is not None or self.version == OBJECTIVE_VERSION_RAW_SUM

    @property
    def alive_count(self) -> int | None:
        """活维数；``INFO_GATE`` 且未钉住时为 ``None``（不是 0）。"""
        if self.alive is None:
            return None
        return sum(1 for flag in self.alive if flag)

    @property
    def mask_digest(self) -> str | None:
        return None if self.alive is None else dimension_mask_digest(self.alive)

    def aggregate(self, errors: Sequence[float]) -> float:
        """把**逐维绝对误差**聚合成一次转移的标量误差。

        修复前的口径（``RAW_UNIT_SUM``）：按维序求和，与改动前**逐位相同**
        （同样的加数、同样的顺序）。``INFO_GATE``：只累加活维、再除以活维数。

        维数不匹配、或掩码尚未钉住时**拒绝**而不是截断/补零/现算：那意味着口径
        与预测对不上，此时给出任何数都是编的。
        """
        values = [float(value) for value in errors]
        if self.version == OBJECTIVE_VERSION_RAW_SUM:
            if self.alive is not None:
                raise ObjectiveError("raw-unit-sum objective carries an unexpected mask")
            return sum(values)
        if self.alive is None:
            raise ObjectiveError(
                "the information-gate objective has no pinned mask yet; pin it from "
                "the support split before measuring any error (see "
                "DNErrorDrivenGrowth.pin_objective)")
        if len(values) != len(self.alive):
            raise ObjectiveError(
                f"objective mask covers {len(self.alive)} dimensions but the error "
                f"vector has {len(values)}; refusing to aggregate mismatched shapes")
        total = 0.0
        for index, flag in enumerate(self.alive):
            if flag:
                total += values[index]
        return total / float(self.alive_count or 1)

    def report(self) -> dict[str, Any]:
        """可直接进报告/账本的口径描述（掩码只报摘要与计数，不报 148 个下标）。"""
        return {
            "objective_version": self.version,
            "alive_dimension_count": self.alive_count,
            "alive_dimensions_digest": self.mask_digest,
            "pinned": self.pinned,
            "aggregation": ("sum over all dimensions (pre-fix unit sum)"
                            if self.version == OBJECTIVE_VERSION_RAW_SUM else
                            "sum over live dimensions, divided by the live count"),
        }


# 修复前的口径（默认）。既有调用方什么都不用做，判定逐位不变。
RAW_UNIT_SUM = ErrorObjective()
# "逐维信息门，掩码待钉住"：把它交给生长闭环，掩码会在每轮开始时由 support 算出。
PENDING_INFORMATION_GATE = ErrorObjective(version=OBJECTIVE_VERSION_INFO_GATE)


def information_gate_objective(
    sources: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
) -> ErrorObjective:
    """从 support 证据（已分桶）造出逐维信息门口径。"""
    alive = alive_dimensions(sources, targets)
    return ErrorObjective(version=OBJECTIVE_VERSION_INFO_GATE, alive=alive)


def objective_from_report(report: Any) -> ErrorObjective:
    """按账本/报告里的 ``objective_version`` 还原口径的**等价物**（无掩码时拒绝）。"""
    if not isinstance(report, dict):
        raise ObjectiveError("objective report must be a mapping")
    version = report.get("objective_version")
    if version == OBJECTIVE_VERSION_RAW_SUM:
        return RAW_UNIT_SUM
    raise ObjectiveError(
        f"objective version {version!r} carries a per-dimension mask that a report "
        "cannot restore; the mask must be rebuilt from the evidence it was estimated on")


__all__ = [
    "OBJECTIVE_VERSION_INFO_GATE",
    "OBJECTIVE_VERSION_RAW_SUM",
    "OBJECTIVE_VERSIONS",
    "PENDING_INFORMATION_GATE",
    "RAW_UNIT_SUM",
    "ErrorObjective",
    "ObjectiveError",
    "alive_dimensions",
    "dimension_mask_digest",
    "information_gate_objective",
    "objective_from_report",
]
