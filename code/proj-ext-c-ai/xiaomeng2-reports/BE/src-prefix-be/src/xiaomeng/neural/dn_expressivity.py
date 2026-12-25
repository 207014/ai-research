"""DN 表达力度量：前向预测到底能表达多少维信息。

**为什么需要**

实测发现 DN 前向存在信息瓶颈：单个标量激活使预测矩阵的有效秩只有 1
（`DN前向信息瓶颈-单标量激活-20260909.md`）。修复（多节点宽度）是否成功，
不能靠"看起来不一样"来判断，必须有**可复现的度量**。

本模块提供该度量，并把它作为修复的验收标准：

- **预测有效秩**：预测矩阵协方差特征值的熵指数 `exp(-Σ p log p)`。
  1.0 表示"所有预测都是同一个数"，等于没有表达力。
- **不同输入的可区分性**：不同输入是否产生不同预测。
- **输出维度方差分布**：是否只有极少数输出维度在变化。

**这是纯测量模块**：只读 DN 前向结果，不修改任何图、不产生任何行为。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

_EIGEN_TOL = 1e-12


@dataclass(frozen=True)
class DNExpressivity:
    """一次 DN 表达力度量的结果。"""

    samples: int
    output_dim: int
    effective_rank: float
    distinct_predictions: int
    prediction_span: float
    varying_output_dims: int

    @property
    def degenerate(self) -> bool:
        """预测退化：所有输出维同步变化且有效秩接近 1。"""
        return self.effective_rank < 1.5

    def to_dict(self) -> dict[str, object]:
        return {
            "samples": self.samples,
            "output_dim": self.output_dim,
            "effective_rank": self.effective_rank,
            "distinct_predictions": self.distinct_predictions,
            "prediction_span": self.prediction_span,
            "varying_output_dims": self.varying_output_dims,
            "degenerate": self.degenerate,
        }


def measure_dn_expressivity(
    predictions: Sequence[Sequence[float]],
) -> DNExpressivity:
    """度量一组 DN 预测的表达力。

    ``predictions`` 是同一 DN 图在**不同输入**下产生的前向预测序列。
    若有效秩为 1，说明该图无法区分不同世界状态——无论它有多少节点。
    """
    rows = [list(map(float, row)) for row in predictions]
    if not rows:
        raise ValueError("at least one prediction is required")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError("all predictions must share the same width")
    matrix = np.asarray(rows, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("predictions must be finite")
    samples, output_dim = matrix.shape

    distinct = len({tuple(row) for row in rows})
    span = float(matrix.max() - matrix.min())
    varying = int((matrix.std(axis=0) > 1e-12).sum())

    if samples < 2:
        effective_rank = 0.0
    else:
        centered = matrix - matrix.mean(axis=0)
        covariance = np.cov(centered, rowvar=False)
        eigenvalues = np.linalg.eigvalsh(np.atleast_2d(covariance))
        eigenvalues = eigenvalues[eigenvalues > _EIGEN_TOL]
        if eigenvalues.size == 0:
            effective_rank = 0.0
        else:
            share = eigenvalues / eigenvalues.sum()
            effective_rank = float(np.exp(-(share * np.log(share)).sum()))

    return DNExpressivity(
        samples=samples,
        output_dim=output_dim,
        effective_rank=effective_rank,
        distinct_predictions=distinct,
        prediction_span=span,
        varying_output_dims=varying,
    )


__all__ = ["DNExpressivity", "measure_dn_expressivity"]
