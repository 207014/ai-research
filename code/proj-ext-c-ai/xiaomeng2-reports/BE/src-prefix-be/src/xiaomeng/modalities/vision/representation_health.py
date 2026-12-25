"""表征健康度测量：手写视觉编码器的真实信息容量。

**为什么需要这个模块**

项目的最终目标是"无限学习、无限成长、无限生长"。表征是学习能力的入口
天花板：如果 `ObservationFrame.values` 只有几个自由度，那么无论 DN 结构
如何生长、学习核多强，主体都无法区分世界里更多的状态。

在动结构之前，必须先**测量**当前表征到底承载了多少信息，否则"升级表征"
就是凭感觉改代码。

**这是纯测量模块**：只读编码结果，不产生任何行为、不参与动作选择、不改
变任何状态。因此它不违反"不得是条件触发机器人"的铁律。

**方法**

- **恒定维**：在所有真实帧上取值恒定的维度。恒定维对区分世界状态没有贡
  献（但它们可能仍是合法的人可读特征，例如某场景下恒为 0）。
- **协方差有效秩**：协方差矩阵特征值分布的熵指数
  `exp(-Σ p log p)`，`p = λ / Σλ`。它是"真正参与变化的独立方向数"，
  比"非零方差维数"稳健得多。
- **95% 方差维度**：解释 95% 总方差所需的主成分数。

**重要限制（不得省略）**

低有效秩可能来自**数据内容单一**，而不是编码器本身缺陷。因此本模块的
结论必须标注数据来源；只有用**内容差异明显**的帧（不同应用、不同布局、
不同分辨率）测量出同样低的值，才能判定编码器是瓶颈。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from xiaomeng.modalities.vision.observation_encoding import OBSERVATION_DIMENSIONS

_CONST_TOL = 1e-9
_EIGEN_TOL = 1e-12


@dataclass(frozen=True)
class RepresentationHealth:
    """一次表征健康度测量的结果。"""

    samples: int
    dimensions: int
    constant_dimensions: tuple[str, ...]
    effective_rank: float
    dimensions_for_95pct_variance: int
    source: str

    @property
    def effective_rank_fraction(self) -> float:
        return 0.0 if self.dimensions == 0 else self.effective_rank / self.dimensions

    def to_dict(self) -> dict[str, object]:
        return {
            "samples": self.samples,
            "dimensions": self.dimensions,
            "constant_dimensions": list(self.constant_dimensions),
            "effective_rank": self.effective_rank,
            "effective_rank_fraction": self.effective_rank_fraction,
            "dimensions_for_95pct_variance": self.dimensions_for_95pct_variance,
            "source": self.source,
        }


def _matrix(
    observations: Iterable[Mapping[str, float] | Sequence[float]],
) -> np.ndarray:
    rows: list[list[float]] = []
    for index, observation in enumerate(observations):
        if isinstance(observation, Mapping):
            missing = set(OBSERVATION_DIMENSIONS) - set(observation)
            if missing:
                raise ValueError(
                    f"observation {index} is missing dimensions: {sorted(missing)[:3]}")
            rows.append([float(observation[name]) for name in OBSERVATION_DIMENSIONS])
        else:
            values = list(observation)
            if len(values) != len(OBSERVATION_DIMENSIONS):
                raise ValueError(
                    f"observation {index} has {len(values)} values, expected "
                    f"{len(OBSERVATION_DIMENSIONS)}")
            rows.append([float(value) for value in values])
    if not rows:
        raise ValueError("at least one observation is required")
    matrix = np.asarray(rows, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("observations must be finite")
    return matrix


def measure_representation(
    observations: Iterable[Mapping[str, float] | Sequence[float]],
    *,
    source: str,
) -> RepresentationHealth:
    """测量一组真实观察值上的表征健康度。

    ``source`` 必须说明数据来源（哪个环境/目录/多少帧），因为低有效秩的
    解释完全依赖数据内容是否多样。
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must describe the measured data")
    matrix = _matrix(observations)
    samples, dimensions = matrix.shape
    std = matrix.std(axis=0)
    constant = tuple(
        OBSERVATION_DIMENSIONS[i]
        for i in range(dimensions)
        if float(std[i]) < _CONST_TOL
    )

    if samples < 2:
        return RepresentationHealth(
            samples=samples, dimensions=dimensions, constant_dimensions=constant,
            effective_rank=0.0, dimensions_for_95pct_variance=0,
            source=source.strip())

    centered = matrix - matrix.mean(axis=0)
    covariance = np.cov(centered, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(np.atleast_2d(covariance))
    eigenvalues = eigenvalues[eigenvalues > _EIGEN_TOL]
    if eigenvalues.size == 0:
        return RepresentationHealth(
            samples=samples, dimensions=dimensions, constant_dimensions=constant,
            effective_rank=0.0, dimensions_for_95pct_variance=0,
            source=source.strip())

    share = eigenvalues / eigenvalues.sum()
    effective_rank = float(np.exp(-(share * np.log(share)).sum()))
    descending = np.sort(eigenvalues)[::-1]
    needed = int(np.searchsorted(np.cumsum(descending) / eigenvalues.sum(), 0.95)) + 1
    return RepresentationHealth(
        samples=samples, dimensions=dimensions, constant_dimensions=constant,
        effective_rank=effective_rank, dimensions_for_95pct_variance=needed,
        source=source.strip())


__all__ = ["RepresentationHealth", "measure_representation"]
