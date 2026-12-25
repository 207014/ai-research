"""C1 测量仪器：解析 floor、尾部均值、cluster bootstrap。

规格 `docs/C1-核心主体完全体-方案书.md` §5。

设计原则（与 T1 相同）：仪器自己算出解析值，再与预注册（`manifests/c1_manifest.json`）
比对；不一致时抛错而不是继续。`F_w3` 直接复用 T1 的 128 格仪器（同一世界、同一口径），
因此 C1 与 T1 的数字可比，且不需要第二套实现。
"""

from __future__ import annotations

import math
from math import comb

from ..t1 import instrument as T1I
from ..t1.world import KIND_KNOWN_POSITIVE, World
from .state import EPISODE_LENGTH
from .world import Q_MATCH

LN2 = math.log(2.0)
LN4 = math.log(4.0)


class InstrumentError(RuntimeError):
    """仪器自检失败：说明实现与预注册不一致，必须停下。"""


def hb(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def emission(pi: float, context: int, action: int) -> float:
    return pi if int(action) == int(context) else 1.0 - pi


# --------------------------------------------------------------------------
# T1 的已冻结 floor（同一世界的收敛损失，直接复用 T1 仪器）
# --------------------------------------------------------------------------


def t1_floors(seed: int = 1, kind: str = KIND_KNOWN_POSITIVE) -> dict[str, float]:
    return T1I.exact_floors(World(int(seed), kind))


def f_perfect(pi: float = Q_MATCH) -> float:
    return hb(1.0 - pi)


# --------------------------------------------------------------------------
# C1 自己的解析 floor：精确后验 + 已知 π + 每 episode 重置信念
# --------------------------------------------------------------------------


def exact_core_floor(episode_length: int = EPISODE_LENGTH, pi: float = Q_MATCH) -> float:
    """96 步 episode 上的每步平均最优损失（已知情境模型的精确后验）。

    推导：episode 内第 t 步的先验是「t-1 步中 k 次一致」的二项分布
    （一致 = o==a，P(一致|c=1)=π、P(一致|c=0)=1-π），
    log-odds = (2k-(t-1))·ln(π/(1-π))；预测 = post·q(1,a) + (1-post)·q(0,a)。
    对 (c,k,a,o) 取期望二进制熵，再对 t 平均。
    """
    log_ratio = math.log(pi / (1.0 - pi))
    total = 0.0
    for t in range(1, episode_length + 1):
        n = t - 1
        step_loss = 0.0
        weight_sum = 0.0
        for hidden in (1, 0):
            p_agree = pi if hidden == 1 else 1.0 - pi
            for k in range(n + 1):
                pk = comb(n, k) * (p_agree ** k) * ((1.0 - p_agree) ** (n - k))
                post = sigmoid((2 * k - n) * log_ratio)
                for action in (1, 0):
                    weight = 0.5 * pk * 0.5
                    prediction = post * emission(pi, 1, action) + (1.0 - post) * emission(pi, 0, action)
                    truth = emission(pi, hidden, action)
                    step_loss += weight * (
                        -(truth * math.log(prediction) + (1.0 - truth) * math.log(1.0 - prediction))
                    )
                    weight_sum += weight
        if abs(weight_sum - 1.0) > 1e-12:
            raise InstrumentError(f"t={t}: weights sum to {weight_sum!r}, expected 1")
        total += step_loss / weight_sum
    return total / episode_length


def exact_fixed_prior_floor(pi_prior: float, pi_true: float = Q_MATCH,
                            episode_length: int = EPISODE_LENGTH) -> float:
    """同结构滤波器、发射参数固定为 `pi_prior`（不学习）时的每步平均损失。

    与 `exact_core_floor` 的唯一差别是：信念更新的似然比用 `pi_prior`，
    预测也用 `pi_prior`；真实观测仍由 `pi_true` 产生。
    """
    log_ratio = math.log(pi_prior / (1.0 - pi_prior))
    total = 0.0
    for t in range(1, episode_length + 1):
        n = t - 1
        step_loss = 0.0
        weight_sum = 0.0
        for hidden in (1, 0):
            p_agree = pi_true if hidden == 1 else 1.0 - pi_true
            for k in range(n + 1):
                pk = comb(n, k) * (p_agree ** k) * ((1.0 - p_agree) ** (n - k))
                post = sigmoid((2 * k - n) * log_ratio)
                for action in (1, 0):
                    weight = 0.5 * pk * 0.5
                    prediction = post * emission(pi_prior, 1, action) + (1.0 - post) * emission(
                        pi_prior, 0, action
                    )
                    truth = emission(pi_true, hidden, action)
                    step_loss += weight * (
                        -(truth * math.log(prediction) + (1.0 - truth) * math.log(1.0 - prediction))
                    )
                    weight_sum += weight
        if abs(weight_sum - 1.0) > 1e-12:
            raise InstrumentError(f"t={t}: weights sum to {weight_sum!r}, expected 1")
        total += step_loss / weight_sum
    return total / episode_length


def kl_bernoulli(p: float, q: float) -> float:
    """KL(Bern(p) ‖ Bern(q))，二进制对称族里对齐/不对齐两格贡献相同。"""
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def check_floors_against_manifest(floors: dict[str, float], manifest: dict) -> None:
    """实现算出的 floor 必须与预注册逐位一致（容差 1e-12）。"""
    expected = manifest["floors"]
    for key, value in floors.items():
        if key not in expected:
            raise InstrumentError(f"floor {key!r} missing from manifest")
        if abs(float(value) - float(expected[key])) > 1e-12:
            raise InstrumentError(
                f"floor mismatch for {key}: implemented={value!r} preregistered={expected[key]!r}"
            )


# --------------------------------------------------------------------------
# 统计
# --------------------------------------------------------------------------


def tail_window(life_ticks: int, tail_episodes: int, episode_length: int = EPISODE_LENGTH) -> int:
    return int(life_ticks) - int(tail_episodes) * int(episode_length)


def tail_mean(losses: list[float], life_ticks: int, tail_episodes: int,
              episode_length: int = EPISODE_LENGTH) -> float:
    start = tail_window(life_ticks, tail_episodes, episode_length)
    if start < 0:
        raise InstrumentError(f"life {life_ticks} shorter than tail window {start}")
    window = losses[start:]
    if len(window) != int(tail_episodes) * int(episode_length):
        raise InstrumentError(f"tail window has {len(window)} ticks")
    return sum(window) / len(window)


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def stdev(values: list[float]) -> float:
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def _splitmix(state: int) -> int:
    state = (state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return state, z ^ (z >> 31)


def cluster_bootstrap_interval(values: list[float], resamples: int, seed: int,
                               level: float = 0.99) -> tuple[float, float]:
    """按 seed 为 cluster 重采样（与 T1 同口径）。"""
    if not values:
        raise InstrumentError("bootstrap needs at least one value")
    state = int(seed) & ((1 << 64) - 1)
    n = len(values)
    means: list[float] = []
    for _ in range(int(resamples)):
        total = 0.0
        for _ in range(n):
            state, z = _splitmix(state)
            total += values[z % n]
        means.append(total / n)
    means.sort()
    alpha = (1.0 - float(level)) / 2.0
    lo_index = max(0, min(len(means) - 1, int(round(alpha * (len(means) - 1)))))
    hi_index = max(0, min(len(means) - 1, len(means) - 1 - lo_index))
    return means[lo_index], means[hi_index]


def bootstrap_lower(values: list[float], resamples: int, seed: int, level: float = 0.99) -> float:
    return cluster_bootstrap_interval(values, resamples, seed, level)[0]
