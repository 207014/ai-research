"""T1 仪器：精确加权评价网格、四臂运行、C0 前置门与 C3/C4/C4b/C6/C7 判据。

预注册依据：`manifests/T1_manifest.json` revision 10 的 `evaluation_mode` / `thresholds` / `statistics`。

评价口径（唯一，禁止更换）：
    评价动作 i.i.d. 均匀 0.5；格权重 = 0.5^w · P(o-pattern|a-pattern) · 0.5
    评分 = Σ_cells 权重 · CE(P_true(o|cell), 模型预测)   （枚举 S 后验，不采样）
主判据符号写死：Δ := e_cond(对照臂) − e_cond(learning)（正 = 学习臂更好）
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

from . import spec
from .estimator import CountPredictor
from .world import (
    EPISODE_LENGTH,
    STREAM_SHARED,
    STREAM_SKEWED,
    WARMUP_STEPS,
    WINDOW_W,
    World,
)

LN2 = math.log(2.0)


def _hb(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


@dataclass(frozen=True)
class Cell:
    o_pattern: tuple[int, ...]
    a_pattern: tuple[int, ...]
    a_next: int
    weight: float
    p_true_one: float


def build_grid(world: World, window: int = WINDOW_W) -> list[Cell]:
    """评价网格：2^(2w+1) 格，权重按评价动作均匀推导（与训练流无关）。"""
    cells: list[Cell] = []
    for a_pat in itertools.product((0, 1), repeat=window):
        for o_pat in itertools.product((0, 1), repeat=window):
            liks = []
            for hidden in (0, 1):
                value = 1.0
                for o, a in zip(o_pat, a_pat):
                    p = world.emission_prob(hidden, a)
                    value *= p if o else (1 - p)
                liks.append(value)
            p_o_given_a = 0.5 * liks[0] + 0.5 * liks[1]
            if p_o_given_a <= 0.0:
                continue
            post = (0.5 * liks[0] / p_o_given_a, 0.5 * liks[1] / p_o_given_a)
            for a_next in (0, 1):
                p_true = post[0] * world.emission_prob(0, a_next) + post[1] * world.emission_prob(1, a_next)
                weight = (0.5 ** window) * p_o_given_a * 0.5
                cells.append(Cell(o_pat, a_pat, a_next, weight, p_true))
    return cells


def exact_floors(world: World, window: int = WINDOW_W) -> dict[str, float]:
    """解析 floor：实现自己算，并与预注册比对（不一致 ⇒ 实现写错世界）。"""
    cells = build_grid(world, window)
    learning = sum(cell.weight * _hb(cell.p_true_one) for cell in cells)
    no_next = LN2       # 对任意 r0+r1=1 且两格等权的格对，最优单值 0.5 ⇒ CE 恒为 ln2
    frozen = LN2        # 对称 0.5 先验的模型预测恒为 0.5 ⇒ CE 恒为 ln2
    return {"learning": learning, "no_next_action": no_next, "frozen_learning": frozen,
            "perfect_context_floor": _hb(0.2)}


def check_floors_against_manifest(world: World, floors: dict[str, float]) -> None:
    if world.kind == "known_positive":
        c = spec.frozen_world_constants()
        for key in ("learning", "no_next_action", "frozen_learning"):
            if abs(floors[key] - c[f"floor_{key}"]) > 1e-9:
                raise spec.SpecError(
                    f"floor mismatch for {key}: implemented={floors[key]!r} "
                    f"preregistered={c[f'floor_{key}']!r}"
                )


def grid_cross_entropy(pred: CountPredictor, cells: list[Cell]) -> float:
    """评价加权交叉熵：含 a_{t+1} 的臂逐格打分；no_next_action 对同一 (o,a) 模式只出一个预测。"""
    total = 0.0
    if pred.use_next_action:
        for cell in cells:
            key = tuple(itertools.chain.from_iterable(zip(cell.o_pattern, cell.a_pattern))) + (cell.a_next,)
            p = pred.predict_one(key)
            p = min(max(p, 1e-300), 1.0 - 1e-16)
            total += cell.weight * (-(cell.p_true_one * math.log(p) + (1 - cell.p_true_one) * math.log(1.0 - p)))
        return total
    cache: dict[tuple[int, ...], float] = {}
    for cell in cells:
        key = tuple(itertools.chain.from_iterable(zip(cell.o_pattern, cell.a_pattern)))
        p = cache.get(key)
        if p is None:
            p = min(max(pred.predict_one(key), 1e-300), 1.0 - 1e-16)
            cache[key] = p
        total += cell.weight * (-(cell.p_true_one * math.log(p) + (1 - cell.p_true_one) * math.log(1.0 - p)))
    return total


@dataclass
class ArmRun:
    arm_id: str
    per_block_ce: list[float]
    online_losses: list[float]
    final_pred: CountPredictor


def run_arm(world: World, arm_id: str, episodes: int, block_steps: int,
            cells: list[Cell]) -> ArmRun:
    """跑一条连续轨迹；每 block_steps 个（全局）步在网格上评估一次模型。"""
    if arm_id not in spec.arm_ids():
        raise spec.SpecError(f"arm {arm_id!r} not in preregistered arm_ids")
    use_next = arm_id != "no_next_action"
    stream = STREAM_SKEWED if arm_id == "random_action" else STREAM_SHARED
    frozen = arm_id == "frozen_learning"
    pred = CountPredictor(use_next_action=use_next)
    per_block: list[float] = []
    online: list[float] = []
    gstep = 0
    for episode in range(episodes):
        hidden = world.hidden_state(episode)
        history: list[tuple[int, int]] = []
        for step in range(EPISODE_LENGTH):
            action = world.action(gstep, stream)
            observation = world.observation(episode, step, hidden, action)
            history.append((observation, action))
            if step >= WARMUP_STEPS:
                pairs = history[step - WINDOW_W: step]
                key = pred.make_key(pairs, action)
                online.append(pred.log_loss(key, observation))
                if not frozen:
                    pred.update(key, observation)
            gstep += 1
            if gstep % block_steps == 0:
                per_block.append(grid_cross_entropy(pred, cells))
    return ArmRun(arm_id=arm_id, per_block_ce=per_block, online_losses=online, final_pred=pred)


def run_all_arms(world: World, episodes: int, block_steps: int) -> dict[str, ArmRun]:
    cells = build_grid(world)
    return {arm: run_arm(world, arm, episodes, block_steps, cells) for arm in spec.arm_ids()}


# --------------------------------------------------------------------------
# 统计
# --------------------------------------------------------------------------


def tail_mean(values: list[float], tail: int) -> float:
    if not values:
        raise ValueError("empty series")
    return sum(values[-tail:]) / len(values[-tail:])


def cluster_bootstrap(values_by_seed: list[float], resamples: int, bootstrap_seed: int,
                      alpha: float = 0.01) -> tuple[float, float]:
    """以 seed 为重采样单位的 cluster bootstrap；返回 99% 百分位区间。"""
    rng = random.Random(bootstrap_seed)
    n = len(values_by_seed)
    if n == 0:
        raise ValueError("no seeds")
    means: list[float] = []
    for _ in range(resamples):
        sample = [values_by_seed[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_index = max(0, int((alpha / 2.0) * len(means)))
    hi_index = min(len(means) - 1, int((1.0 - alpha / 2.0) * len(means)) - 1)
    return means[lo_index], means[hi_index]


def half_width(lo: float, hi: float) -> float:
    return (hi - lo) / 2.0


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def weighted_tv(pred_a: CountPredictor, pred_b: CountPredictor, cells: list[Cell]) -> float:
    """两臂逐格条件分布在评价权重下的加权总变差（C4b 实质项）。"""
    total = 0.0
    for cell in cells:
        key = tuple(itertools.chain.from_iterable(zip(cell.o_pattern, cell.a_pattern))) + (cell.a_next,)
        total += cell.weight * abs(pred_a.predict_one(key) - pred_b.predict_one(key))
    return 0.5 * total