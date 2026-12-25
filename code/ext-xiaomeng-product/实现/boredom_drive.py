# -*- coding: utf-8 -*-
"""
boredom_drive.py — V8 无聊内驱力（B14-2）

施工手册引用：
  18.2-2：无聊内驱力 boredom_drive（B14-2 机制正文化）
  机制 4.1：B14-2 无聊微探索
  附录 D.3：B14-2 验收基线
  25.3 模块表：boredom_drive（V8 新增）

公式（18.2-2 正文）：
  触发条件：∀i: |e_i| < ε_settle（全部稳态带内）
            ∧ 距上次信息摄入 > t_boredom（默认 5 分钟）
  boredom_drive = k_b · (1 − exp(−λ_b · t_idle))
  k_b = 0.3, λ_b = 0.01/s

接线：
  IN:  J32（稳态误差向量、信息摄入率）
       mood（情绪状态）
       算力余量
  OUT: 微探索偏好（低权重）→ 偏好改写

验收：
  V4.1-1（B14-2）：系统待机 10 分钟无任务、无新奇
                    → 至少 1 次低权重微探索
"""
import math
import time
import random
from dataclasses import dataclass, field
from typing import Optional


# =====================================================================
# 全局常量（18.2-2 正文参数）
# =====================================================================

K_B = 0.3               # 无聊内驱力最大幅值
LAMBDA_B = 0.01         # 无聊累积速率 (/s)
T_BOREDOM = 300.0       # 默认 5 分钟无信息摄入触发
EPS_SETTLE = 0.1        # 稳态误差带 ε_settle
COMPUTE_MARGIN_MIN = 0.3  # 算力余量最低要求 30%

# 微探索默认参数
MICRO_EXPLORE_DURATION = 3.0   # 微探索持续秒数
MICRO_EXPLORE_COOLDOWN = 60.0  # 微探索冷却时间（防频繁触发）

# 微探索目标列表
EXPLORE_TARGETS = [
    "探索附近未知区域",
    "尝试一个新动作组合",
    "查看系统当前状态变化",
    "收集一条新环境信息",
    "检查周围环境变化",
    "发起一次随机交互",
    "审视一个未验证的假设",
    "测试一个动作的边界效果",
]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class MicroExploreProposal:
    """
    微探索提议（boredom_drive 输出）

    Fields:
        target: 探索目标描述
        duration_s: 建议持续时间
        weight: 偏好权重（低权重微探索）
        reason: 触发原因
        timestamp: 提议时间
    """
    target: str
    duration_s: float
    weight: float = 0.15      # 低权重默认 0.15
    reason: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "duration_s": self.duration_s,
            "weight": self.weight,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


@dataclass
class BoredomState:
    """
    无聊状态快照（B14-2 全状态）

    Fields:
        level: 当前无聊度 [0, K_B]
        idle_time: 当前空闲时间 (s)
        last_info_intake: 上次信息摄入时间戳
        last_micro_explore: 上次微探索时间戳
        steady_state: 是否处于稳态（全部 |e_i| < ε_settle）
        info_intake_rate: 当前信息摄入率
        compute_margin: 当前算力余量
        cooldown_remaining: 微探索冷却剩余时间
    """
    level: float = 0.0
    idle_time: float = 0.0
    last_info_intake: float = 0.0
    last_micro_explore: float = 0.0
    steady_state: bool = False
    info_intake_rate: float = 0.5
    compute_margin: float = 0.5
    cooldown_remaining: float = 0.0
    total_micro_explores: int = 0

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "idle_time": self.idle_time,
            "steady_state": self.steady_state,
            "info_intake_rate": self.info_intake_rate,
            "compute_margin": self.compute_margin,
            "cooldown_remaining": self.cooldown_remaining,
            "total_micro_explores": self.total_micro_explores,
        }


# =====================================================================
# 无聊内驱力模块
# =====================================================================

class BoredomDrive:
    """
    无聊内驱力（B14-2 / 18.2-2 实现）

    核心公式：
      boredom_drive = k_b · (1 − exp(−λ_b · t_idle))

    其中 t_idle 从上次"有意义事件"（|e_i|≥ε_settle 或信息摄入或用户交互）
    开始计时。结果作为一项额外内驱力并入 18.2 的 drive 集合。

    触发微探索条件：
      - boredom_drive ≥ 阈值（默认 0.25）
      - 算力余量 > 30%
      - 冷却时间已过
    """

    def __init__(self):
        self.state = BoredomState(
            last_info_intake=time.time(),
            last_micro_explore=0.0,
        )
        self._explore_threshold = K_B * 0.8  # 触发微探索的阈值（0.24）

        print(f"[BoredomDrive] Initialized. k_b={K_B}, λ_b={LAMBDA_B}, "
              f"t_boredom={T_BOREDOM}s, threshold={self._explore_threshold:.2f}")

    # =================================================================
    # 核心 API
    # =================================================================

    def compute(self) -> float:
        """
        compute() — 计算当前无聊内驱力（J32 接线点）

        公式：
          boredom_drive = k_b · (1 − exp(−λ_b · t_idle))

        Returns:
            boredom_drive: [0, k_b]
        """
        t_idle = time.time() - self.state.last_info_intake
        self.state.idle_time = t_idle

        drive = K_B * (1.0 - math.exp(-LAMBDA_B * t_idle))
        self.state.level = min(K_B, max(0.0, drive))
        return self.state.level

    def update_info_intake(self, rate: float):
        """
        update_info_intake() — 更新信息摄入率

        当摄入率 > 0 或稳态误差超出带时，重置空闲计时器。

        Args:
            rate: 当前信息摄入率 [0, 1]
        """
        self.state.info_intake_rate = max(0.0, min(1.0, rate))
        if rate > EPS_SETTLE:
            self._reset_idle_timer()

    def update_steady_state(self, errors: dict[str, float]):
        """
        update_steady_state() — 更新稳态误差

        Args:
            errors: {变量名: 误差值} 字典（来自 Homeostasis）
        """
        if not errors:
            return

        # 检查是否全部误差在带内
        all_settled = all(abs(e) < EPS_SETTLE for e in errors.values())
        self.state.steady_state = all_settled

        # 如果有任何误差超出带，重置空闲计时器（有意义事件）
        if not all_settled:
            self._reset_idle_timer()

    def update_compute_margin(self, margin: float):
        """
        update_compute_margin() — 更新算力余量

        Args:
            margin: 当前算力余量 [0, 1]
        """
        self.state.compute_margin = max(0.0, min(1.0, margin))

    def update_mood(self, mood_value: float):
        """
        update_mood() — 更新情绪状态（mood 接近 0 时无聊更易触发）

        Args:
            mood_value: 当前 mood 值（通常 ±1 范围）
        """
        # mood 接近 0 = 情绪平淡 → 无聊更容易触发
        # 当 mood 绝对值大（激动/焦虑）时，微探索阈值升高
        mood_abs = abs(mood_value)
        if mood_abs > 0.5:
            self._explore_threshold = K_B * 0.9  # 更难触发
        else:
            self._explore_threshold = K_B * 0.8  # 正常阈值

    # =================================================================
    # 微探索触发
    # =================================================================

    def tick(self) -> Optional[dict]:
        """
        tick() — 每个周期调用，检查是否触发微探索

        10s 周期执行（25.3 模块表），返回微探索提议或 None。

        Returns:
            MicroExploreProposal dict, 或 None（无触发）
        """
        self.compute()  # 更新无聊度

        now = time.time()

        # 冷却检查
        if now - self.state.last_micro_explore < MICRO_EXPLORE_COOLDOWN:
            self.state.cooldown_remaining = (
                MICRO_EXPLORE_COOLDOWN - (now - self.state.last_micro_explore)
            )
            return None

        self.state.cooldown_remaining = 0.0

        # 触发条件检查
        # 条件1：无聊度达到阈值
        if self.state.level < self._explore_threshold:
            return None

        # 条件2：算力余量充足
        if self.state.compute_margin < COMPUTE_MARGIN_MIN:
            return None

        # 条件3：空闲时间足够（至少已达 t_boredom 的 1/10，防过早触发）
        if self.state.idle_time < T_BOREDOM * 0.1:
            return None

        # 全部条件满足 → 触发微探索
        target = random.choice(EXPLORE_TARGETS)
        proposal = MicroExploreProposal(
            target=target,
            duration_s=MICRO_EXPLORE_DURATION,
            weight=0.15,
            reason=(f"无聊度 {self.state.level:.3f} 超阈值 "
                    f"{self._explore_threshold:.3f}，空闲 {self.state.idle_time:.0f}s"),
            timestamp=now,
        )

        self.state.last_micro_explore = now
        self.state.total_micro_explores += 1

        # 触发后重置空闲计时器（微探索本身就是一种信息摄入）
        self._reset_idle_timer()

        print(f"[BoredomDrive] 微探索触发: {target} "
              f"(boredom={self.state.level:.3f}, idle={self.state.idle_time:.0f}s)")

        return proposal.to_dict()

    def _reset_idle_timer(self):
        """重置空闲计时器（发生有意义事件时调用）"""
        self.state.last_info_intake = time.time()

    def get_explore_threshold(self) -> float:
        """返回当前微探索阈值"""
        return self._explore_threshold

    # =================================================================
    # 统计
    # =================================================================

    def get_state(self) -> dict:
        """返回当前状态"""
        return self.state.to_dict()

    def get_stats(self) -> dict:
        """综合统计"""
        return {
            "level": self.state.level,
            "idle_time": self.state.idle_time,
            "threshold": self._explore_threshold,
            "steady_state": self.state.steady_state,
            "info_intake_rate": self.state.info_intake_rate,
            "compute_margin": self.state.compute_margin,
            "cooldown_remaining": self.state.cooldown_remaining,
            "total_micro_explores": self.state.total_micro_explores,
            "k_b": K_B,
            "lambda_b": LAMBDA_B,
            "t_boredom": T_BOREDOM,
        }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """BoredomDrive 自测"""
    print("\n[TEST] boredom_drive.py -- 无聊内驱力（B14-2）")

    bd = BoredomDrive()

    # T1: 初始状态
    state = bd.get_state()
    assert state["level"] == 0.0
    assert state["total_micro_explores"] == 0

    # T2: compute 刚初始化 → 空闲时间接近 0 → 无聊度接近 0
    drive = bd.compute()
    assert drive < 0.05, f"初始无聊度应接近 0，实际 {drive}"

    # T3: 长时间空闲后无聊度应上升
    bd.state.last_info_intake = time.time() - 600  # 模拟 10 分钟空闲
    drive = bd.compute()
    expected = K_B * (1.0 - math.exp(-LAMBDA_B * 600))
    assert abs(drive - expected) < 1e-6, f"公式计算错误: {drive} vs {expected}"
    assert drive > K_B * 0.9, f"10 分钟空闲无聊度应接近 k_b，实际 {drive}"

    # T4: 重置空闲计时器
    bd._reset_idle_timer()
    drive_after = bd.compute()
    assert drive_after < drive, "重置后无聊度应降低"

    # T5: 信息摄入率更新
    bd.update_info_intake(0.8)
    assert bd.state.info_intake_rate == 0.8

    # T6: 稳态误差检测
    bd.update_steady_state({"compute_margin": 0.05, "belief_uncertainty": 0.03})
    assert bd.state.steady_state  # 全部在带内

    bd.update_steady_state({"compute_margin": 0.15})  # 0.15 > 0.1
    assert not bd.state.steady_state  # 非稳态

    # T7: 算力余量更新
    bd.update_compute_margin(0.5)
    assert bd.state.compute_margin == 0.5

    # T8: mood 影响阈值
    bd.update_mood(0.0)  # 情绪平淡
    assert bd.get_explore_threshold() == K_B * 0.8
    bd.update_mood(0.8)  # 情绪激动
    assert bd.get_explore_threshold() == K_B * 0.9

    # T9: tick 触发条件（模拟无聊状态）
    bd2 = BoredomDrive()
    bd2.state.last_info_intake = time.time() - 600  # 长时间空闲
    bd2.state.compute_margin = 0.5
    bd2.state.steady_state = True
    bd2.state.last_micro_explore = time.time() - MICRO_EXPLORE_COOLDOWN - 1  # 冷却已过
    bd2.compute()  # 更新无聊度

    proposal = bd2.tick()
    assert proposal is not None, "应触发微探索"
    assert "target" in proposal
    assert "duration_s" in proposal
    assert proposal["weight"] <= 0.2  # 低权重

    # T10: 冷却期内不触发
    proposal2 = bd2.tick()
    # 因为刚触发，last_micro_explore 刚更新，应在冷却中
    assert proposal2 is None or bd2.state.cooldown_remaining > 0

    # T11: 算力不足时不触发
    bd3 = BoredomDrive()
    bd3.state.last_info_intake = time.time() - 600
    bd3.state.compute_margin = 0.1  # 算力不足
    bd3.state.last_micro_explore = time.time() - MICRO_EXPLORE_COOLDOWN - 1
    bd3.compute()
    proposal3 = bd3.tick()
    assert proposal3 is None, "算力不足应不触发"

    # T12: 空闲时间不足时不触发
    bd4 = BoredomDrive()
    bd4.state.compute_margin = 0.5  # 算力充足
    bd4.state.last_micro_explore = time.time() - MICRO_EXPLORE_COOLDOWN - 1
    # last_info_intake 刚初始化，没有空闲
    proposal4 = bd4.tick()
    assert proposal4 is None, "空闲不足应不触发"

    # T13: get_stats
    stats = bd.get_stats()
    assert "level" in stats
    assert "threshold" in stats
    assert "total_micro_explores" in stats
    assert stats["k_b"] == K_B
    assert stats["lambda_b"] == LAMBDA_B
    assert stats["t_boredom"] == T_BOREDOM

    # T14: MicroExploreProposal to_dict
    prop = MicroExploreProposal(
        target="test", duration_s=3.0, weight=0.15, reason="test", timestamp=time.time()
    )
    d = prop.to_dict()
    assert d["target"] == "test"
    assert d["weight"] == 0.15

    # T15: 公式边缘情况
    bd5 = BoredomDrive()
    # t_idle = 0 → drive = 0
    bd5.state.last_info_intake = time.time()
    assert bd5.compute() < 1e-6
    # t_idle → ∞ → drive → k_b
    bd5.state.last_info_intake = time.time() - 1e6  # 超长空闲
    drive_inf = bd5.compute()
    assert abs(drive_inf - K_B) < 0.01, f"长时空闲应趋近 k_b({K_B})，实际 {drive_inf}"

    print(f"  [PASS] boredom_drive 自测通过 ({15} checks)")


if __name__ == "__main__":
    _test()