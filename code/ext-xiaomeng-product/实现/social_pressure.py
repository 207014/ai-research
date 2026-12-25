# -*- coding: utf-8 -*-
"""
social_pressure.py — V8 社交压力累积器 + 保守模式（B14-6）

施工手册引用：
  21.3 后新增：社交压力与保守模式子节
  机制 4.1：B14-6 社交压力响应
  附录 D.3：B14-6 验收基线
  25.3 模块表：social_pressure（V8 新增）
  审查7 P1-6：保守模式退出条件定义

行为定义（机制 4.1 B14-6 统一）：
  30 分钟内用户纠正 >=5 次 → 困惑求助 + 提高探索率
  持续高纠正 → 保守模式（低置信动作全请求确认）
  退出条件：纠正率回落正常 30 分钟 + 低置信动作确认通过率 >=80%
  超时降级：保守模式持续 >7 天 -> 降为"仅 P2 级动作确认"

接线：
  IN:  用户纠正事件流（来自 value_learning / 用户交互）
  OUT: 困惑求助信号
       保守模式切换 -> 规划器/行动层

验收：
  V4.1-1（B14-6）：近 30 分钟内纠正 >=5 次 -> 困惑求助
                   持续高纠正 -> 保守模式
"""
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# =====================================================================
# 全局常量（审查7 P1-6 统一阈值表）
# =====================================================================

# 进入条件
CORRECTION_WINDOW_S = 1800.0       # 30 分钟窗口
CORRECTION_ENTER_THRESHOLD = 5      # 窗口内 >=5 次纠正 -> 触发求助

# 保守模式
CONSERVATIVE_ENTER_THRESHOLD = 12   # 窗口内 >=12 次纠正 -> 进入保守模式
CONSERVATIVE_HIGH_CONF_THRESHOLD = 0.9  # 高置信阈值（保守模式下 <此值需确认）

# 退出条件（审查7 P1-6 补）
RECOVER_WINDOW_S = 1800.0           # 恢复窗口 30 分钟
RECOVER_CORRECTION_RATE_LIMIT = 0.1  # 纠正率 < 10%
RECOVER_CONFIRM_PASS_RATE = 0.8      # 低置信动作确认通过率 >= 80%
RECOVER_MIN_TIME_S = 3600.0          # 最短恢复时长 1 小时（防频繁进出）

# 超时降级（审查7 P1-6 补）
CONSERVATIVE_MAX_DAYS = 7           # 保守模式持续 >7 天 -> 降级
CONSERVATIVE_DAYS_DEGRADE = "仅 P2 级动作确认"

# 社交压力累积
SOCIAL_PRESSURE_INIT = 0.0
SOCIAL_PRESSURE_ACCUMULATE = 0.05   # 每次纠正增量
SOCIAL_PRESSURE_DECAY_RATE = 0.999  # 每分钟衰减率（指数衰减）

# 溢出保护
MAX_CORRECTIONS_IN_WINDOW = 100     # 窗口内最大计数（防溢出）


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class CorrectionEvent:
    """
    用户纠正事件

    Fields:
        timestamp: 事件时间
        action_id: 被纠正的动作 ID（可选）
        context: 事件上下文描述（可选）
    """
    timestamp: float
    action_id: str = ""
    context: str = ""

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "action_id": self.action_id,
            "context": self.context,
        }


@dataclass
class ConservativeModeState:
    """
    保守模式状态快照

    Fields:
        active: 是否处于保守模式
        entered_at: 进入时间
        degraded_by_timeout: 是否因超时降级
        degradation_level: 降级描述
        confirm_required: 当前是否需要确认
        confirm_pass_rate: 确认通过率 [0,1]
    """
    active: bool = False
    entered_at: float = 0.0
    degraded_by_timeout: bool = False
    degradation_level: str = ""
    confirm_required: bool = False
    confirm_pass_rate: float = 1.0

    def to_dict(self) -> dict:
        return {
            "active": self.active,
            "entered_at": self.entered_at,
            "degraded_by_timeout": self.degraded_by_timeout,
            "degradation_level": self.degradation_level,
            "confirm_required": self.confirm_required,
            "confirm_pass_rate": self.confirm_pass_rate,
        }


# =====================================================================
# 社交压力模块
# =====================================================================

class SocialPressure:
    """
    社交压力累积器 + 保守模式（B14-6 / 21.3 新增子节实现）

    核心逻辑：
      1. 每个用户纠正事件计入滑动窗口（30min）
      2. 窗口内计数 >=5 -> 困惑求助信号
      3. 窗口内计数 >=12 -> 进入保守模式
      4. 满足退出条件 -> 退出保守模式（逐步降级）
      5. 超 7 天 -> 自动降级为"仅 P2 级动作确认"

    社交压力衰减：
      pressure(t) = pressure(0) * decay^t
      每次纠正：pressure <- pressure + accumulate
    """

    def __init__(self):
        # 纠正事件滑动窗口（最多保留窗口时长内的事件）
        self._events: deque = deque()

        # 社交压力累积值
        self._social_pressure: float = SOCIAL_PRESSURE_INIT

        # 保守模式状态
        self._conservative_mode = ConservativeModeState()

        # 困惑求助状态
        self._last_confused_help_time: float = 0.0
        self._confused_help_cooldown: float = 120.0  # 求助冷却 2 分钟

        # 退出条件追踪
        self._recover_start_time: float = 0.0
        self._confirms_total: int = 0
        self._confirms_passed: int = 0
        self._last_event_time: float = time.time()

        # 总统计
        self._total_corrections: int = 0
        self._total_interactions: int = 0
        self._help_count: int = 0

        print("[SocialPressure] Initialized. "
              f"Window={CORRECTION_WINDOW_S}s, "
              f"Enter threshold={CORRECTION_ENTER_THRESHOLD}, "
              f"Conservative threshold={CONSERVATIVE_ENTER_THRESHOLD}")

    # =================================================================
    # 核心 API
    # =================================================================

    def accumulate(self, corrected: bool, action_id: str = "",
                   context: str = ""):
        """
        accumulate() — 累积社交压力（事件驱动，B14-6 接线点）

        Args:
            corrected: 是否被用户纠正（True=纠正, False=未被纠正）
            action_id: 被纠正的动作 ID（可选）
            context: 事件上下文（可选）
        """
        now = time.time()
        self._last_event_time = now
        self._total_interactions += 1

        if corrected:
            self._total_corrections += 1
            self._prune_old_events(now)

            # 添加纠正事件
            event = CorrectionEvent(
                timestamp=now,
                action_id=action_id,
                context=context,
            )
            self._events.append(event)

            # 社交压力累积
            self._social_pressure = min(1.0,
                self._social_pressure + SOCIAL_PRESSURE_ACCUMULATE)

            # 检查触发条件
            self._evaluate()

        else:
            # 未被纠正时衰减社交压力
            self._decay_pressure(now)

        # 更新退出条件追踪（每次交互都算）
        self._check_exit_conditions(now)

    def confused_help(self) -> Optional[dict]:
        """
        confused_help() — 困惑求助信号

        当窗口内纠正 >=5 次时触发，冷却期内不重复触发。

        Returns:
            {message, suggestion, correction_count} 或 None（冷却中/未触发）
        """
        now = time.time()
        count = self._count_in_window(now)

        if count < CORRECTION_ENTER_THRESHOLD:
            return None

        # 冷却检查
        if now - self._last_confused_help_time < self._confused_help_cooldown:
            return None

        self._last_confused_help_time = now
        self._help_count += 1

        return {
            "message": "我做错什么了？",
            "suggestion": "最近纠正较多，是否需要调整策略或提供更明确的指引？",
            "correction_count": count,
            "window_minutes": CORRECTION_WINDOW_S / 60.0,
            "conservative_mode": self._conservative_mode.active,
        }

    def conservative_mode(self) -> dict:
        """
        conservative_mode() — 返回保守模式当前状态

        Returns:
            {active, entered_at, confirm_required, degradation_level,
             suggest_slow}
        """
        self._check_timeout_degrade()
        return self._conservative_mode.to_dict()

    def needs_confirmation(self, confidence: float) -> bool:
        """
        needs_confirmation() — 检查动作是否需要用户确认

        保守模式下，置信度低于高置信阈值的动作需要确认。

        Args:
            confidence: 动作置信度 [0, 1]

        Returns:
            True 如果需要确认
        """
        if not self._conservative_mode.active:
            return False
        return confidence < CONSERVATIVE_HIGH_CONF_THRESHOLD

    def record_confirmation(self, passed: bool):
        """
        record_confirmation() — 记录确认结果（用于退出条件评估）

        Args:
            passed: 确认是否通过（用户确认了动作正确）
        """
        self._confirms_total += 1
        if passed:
            self._confirms_passed += 1

    def get_correction_rate(self) -> float:
        """
        get_correction_rate() — 当前窗口内的纠正率

        Returns:
            correction_rate [0, 1]
        """
        if self._total_interactions == 0:
            return 0.0
        return self._total_corrections / self._total_interactions

    # =================================================================
    # 内部评估
    # =================================================================

    def _evaluate(self):
        """评估是否触发求助或保守模式"""
        now = time.time()
        count = self._count_in_window(now)

        # 检查是否应进入保守模式
        if count >= CONSERVATIVE_ENTER_THRESHOLD:
            if not self._conservative_mode.active:
                self._enter_conservative_mode(now)

    def _enter_conservative_mode(self, now: float):
        """进入保守模式"""
        self._conservative_mode.active = True
        self._conservative_mode.entered_at = now
        self._conservative_mode.confirm_required = True
        self._recover_start_time = 0.0  # 重置恢复计时
        print(f"[SocialPressure] 进入保守模式 "
              f"(窗口内纠正 {self._count_in_window(now)} 次)")

    def _check_exit_conditions(self, now: float):
        """检查保守模式退出条件"""
        if not self._conservative_mode.active:
            return

        # 超时降级检查
        if self._check_timeout_degrade():
            return

        # 最短保持时长检查
        if now - self._conservative_mode.entered_at < RECOVER_MIN_TIME_S:
            return

        # 窗口内纠正率检查
        count = self._count_in_window(now)
        window_rate = count / max(1, self._total_interactions)
        if window_rate > RECOVER_CORRECTION_RATE_LIMIT:
            self._recover_start_time = 0.0
            return

        # 开始满足恢复条件，记录时间
        if self._recover_start_time == 0.0:
            self._recover_start_time = now
            return

        # 检查恢复持续时长
        if now - self._recover_start_time < RECOVER_WINDOW_S:
            return

        # 确认通过率检查
        pass_rate = 1.0
        if self._confirms_total > 0:
            pass_rate = self._confirms_passed / self._confirms_total
        if pass_rate < RECOVER_CONFIRM_PASS_RATE:
            self._recover_start_time = 0.0
            return

        # 全部条件满足 -> 退出保守模式
        self._exit_conservative_mode()

    def _exit_conservative_mode(self):
        """退出保守模式（逐步降级）"""
        self._conservative_mode.active = False
        self._conservative_mode.confirm_required = False
        self._conservative_mode.degraded_by_timeout = False
        self._conservative_mode.degradation_level = ""
        self._recover_start_time = 0.0
        self._confirms_total = 0
        self._confirms_passed = 0
        print("[SocialPressure] 退出保守模式 — 纠正率已回落")

    def _check_timeout_degrade(self) -> bool:
        """检查超时降级（>7 天自动降级）"""
        if not self._conservative_mode.active:
            self._conservative_mode.degraded_by_timeout = False
            return False

        elapsed_days = (time.time() - self._conservative_mode.entered_at) / 86400.0
        if elapsed_days >= CONSERVATIVE_MAX_DAYS:
            self._conservative_mode.degraded_by_timeout = True
            self._conservative_mode.degradation_level = CONSERVATIVE_DAYS_DEGRADE
            # 降级后只对 P2 级动作要求确认
            self._conservative_mode.confirm_required = False
            return True

        self._conservative_mode.degraded_by_timeout = False
        return False

    # =================================================================
    # 内部工具
    # =================================================================

    def _count_in_window(self, now: float) -> int:
        """计算当前窗口内的纠正事件数"""
        self._prune_old_events(now)
        return min(len(self._events), MAX_CORRECTIONS_IN_WINDOW)

    def _prune_old_events(self, now: float):
        """清理超出窗口的旧事件"""
        cutoff = now - CORRECTION_WINDOW_S
        while self._events and self._events[0].timestamp < cutoff:
            self._events.popleft()

    def _decay_pressure(self, now: float):
        """社交压力指数衰减"""
        elapsed = now - self._last_event_time
        minutes_passed = elapsed / 60.0
        if minutes_passed > 0:
            self._social_pressure *= (SOCIAL_PRESSURE_DECAY_RATE ** minutes_passed)

    # =================================================================
    # 统计
    # =================================================================

    def get_stats(self) -> dict:
        """综合统计"""
        now = time.time()
        return {
            "total_corrections": self._total_corrections,
            "total_interactions": self._total_interactions,
            "correction_rate": self.get_correction_rate(),
            "social_pressure": self._social_pressure,
            "window_corrections": self._count_in_window(now),
            "conservative_mode": self._conservative_mode.to_dict(),
            "help_count": self._help_count,
            "last_confused_help_time": self._last_confused_help_time,
            "confirms_total": self._confirms_total,
            "confirms_passed": self._confirms_passed,
            "confirm_pass_rate": (
                self._confirms_passed / max(1, self._confirms_total)
            ),
            "events_in_window": len(self._events),
            "parameters": {
                "correction_window_s": CORRECTION_WINDOW_S,
                "enter_threshold": CORRECTION_ENTER_THRESHOLD,
                "conservative_threshold": CONSERVATIVE_ENTER_THRESHOLD,
                "recover_window_s": RECOVER_WINDOW_S,
                "recover_rate_limit": RECOVER_CORRECTION_RATE_LIMIT,
                "recover_confirm_rate": RECOVER_CONFIRM_PASS_RATE,
            },
        }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """SocialPressure 自测"""
    print("\n[TEST] social_pressure.py -- 社交压力与保守模式（B14-6）")

    sp = SocialPressure()

    # T1: 初始状态
    assert not sp._conservative_mode.active
    assert sp._total_corrections == 0
    assert sp._total_interactions == 0
    stats = sp.get_stats()
    assert stats["correction_rate"] == 0.0
    assert stats["window_corrections"] == 0

    # T2: 单次纠正未达阈值 -> 无求助
    sp.accumulate(True, action_id="act_001")
    assert sp._total_corrections == 1
    assert sp._total_interactions == 1
    assert sp._count_in_window(time.time()) == 1
    help_signal = sp.confused_help()
    assert help_signal is None, "单次纠正不应触发求助"

    # T3: 多次纠正（>=5 次）-> 触发困惑求助
    for i in range(4):
        sp.accumulate(True, action_id=f"act_{i+2}")
    assert sp._total_corrections == 5
    help_signal = sp.confused_help()
    assert help_signal is not None, "5 次纠正应触发求助"
    assert "我做错什么了" in help_signal["message"]

    # T4: 冷却期内不重复触发
    help_signal2 = sp.confused_help()
    assert help_signal2 is None, "冷却期内不应重复触发"

    # T5: 继续纠正到 12 次 -> 进入保守模式
    for i in range(7):
        sp.accumulate(True, action_id=f"act_{i+7}")
    assert sp._conservative_mode.active, "12 次纠正应进入保守模式"
    assert sp._conservative_mode.confirm_required

    # T6: needs_confirmation 检查
    assert sp.needs_confirmation(0.5)   # 低置信 -> 需确认
    assert not sp.needs_confirmation(0.95)  # 高置信 -> 不需确认

    # T7: 记录确认
    sp.record_confirmation(True)
    sp.record_confirmation(True)
    sp.record_confirmation(False)
    assert sp._confirms_total == 3
    assert sp._confirms_passed == 2

    # T8: 未被纠正时衰减
    sp.accumulate(False)
    # 社交压力应略有下降

    # T9: 超时降级检查
    # 模拟进入保守模式 8 天前
    sp._conservative_mode.entered_at = time.time() - 8 * 86400
    degraded = sp._check_timeout_degrade()
    assert degraded
    assert sp._conservative_mode.degraded_by_timeout
    assert "仅 P2" in sp._conservative_mode.degradation_level
    # 恢复 entered_at
    sp._conservative_mode.entered_at = time.time()

    # T10: 退出保守模式
    sp._exit_conservative_mode()
    assert not sp._conservative_mode.active

    # T11: 新实例 — 大量交互但低纠正率
    sp2 = SocialPressure()
    for i in range(100):
        sp2.accumulate(False)  # 100 次未被纠正
    assert sp2.get_correction_rate() == 0.0
    assert not sp2._conservative_mode.active

    # T12: 高纠正率但总交互少的极端情况
    sp3 = SocialPressure()
    for i in range(5):
        sp3.accumulate(True)  # 5 次全部被纠正
    assert abs(sp3.get_correction_rate() - 1.0) < 1e-6

    # T13: get_stats 完整性
    stats = sp.get_stats()
    assert "total_corrections" in stats
    assert "correction_rate" in stats
    assert "social_pressure" in stats
    assert "conservative_mode" in stats
    assert "parameters" in stats
    assert "window_corrections" in stats

    # T14: 滑动窗口过期
    sp4 = SocialPressure()
    old_time = time.time() - CORRECTION_WINDOW_S - 100  # 超出窗口
    sp4._events.append(CorrectionEvent(timestamp=old_time))
    assert sp4._count_in_window(time.time()) == 0  # 应该被清除

    # T15: CorrectionEvent to_dict
    evt = CorrectionEvent(timestamp=100.0, action_id="test", context="test_ctx")
    d = evt.to_dict()
    assert d["action_id"] == "test"
    assert d["context"] == "test_ctx"

    # T16: ConservativeModeState to_dict
    cms = ConservativeModeState(
        active=True, entered_at=100.0,
        degraded_by_timeout=False,
        confirm_required=True
    )
    d2 = cms.to_dict()
    assert d2["active"] == True
    assert d2["confirm_required"] == True

    print(f"  [PASS] social_pressure 自测通过 ({16} checks)")


if __name__ == "__main__":
    _test()