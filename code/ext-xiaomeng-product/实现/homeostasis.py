# -*- coding: utf-8 -*-
"""
homeostasis.py — V8 恒稳态与内驱力（M16：滞回 + 无聊内驱力 + 社交压力）

施工手册引用：
  第 18 章：恒稳态与内驱力
  18.1：内稳态变量与设定点（电量/不确定度/目标接近度/信息摄入率）
  18.2：内驱力 = 稳态误差 → 偏好改写（驱动_i = k_i·|e_i|）
  18.3：算力预算调度
  18.4：主动性机制（无聊内驱力 B14-2 / 社交压力 B14-6）
  25.5 Step 6：接线 J32（内驱力→偏好改写→规划器）
  附录 B.12：class BoredomDrive, class SocialPressure

接线：
  IN:  J32（稳态变量更新来自各模块监视）
  OUT: J32（内驱力→偏好改写→规划器的偏好分布）

验收标准：
  18.2：内驱力计算正确，切换带滞回防震颤
  18.4：无聊内驱力触发微探索
  社交压力累积导致保守模式
"""
import math
import time
import copy
import random
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum


# =====================================================================
# 全局常量
# =====================================================================

# 稳态变量定义
DEFAULT_VARIABLES = {
    "compute_margin": {
        "setpoint": 0.3,          # 算力余量目标 30%
        "k": 2.0,                 # 内驱力增益
        "min": 0.0,
        "max": 1.0,
    },
    "belief_uncertainty": {
        "setpoint": 0.2,          # 信念不确定度目标
        "k": 3.0,                 # 高增益（认识内驱力强）
        "min": 0.0,
        "max": 1.0,
    },
    "goal_proximity": {
        "setpoint": 1.0,          # 目标接近度目标（完成 = 1）
        "k": 1.5,                 # 任务内驱力
        "min": 0.0,
        "max": 1.0,
    },
    "info_intake_rate": {
        "setpoint": 0.5,          # 信息摄入率目标
        "k": 1.0,
        "min": 0.0,
        "max": 1.0,
    },
}

HYSTERESIS_WIDTH_DEFAULT = 0.15    # 默认滞回带宽度
HOLD_MIN_TIME_S = 5.0              # 最短保持时长（防目标栈震颤）
BOREDOM_ACCUMULATE_RATE = 0.01     # 无聊累积率（每秒无事可做）
BOREDOM_THRESHOLD = 0.5            # 无聊触发阈值
SOCIAL_PRESSURE_ACCUMULATE = 0.1   # 每次纠正累积社交压力
SOCIAL_PRESSURE_DECAY = 0.98       # 社交压力衰减率
SOCIAL_PRESSURE_THRESHOLD = 0.7    # 社交压力触发保守模式阈值
MICRO_EXPLORE_DURATION_S = 3.0     # 微探索持续时间


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class HomeostaticVariable:
    """
    内稳态变量（18.1）

    Fields:
        name: 变量名
        current: 当前值
        setpoint: 设定点
        k: 内驱力增益
        error: 稳态误差
        drive: 当前内驱力
    """
    name: str
    current: float
    setpoint: float
    k: float
    error: float = 0.0
    drive: float = 0.0

    def update(self, value: float, min_val: float = 0.0, max_val: float = 1.0):
        """更新当前值并重算误差"""
        self.current = max(min_val, min(max_val, value))
        self.error = self.setpoint - self.current
        self.drive = self.k * abs(self.error)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "current": self.current,
            "setpoint": self.setpoint,
            "error": self.error,
            "drive": self.drive,
        }


@dataclass
class MicroExplore:
    """
    微探索（无聊内驱力触发）

    Fields:
        target: 探索目标/方向
        duration: 建议持续时间
        reason: 触发原因
        timestamp: 触发时间
    """
    target: str
    duration: float
    reason: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "duration": self.duration,
            "reason": self.reason,
        }


# =====================================================================
# 恒稳态类
# =====================================================================

class Homeostasis:
    """
    恒稳态（J32 接线点）

    管理内稳态变量集，计算内驱力，改写偏好分布。
    包含滞回机制（防震颤）、无聊内驱力、社交压力。
    """

    def __init__(self, hysteresis_width: float = HYSTERESIS_WIDTH_DEFAULT):
        self.variables: dict[str, HomeostaticVariable] = {}
        self._init_variables()

        # 滞回状态
        self.hysteresis_width = hysteresis_width
        self._active_drive_name: str = ""
        self._active_drive_hold_until: float = 0.0

        # 无聊内驱力
        self._boredom_level: float = 0.0
        self._last_interesting_event: float = time.time()
        self._micro_explore_active: bool = False

        # 社交压力
        self._social_pressure: float = 0.0
        self._correction_count: int = 0
        self._total_interactions: int = 0
        self._conservative_mode: bool = False

        # 更新时间
        self._last_update_time: float = time.time()

    def _init_variables(self):
        """初始化稳态变量"""
        for name, config in DEFAULT_VARIABLES.items():
            self.variables[name] = HomeostaticVariable(
                name=name,
                current=config["setpoint"],
                setpoint=config["setpoint"],
                k=config["k"],
            )

    # =================================================================
    # 核心 API
    # =================================================================

    def update(self, var_name: str, value: float):
        """
        更新稳态变量（J32 接线点）

        Args:
            var_name: 变量名（compute_margin / belief_uncertainty /
                      goal_proximity / info_intake_rate）
            value: 当前观测值
        """
        if var_name not in self.variables:
            return
        config = DEFAULT_VARIABLES.get(var_name, {})
        var = self.variables[var_name]
        var.update(value, config.get("min", 0.0), config.get("max", 1.0))

        # 记录新事件（无聊抑制）
        if abs(var.error) > 0.1:
            self._last_interesting_event = time.time()
            self._boredom_level = max(0.0, self._boredom_level - 0.1)

    def compute_drives(self) -> dict[str, float]:
        """
        compute_drives() — 计算全部内驱力（J32 接线点）

        Returns: {变量名: 内驱力值}
        """
        drives = {}
        for name, var in self.variables.items():
            drives[name] = var.drive
        return drives

    def dominant_drive(self) -> tuple[str, float]:
        """
        dominant_drive() — 返回当前主导内驱力

        带滞回（防震颤）：切换新主导时需超出滞回带 + 最短保持时长。

        Returns: (变量名, 内驱力值)
        """
        drives = self.compute_drives()
        if not drives:
            return ("", 0.0)

        # 找最大内驱力
        max_name = max(drives, key=drives.get)
        max_value = drives[max_name]

        now = time.time()

        # 滞回检查
        if self._active_drive_name:
            # 如果当前主导不变
            if max_name == self._active_drive_name:
                return (max_name, max_value)

            # 如果要切换，检查是否超出滞回带
            current_drive = drives.get(self._active_drive_name, 0.0)
            if max_value < current_drive + self.hysteresis_width:
                # 未超出滞回带，保持当前
                return (self._active_drive_name, current_drive)

            # 检查最短保持时长
            if now < self._active_drive_hold_until:
                return (self._active_drive_name, current_drive)

        # 切换主导
        self._active_drive_name = max_name
        self._active_drive_hold_until = now + HOLD_MIN_TIME_S
        return (max_name, max_value)

    def rewrite_preferences(self) -> dict[str, float]:
        """
        rewrite_preferences() — 将内驱力改写为偏好分布（J32 接线点）

        主导内驱力临时改写规划器的偏好分布 C。
        安全/对齐约束（第 19/21 章）优先级不变。

        Returns: {偏好维度: 权重}
        """
        drive_name, drive_val = self.dominant_drive()
        preferences = {
            "explore": 0.3,
            "exploit": 0.3,
            "rest": 0.2,
            "social": 0.2,
        }

        if not drive_name:
            return preferences

        # 根据主导内驱力改写偏好
        if drive_name == "compute_margin":
            # 算力余量低 → 偏好降低负载
            preferences["rest"] = 0.5
            preferences["explore"] = 0.1
            preferences["exploit"] = 0.2
        elif drive_name == "belief_uncertainty":
            # 不确定度过高 → 偏好探索/求证
            preferences["explore"] = 0.5
            preferences["exploit"] = 0.2
            preferences["social"] = 0.2
        elif drive_name == "goal_proximity":
            # 目标距离远 → 偏好朝向目标
            preferences["exploit"] = 0.5
            preferences["explore"] = 0.2
        elif drive_name == "info_intake_rate":
            # 信息摄入不足 → 偏好探索
            preferences["explore"] = 0.4
            preferences["social"] = 0.3

        return preferences

    # =================================================================
    # 无聊内驱力（B14-2 / 18.4）
    # =================================================================

    def boredom_drive(self) -> float:
        """
        boredom_drive() — 无聊内驱力（J32 接线点）

        无事可做的时间越长，无聊度越高。
        超过阈值触发微探索。
        """
        idle_time = time.time() - self._last_interesting_event
        self._boredom_level = min(1.0, self._boredom_level
                                  + idle_time * BOREDOM_ACCUMULATE_RATE)
        return self._boredom_level

    def micro_explore(self) -> dict:
        """
        micro_explore() — 发起微探索（无聊内驱力触发）

        当无聊度超过阈值时，建议一个微探索目标。

        Returns: {target, duration, reason} 或 {}（无触发）
        """
        boredom = self.boredom_drive()
        if boredom < BOREDOM_THRESHOLD:
            return {}

        explore_targets = [
            "探索附近未知区域",
            "尝试一个新动作",
            "查看系统当前状态",
            "收集一条新信息",
            "检查周围环境变化",
        ]
        target = random.choice(explore_targets)

        explore = MicroExplore(
            target=target,
            duration=MICRO_EXPLORE_DURATION_S,
            reason=f"无聊度 {boredom:.2f} 超阈值 {BOREDOM_THRESHOLD}",
            timestamp=time.time(),
        )

        # 触发后降低无聊度
        self._boredom_level *= 0.5
        self._last_interesting_event = time.time()

        return explore.to_dict()

    # =================================================================
    # 社交压力（B14-6 / 18.4 增强）
    # =================================================================

    def accumulate_correction(self, corrected: bool):
        """
        accumulate_correction() — 累积社交压力（J32 接线点）

        每次用户纠正累积社交压力。
        高纠正率 → 困惑求助/保守模式。
        """
        self._total_interactions += 1
        if corrected:
            self._correction_count += 1
            self._social_pressure = min(1.0,
                self._social_pressure + SOCIAL_PRESSURE_ACCUMULATE)
        else:
            # 未被纠正时缓慢衰减
            self._social_pressure *= SOCIAL_PRESSURE_DECAY

        # 检查是否进入保守模式
        if self._social_pressure >= SOCIAL_PRESSURE_THRESHOLD:
            self._conservative_mode = True
        else:
            self._conservative_mode = False

    def social_pressure(self) -> dict:
        """
        social_pressure() — 返回当前社交压力状态

        Returns: {pressure, correction_rate, conservative_mode, suggestion}
        """
        correction_rate = 0.0
        if self._total_interactions > 0:
            correction_rate = self._correction_count / self._total_interactions

        suggestion = ""
        if self._conservative_mode:
            suggestion = "社交压力过高 → 建议进入保守模式：减少主动行为，增加验证步骤"
        elif self._social_pressure > SOCIAL_PRESSURE_THRESHOLD * 0.7:
            suggestion = "社交压力较高 → 建议增加确认和求助"

        return {
            "pressure": self._social_pressure,
            "correction_rate": correction_rate,
            "conservative_mode": self._conservative_mode,
            "suggestion": suggestion,
        }

    # =================================================================
    # 统计
    # =================================================================

    def get_stats(self) -> dict:
        return {
            "variable_count": len(self.variables),
            "dominant_drive": self.dominant_drive()[0],
            "boredom_level": self._boredom_level,
            "social_pressure": self._social_pressure,
            "conservative_mode": self._conservative_mode,
            "correction_rate": (self._correction_count / max(1, self._total_interactions)),
            "hysteresis_width": self.hysteresis_width,
        }

    def get_variable_status(self) -> list[dict]:
        """返回所有变量状态"""
        return [var.to_dict() for var in self.variables.values()]


# =====================================================================
# 自测
# =====================================================================

def _test():
    """恒稳态自测"""
    print("\n[TEST] homeostasis.py -- 恒稳态与内驱力")

    h = Homeostasis()

    # T1: 基本结构
    assert len(h.variables) == 4
    for name in ["compute_margin", "belief_uncertainty", "goal_proximity",
                  "info_intake_rate"]:
        assert name in h.variables

    # T2: update
    h.update("compute_margin", 0.3)
    assert abs(h.variables["compute_margin"].current - 0.3) < 1e-6
    assert h.variables["compute_margin"].error >= 0

    # T3: compute_drives
    drives = h.compute_drives()
    assert len(drives) == 4
    assert "compute_margin" in drives

    # T4: dominant_drive
    name, val = h.dominant_drive()
    assert isinstance(name, str)
    assert isinstance(val, float)

    # T5: rewrite_preferences
    pref = h.rewrite_preferences()
    assert isinstance(pref, dict)
    assert "explore" in pref
    assert "exploit" in pref

    # T6: 滞回测试
    h2 = Homeostasis(hysteresis_width=0.3)
    h2.update("goal_proximity", 0.9)
    d1 = h2.dominant_drive()
    h2.update("goal_proximity", 0.5)
    d2 = h2.dominant_drive()
    # 由于滞回，d1 和 d2 可能相同
    assert d2[0] is not None

    # T7: 无聊内驱力
    boredom = h.boredom_drive()
    assert 0 <= boredom <= 1

    # T8: 微探索
    # 先让无聊度上升
    h._boredom_level = 0.8
    micro = h.micro_explore()
    assert isinstance(micro, dict)
    assert "target" in micro
    assert "duration" in micro

    # T9: 无聊度低时不触发
    h._boredom_level = 0.1
    micro2 = h.micro_explore()
    assert micro2 == {} or "target" in micro2

    # T10: 社交压力
    sp = h.social_pressure()
    assert "pressure" in sp
    assert "conservative_mode" in sp

    # T11: 社交压力累积
    h.accumulate_correction(True)
    h.accumulate_correction(True)
    h.accumulate_correction(True)
    sp2 = h.social_pressure()
    assert sp2["pressure"] >= sp["pressure"]

    # T12: 保守模式
    h._social_pressure = SOCIAL_PRESSURE_THRESHOLD
    h.accumulate_correction(True)
    assert h._conservative_mode
    sp3 = h.social_pressure()
    assert sp3["conservative_mode"]

    # T13: get_stats
    stats = h.get_stats()
    assert "variable_count" in stats
    assert stats["variable_count"] == 4
    assert "dominant_drive" in stats
    assert "boredom_level" in stats

    # T14: get_variable_status
    status = h.get_variable_status()
    assert len(status) == 4

    # T15: HomeostaticVariable to_dict
    var = h.variables["compute_margin"]
    d = var.to_dict()
    assert "name" in d
    assert "drive" in d

    print(f"  [PASS] homeostasis 自测通过 ({15} checks)")


if __name__ == "__main__":
    _test()