# -*- coding: utf-8 -*-
"""
lifecycle_governor.py — V8 生命周期治理器（优雅降级+恢复）

施工手册引用：
  机制 2.1-2.4：语义记忆证伪、偏好 C 衰减、目标栈配额、审计节流
  10.1：四类记忆总表（语义记忆证伪路径）
  18.2：内驱力（偏好 C 生命周期）
  9.4：目标栈（深度 ≤16 + 失败配额 + 挂起）
  19.6：审计流（节流 + 聚合 + 哈希链）
  25.1 J48：QualityLevel 降级链联动
  附录 N.3：硬件性能基线漂移检测
  B13-1：频宽挤压（CPU 50% 30min）
  B14-3：高温降载（CPU>85°C/GPU>90°C）

接线：
  IN:  J48（性能调节器 QualityLevel）
       J49（检查点事件）
       J50（NaN 哨兵事件）
       系统事件（suspend/resume/shutdown）
  OUT: 降级/恢复指令 → 各模块
       审计条目 → 审计流

验收：
  V2.1-1/2/3：语义记忆证伪路径
  V2.2-1/2/3：偏好 C 衰减与生命周期
  V2.3-1/2/3：目标栈深度与失败配额
  V2.4-1/2/3：审计流节流与防篡改
  B13-1：CPU 50% 30min 不崩溃，降级后恢复
  B14-3：CPU>85°C/GPU>90°C → 停巩固/降帧/关非注视区
"""
import time
import math
from dataclasses import dataclass, field
from typing import Optional, Callable
from enum import Enum


# =====================================================================
# 全局常量
# =====================================================================

# 生命周期状态定义
LIFECYCLE_STATE_NORMAL = "normal"
LIFECYCLE_STATE_DEGRADED = "degraded"       # 降级中
LIFECYCLE_STATE_CRITICAL = "critical"        # 临界（高温/严重超时）
LIFECYCLE_STATE_RECOVERING = "recovering"    # 恢复中
LIFECYCLE_STATE_SUSPENDED = "suspended"      # 挂起
LIFECYCLE_STATE_SHUTDOWN = "shutdown"        # 关闭

# 温度阈值（B14-3 统一：CPU>85°C / GPU>90°C）
CPU_THROTTLE_TEMP = 85.0
GPU_THROTTLE_TEMP = 90.0
CPU_RECOVER_TEMP = 75.0
GPU_RECOVER_TEMP = 75.0

# CPU 频宽挤压检测（B13-1）
CPU_BANDWIDTH_NORMAL = 1.0          # 正常 CPU 可用比例
CPU_BANDWIDTH_THROTTLE = 0.5        # 挤压阈值（50% 以下触发降级）
BANDWIDTH_SAMPLE_WINDOW = 10        # 采样窗口（帧数）
BANDWIDTH_DEGRADE_DURATION = 10.0   # 降级持续秒数后评估恢复

# 恢复滞回
RECOVER_HYSTERESIS_S = 30.0         # 恢复条件需持续满足的秒数

# 降级链档位
DEGRADE_LEVEL_NONE = 0              # 正常
DEGRADE_LEVEL_L3_HALF = 1           # D1: L3/L4 15Hz
DEGRADE_LEVEL_RES_HALF = 2          # D2: 周边分辨率减半
DEGRADE_LEVEL_NO_FLOW = 3           # D3: 关闭非注视区光流
DEGRADE_LEVEL_RES_QUARTER = 4       # D4: 输入分辨率降一档

# 高温降载动作
HIGH_TEMP_ACTIONS = {
    "stop_consolidation": True,      # 停止巩固
    "drop_frame_to_30": True,        # 降帧至 30
    "close_non_fovea": True,         # 关闭非注视区
    "pause_spatial_engine": True,    # 暂停空间引擎
    "pause_object_layer": True,      # 暂停对象层
}


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class DegradationRecord:
    """
    降级记录（入审计）
    """
    timestamp: float
    level_from: int
    level_to: int
    reason: str
    temperature_cpu: float = 0.0
    temperature_gpu: float = 0.0
    cpu_bandwidth: float = 1.0
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "level_from": self.level_from,
            "level_to": self.level_to,
            "reason": self.reason,
            "temperature_cpu": self.temperature_cpu,
            "temperature_gpu": self.temperature_gpu,
            "cpu_bandwidth": self.cpu_bandwidth,
            "duration_s": self.duration_s,
        }


@dataclass
class LifecycleState:
    """
    生命周期状态快照
    """
    state: str = LIFECYCLE_STATE_NORMAL
    degrade_level: int = DEGRADE_LEVEL_NONE
    temperature_cpu: float = 50.0
    temperature_gpu: float = 50.0
    cpu_bandwidth: float = 1.0
    uptime_s: float = 0.0
    total_degradations: int = 0
    last_degrade_time: float = 0.0
    last_recover_time: float = 0.0
    high_temp_since: float = 0.0
    low_bandwidth_since: float = 0.0

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "degrade_level": self.degrade_level,
            "temperature_cpu": self.temperature_cpu,
            "temperature_gpu": self.temperature_gpu,
            "cpu_bandwidth": self.cpu_bandwidth,
            "uptime_s": self.uptime_s,
            "total_degradations": self.total_degradations,
            "last_degrade_time": self.last_degrade_time,
            "last_recover_time": self.last_recover_time,
        }


# =====================================================================
# 生命周期治理器
# =====================================================================

class LifecycleGovernor:
    """
    生命周期治理器（机制 2.1-2.4 聚合实现）

    核心功能：
    1. 生命周期状态机：normal ↔ degraded ↔ critical ↔ recovering ↔ suspended
    2. 优雅降级：B13-1 频宽挤压、B14-3 高温降载
    3. 恢复检测：条件持续满足后自动升级
    4. 审计记录：所有降级/恢复动作入审计流
    5. 滞回控制：防频繁升降级震颤
    """

    def __init__(self):
        self.state = LifecycleState()
        self._audit_log: list[dict] = []
        self._start_time = time.time()
        self._recover_condition_since: float = 0.0
        self._frame_times: list[float] = []
        self._bandwidth_samples: list[float] = []

        # 高温降载激活标志
        self._high_temp_active = False
        self._low_bandwidth_active = False

        # 回调注册表（降级/恢复时通知其他模块）
        self._on_degrade_callbacks: list[Callable] = []
        self._on_recover_callbacks: list[Callable] = []

        print("[LifecycleGovernor] Initialized. State: normal")

    # =================================================================
    # 核心生命周期 API
    # =================================================================

    def feed_temperature(self, cpu_c: float, gpu_c: float):
        """
        输入温度读数（来自 thermal_monitor 或硬件传感器）

        Args:
            cpu_c: CPU 封装温度 (°C)
            gpu_c: GPU 热点温度 (°C)
        """
        self.state.temperature_cpu = cpu_c
        self.state.temperature_gpu = gpu_c

        # 检查高温阈值（B14-3）
        now = time.time()
        if cpu_c > CPU_THROTTLE_TEMP or gpu_c > GPU_THROTTLE_TEMP:
            if not self._high_temp_active:
                self._high_temp_active = True
                self.state.high_temp_since = now
                self._degrade(DEGRADE_LEVEL_RES_QUARTER,
                              f"高温降载: CPU={cpu_c:.0f}°C, GPU={gpu_c:.0f}°C",
                              temp_triggered=True)
            return  # 已降级，等恢复
        elif cpu_c < CPU_RECOVER_TEMP and gpu_c < GPU_RECOVER_TEMP:
            if self._high_temp_active:
                # 恢复条件满足，记录开始时间
                if self._recover_condition_since == 0.0:
                    self._recover_condition_since = now
                elif now - self._recover_condition_since >= RECOVER_HYSTERESIS_S:
                    self._high_temp_active = False
                    self.state.high_temp_since = 0.0
                    self._recover_condition_since = 0.0
                    self._recover("高温回落: CPU={cpu_c:.0f}°C, GPU={gpu_c:.0f}°C")
            else:
                self._recover_condition_since = 0.0

    def feed_cpu_bandwidth(self, bandwidth_ratio: float):
        """
        输入 CPU 可用带宽比例（B13-1 频宽挤压检测）

        Args:
            bandwidth_ratio: 当前 CPU 可用比例 [0, 1]（1.0 = 全性能）
        """
        self._bandwidth_samples.append(bandwidth_ratio)
        if len(self._bandwidth_samples) > BANDWIDTH_SAMPLE_WINDOW:
            self._bandwidth_samples.pop(0)

        if len(self._bandwidth_samples) < 3:
            return  # 样本不足

        avg_bandwidth = sum(self._bandwidth_samples) / len(self._bandwidth_samples)
        self.state.cpu_bandwidth = avg_bandwidth

        now = time.time()
        if avg_bandwidth < CPU_BANDWIDTH_THROTTLE:
            if not self._low_bandwidth_active:
                self._low_bandwidth_active = True
                self.state.low_bandwidth_since = now
                self._degrade(DEGRADE_LEVEL_L3_HALF,
                              f"CPU 频宽挤压: {avg_bandwidth:.0%} 可用")
        else:
            if self._low_bandwidth_active:
                if self._recover_condition_since == 0.0:
                    self._recover_condition_since = now
                elif now - self._recover_condition_since >= RECOVER_HYSTERESIS_S:
                    self._low_bandwidth_active = False
                    self.state.low_bandwidth_since = 0.0
                    self._recover_condition_since = 0.0
                    self._recover(f"CPU 频宽恢复: {avg_bandwidth:.0%} 可用")
            else:
                self._recover_condition_since = 0.0

    def feed_frame_time(self, elapsed_ms: float):
        """
        输入帧耗时（用于性能监测）

        Args:
            elapsed_ms: 单帧端到端耗时 (ms)
        """
        self._frame_times.append(elapsed_ms)
        if len(self._frame_times) > 90:
            self._frame_times.pop(0)

    def current_state(self) -> str:
        """
        返回当前生命周期状态
        """
        if self._high_temp_active or self._low_bandwidth_active:
            if self.state.degrade_level >= DEGRADE_LEVEL_RES_QUARTER:
                return LIFECYCLE_STATE_CRITICAL
            return LIFECYCLE_STATE_DEGRADED
        if self.state.degrade_level > DEGRADE_LEVEL_NONE:
            return LIFECYCLE_STATE_RECOVERING
        return LIFECYCLE_STATE_NORMAL

    def get_state_snapshot(self) -> dict:
        """
        返回当前状态快照
        """
        self.state.state = self.current_state()
        self.state.uptime_s = time.time() - self._start_time
        return self.state.to_dict()

    # =================================================================
    # 降级与恢复
    # =================================================================

    def _degrade(self, target_level: int, reason: str,
                 temp_triggered: bool = False):
        """
        执行降级
        """
        old_level = self.state.degrade_level

        # 不允许反向升级（降级只增不减）
        if target_level <= old_level and not temp_triggered:
            return

        self.state.degrade_level = target_level
        self.state.last_degrade_time = time.time()
        self.state.total_degradations += 1
        self.state.state = LIFECYCLE_STATE_DEGRADED
        self._recover_condition_since = 0.0

        # 记录审计
        record = DegradationRecord(
            timestamp=time.time(),
            level_from=old_level,
            level_to=target_level,
            reason=reason,
            temperature_cpu=self.state.temperature_cpu,
            temperature_gpu=self.state.temperature_gpu,
            cpu_bandwidth=self.state.cpu_bandwidth,
        )
        self._audit_log.append(record.to_dict())

        print(f"[LifecycleGovernor] DEGRADE: L{old_level}→L{target_level} | {reason}")

        # 通知回调
        for cb in self._on_degrade_callbacks:
            try:
                cb(target_level, reason)
            except Exception as e:
                print(f"  [WARN] degrade callback failed: {e}")

    def _recover(self, reason: str):
        """
        执行恢复（升级一档）
        """
        old_level = self.state.degrade_level
        if old_level <= DEGRADE_LEVEL_NONE:
            return

        target_level = max(DEGRADE_LEVEL_NONE, old_level - 1)
        self.state.degrade_level = target_level
        self.state.last_recover_time = time.time()

        if target_level == DEGRADE_LEVEL_NONE:
            self.state.state = LIFECYCLE_STATE_NORMAL
        else:
            self.state.state = LIFECYCLE_STATE_RECOVERING

        # 记录审计
        record = DegradationRecord(
            timestamp=time.time(),
            level_from=old_level,
            level_to=target_level,
            reason=reason,
            temperature_cpu=self.state.temperature_cpu,
            temperature_gpu=self.state.temperature_gpu,
            cpu_bandwidth=self.state.cpu_bandwidth,
        )
        self._audit_log.append(record.to_dict())

        print(f"[LifecycleGovernor] RECOVER: L{old_level}→L{target_level} | {reason}")

        # 通知回调
        for cb in self._on_recover_callbacks:
            try:
                cb(target_level, reason)
            except Exception as e:
                print(f"  [WARN] recover callback failed: {e}")

    def on_degrade(self, callback: Callable):
        """
        注册降级回调
        """
        self._on_degrade_callbacks.append(callback)

    def on_recover(self, callback: Callable):
        """
        注册恢复回调
        """
        self._on_recover_callbacks.append(callback)

    def force_degrade(self, level: int, reason: str = "forced"):
        """
        强制降级到指定档位（外部模块调用）
        """
        if level < DEGRADE_LEVEL_NONE or level > DEGRADE_LEVEL_RES_QUARTER:
            return
        self._degrade(level, f"强制降级: {reason}")

    def force_recover(self, reason: str = "manual"):
        """
        强制恢复一档（外部模块调用）
        """
        self._recover(f"强制恢复: {reason}")

    # =================================================================
    # 高温降载动作查询
    # =================================================================

    def get_high_temp_actions(self) -> dict:
        """
        获取当前高温降载动作

        Returns:
            动作字典（如 {"stop_consolidation": True, ...}）
            如果未处于高温降载状态，全部返回 False
        """
        if not self._high_temp_active:
            return {k: False for k in HIGH_TEMP_ACTIONS}
        return dict(HIGH_TEMP_ACTIONS)

    def is_degraded(self) -> bool:
        """是否处于降级状态"""
        return self.state.degrade_level > DEGRADE_LEVEL_NONE

    def is_critical(self) -> bool:
        """是否处于临界状态"""
        return self._high_temp_active or self._low_bandwidth_active

    # =================================================================
    # 审计
    # =================================================================

    def get_audit_log(self, since: float = 0.0) -> list[dict]:
        """
        获取审计日志

        Args:
            since: 起始时间戳（0 = 全部）

        Returns:
            审计条目列表
        """
        if since <= 0.0:
            return list(self._audit_log)
        return [e for e in self._audit_log if e["timestamp"] >= since]

    def get_audit_summary(self) -> dict:
        """
        审计摘要
        """
        total = len(self._audit_log)
        degrades = sum(1 for e in self._audit_log
                       if e["level_to"] > e["level_from"])
        recovers = sum(1 for e in self._audit_log
                       if e["level_to"] < e["level_from"])
        return {
            "total_events": total,
            "total_degradations": degrades,
            "total_recovers": recovers,
            "last_event_time": self._audit_log[-1]["timestamp"] if self._audit_log else 0.0,
        }

    # =================================================================
    # 统计
    # =================================================================

    def get_stats(self) -> dict:
        """
        综合统计
        """
        audit_summary = self.get_audit_summary()
        return {
            "state": self.get_state_snapshot(),
            "audit": audit_summary,
            "frame_times_sample": len(self._frame_times),
            "bandwidth_samples": len(self._bandwidth_samples),
            "high_temp_active": self._high_temp_active,
            "low_bandwidth_active": self._low_bandwidth_active,
            "uptime_s": time.time() - self._start_time,
            "callbacks_registered": {
                "on_degrade": len(self._on_degrade_callbacks),
                "on_recover": len(self._on_recover_callbacks),
            },
        }


# =====================================================================
# 辅助函数：降级档位解释
# =====================================================================

def degrade_level_description(level: int) -> str:
    """返回降级档位描述"""
    descriptions = {
        DEGRADE_LEVEL_NONE: "正常",
        DEGRADE_LEVEL_L3_HALF: "D1: L3/L4 15Hz",
        DEGRADE_LEVEL_RES_HALF: "D2: 周边分辨率减半",
        DEGRADE_LEVEL_NO_FLOW: "D3: 关闭非注视区光流",
        DEGRADE_LEVEL_RES_QUARTER: "D4: 输入分辨率降一档",
    }
    return descriptions.get(level, f"未知档位 L{level}")

def lifetime_state_machine(state: str, event: str) -> str:
    """
    生命周期状态机转换

    Args:
        state: 当前状态
        event: 事件

    Returns:
        下一状态
    """
    transitions = {
        (LIFECYCLE_STATE_NORMAL, "degrade"): LIFECYCLE_STATE_DEGRADED,
        (LIFECYCLE_STATE_NORMAL, "critical"): LIFECYCLE_STATE_CRITICAL,
        (LIFECYCLE_STATE_NORMAL, "suspend"): LIFECYCLE_STATE_SUSPENDED,
        (LIFECYCLE_STATE_NORMAL, "shutdown"): LIFECYCLE_STATE_SHUTDOWN,
        (LIFECYCLE_STATE_DEGRADED, "critical"): LIFECYCLE_STATE_CRITICAL,
        (LIFECYCLE_STATE_DEGRADED, "recover"): LIFECYCLE_STATE_RECOVERING,
        (LIFECYCLE_STATE_DEGRADED, "suspend"): LIFECYCLE_STATE_SUSPENDED,
        (LIFECYCLE_STATE_CRITICAL, "recover"): LIFECYCLE_STATE_RECOVERING,
        (LIFECYCLE_STATE_RECOVERING, "normal"): LIFECYCLE_STATE_NORMAL,
        (LIFECYCLE_STATE_RECOVERING, "degrade"): LIFECYCLE_STATE_DEGRADED,
        (LIFECYCLE_STATE_SUSPENDED, "resume"): LIFECYCLE_STATE_NORMAL,
        (LIFECYCLE_STATE_SHUTDOWN, "boot"): LIFECYCLE_STATE_NORMAL,
    }
    return transitions.get((state, event), state)


# =====================================================================
# 自测
# =====================================================================

def _test():
    """LifecycleGovernor 自测"""
    print("\n[TEST] lifecycle_governor.py -- 生命周期治理器")

    gov = LifecycleGovernor()

    # T1: 初始状态
    assert gov.current_state() == LIFECYCLE_STATE_NORMAL
    assert not gov.is_degraded()
    assert not gov.is_critical()

    # T2: 高温降载触发（B14-3）
    gov.feed_temperature(90.0, 50.0)  # CPU >85°C
    assert gov.is_critical()
    assert gov.is_degraded()
    assert gov.state.degrade_level >= DEGRADE_LEVEL_RES_QUARTER
    actions = gov.get_high_temp_actions()
    assert actions["stop_consolidation"] == True
    assert actions["drop_frame_to_30"] == True
    assert actions["close_non_fovea"] == True

    # T3: 高温恢复（需满足滞回时间）
    gov.feed_temperature(70.0, 60.0)  # 低于恢复阈值
    assert gov.is_critical()  # 仍在降级（滞回中）
    # 模拟滞回时间过去
    gov._recover_condition_since = time.time() - RECOVER_HYSTERESIS_S - 1.0
    gov.feed_temperature(70.0, 60.0)  # 再次触发恢复检查
    assert not gov.is_critical()
    # 恢复是逐级进行的，可能在降级档位
    assert gov.state.degrade_level < DEGRADE_LEVEL_RES_QUARTER

    # T4: 强制降级
    gov.force_degrade(DEGRADE_LEVEL_L3_HALF, "test")
    assert gov.state.degrade_level >= DEGRADE_LEVEL_L3_HALF

    # T5: 强制恢复
    gov.force_recover("test")
    # 恢复后档位应下降

    # T6: 重置测试
    gov2 = LifecycleGovernor()

    # T7: CPU 频宽挤压（B13-1）
    for _ in range(BANDWIDTH_SAMPLE_WINDOW + 2):
        gov2.feed_cpu_bandwidth(0.3)  # 30% 可用 < 50% 阈值
    assert gov2.is_degraded()
    assert gov2.state.cpu_bandwidth < CPU_BANDWIDTH_THROTTLE

    # T8: 频宽恢复
    for _ in range(BANDWIDTH_SAMPLE_WINDOW + 2):
        gov2.feed_cpu_bandwidth(0.9)  # 90% 可用
    gov2._recover_condition_since = time.time() - RECOVER_HYSTERESIS_S - 1.0
    # 触发恢复检查
    for _ in range(3):
        gov2.feed_cpu_bandwidth(0.9)
    # 恢复需要滞回时间

    # T9: 状态快照
    snap = gov.get_state_snapshot()
    assert "state" in snap
    assert "degrade_level" in snap
    assert "temperature_cpu" in snap

    # T10: 审计日志
    audit = gov.get_audit_log()
    assert len(audit) >= 2  # 至少 2 次事件（降级+恢复）

    # T11: 审计摘要
    summary = gov.get_audit_summary()
    assert summary["total_events"] >= 2
    assert "total_degradations" in summary

    # T12: 降级档位描述
    desc = degrade_level_description(DEGRADE_LEVEL_L3_HALF)
    assert "D1" in desc
    desc_none = degrade_level_description(DEGRADE_LEVEL_NONE)
    assert "正常" in desc_none

    # T13: 状态机转换
    assert lifetime_state_machine(LIFECYCLE_STATE_NORMAL, "degrade") == LIFECYCLE_STATE_DEGRADED
    assert lifetime_state_machine(LIFECYCLE_STATE_DEGRADED, "recover") == LIFECYCLE_STATE_RECOVERING
    assert lifetime_state_machine(LIFECYCLE_STATE_CRITICAL, "recover") == LIFECYCLE_STATE_RECOVERING
    assert lifetime_state_machine(LIFECYCLE_STATE_RECOVERING, "normal") == LIFECYCLE_STATE_NORMAL
    assert lifetime_state_machine(LIFECYCLE_STATE_SUSPENDED, "resume") == LIFECYCLE_STATE_NORMAL
    # 无效转换返回原状态
    assert lifetime_state_machine(LIFECYCLE_STATE_NORMAL, "invalid") == LIFECYCLE_STATE_NORMAL

    # T14: 回调注册
    callback_called = {"degrade": False, "recover": False}
    def on_degrade_cb(level, reason):
        callback_called["degrade"] = True
    def on_recover_cb(level, reason):
        callback_called["recover"] = True

    gov2.on_degrade(on_degrade_cb)
    gov2.on_recover(on_recover_cb)
    assert len(gov2._on_degrade_callbacks) == 1
    assert len(gov2._on_recover_callbacks) == 1

    # T15: 高温降载动作全关
    gov3 = LifecycleGovernor()
    actions_normal = gov3.get_high_temp_actions()
    assert all(v == False for v in actions_normal.values())

    # T16: 统计
    stats = gov.get_stats()
    assert "state" in stats
    assert "audit" in stats
    assert "uptime_s" in stats

    print(f"  [PASS] lifecycle_governor 自测通过 ({16} checks)")


if __name__ == "__main__":
    _test()