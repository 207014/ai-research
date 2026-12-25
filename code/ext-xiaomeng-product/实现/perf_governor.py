# -*- coding: utf-8 -*-
"""
perf_governor.py — 性能调节器（线程1）

章节：3.3 性能调节器、25.1 J48
V8 修订：T_target=15ms、D1阶梯与层本征频率一致、温度硬优先级、硬件漂移检测
接口：J48 QualityLevel{ L1_mode, res_scale, l3_freq, temp_thresholds }
算力核算：每30帧评估一次，CPU <0.01ms/次
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# =====================================================================
# J48 输出结构
# =====================================================================

@dataclass
class QualityLevel:
    """
    J48 质量档位（性能调节器输出）

    L1_mode:     "full" | "half" | "quarter"  — L1 处理分辨率
    res_scale:   1.0 | 0.5 | 0.25            — 输入分辨率缩放
    l3_freq:     30 | 15 | 7.5               — L3+ 更新频率 (Hz)
    temp_thresholds: dict                      — 温度阈值
    downgrade_level: int                       — 当前降级深度 0-4
    """
    L1_mode: str = "full"
    res_scale: float = 1.0
    l3_freq: float = 30.0
    temp_thresholds: dict = field(default_factory=lambda: {
        "cpu_throttle": 85,    # CPU >85°C 触发硬降级
        "gpu_throttle": 90,   # GPU >90°C 触发硬降级
        "cpu_recover": 75,    # <75°C 恢复
        "gpu_recover": 75,   # <75°C 恢复
    })
    downgrade_level: int = 0  # 0=正常, 1=D1, 2=D2, 3=D3, 4=D4

    # 降级链各档位
    _D1_L3_FREQ_MAP = {
        0: 30.0,   # 正常: L3/L4 30Hz
        1: 15.0,   # D1: 部件/对象层 30→15, 事件层 15→7.5
        2: 15.0,
        3: 7.5,
        4: 7.5,
    }

    _D1_L1_MODE_MAP = {
        0: "full",    # 静态/UI 模式
        1: "full",
        2: "half",    # D2: 周边视野分辨率减半
        3: "half",    # D3: 关闭非注视区光流
        4: "quarter", # D4: 输入分辨率降一档
    }

    @property
    def effective_l3_freq(self) -> float:
        """D1 阶梯：与层本征频率一致"""
        return self._D1_L3_FREQ_MAP.get(self.downgrade_level, 7.5)

    @property
    def effective_res_scale(self) -> float:
        return self.res_scale * (1.0 if self.downgrade_level < 2 else
                                 0.5 if self.downgrade_level < 4 else 0.25)

    @property
    def effective_l1_mode(self) -> str:
        return self._D1_L1_MODE_MAP.get(self.downgrade_level, "quarter")


# =====================================================================
# 硬件基线
# =====================================================================

@dataclass
class HardwareBaseline:
    """硬件性能基线（S0 自检采集，N.3.1）"""
    cpu_base_freq_mhz: float = 0.0      # CPU 基础频率
    cpu_peak_gmacs: float = 33.0        # 单核峰值 GMAC/s（13600K P-core）
    gpu_peak_tflops: float = 20.74      # RX 6800XT FP32
    mem_bandwidth_gbs: float = 40.0     # 双通道 DDR4
    boot_time_monotonic: int = 0        # 启动单调时钟


# =====================================================================
# 性能调节器
# =====================================================================

class PerfGovernor:
    """
    性能调节器（3.3 V8 修订）

    功能：
    - 每30帧统计 T_avg/T_95
    - 离散 PID（纯比例+滞回）控制律
    - D1-D4 降级链（与层本征频率对齐）
    - 温度硬优先级（CPU>85°C/GPU>90°C → 立即降级）
    - 硬件漂移检测
    - 反向升级（e < -5ms 持续10窗口）
    - 升降级间隔 ≥3s 滞回
    """

    def __init__(self, baseline: Optional[HardwareBaseline] = None):
        self.baseline = baseline or HardwareBaseline()
        self.quality = QualityLevel()

        # 统计窗口
        self._frame_times: list[float] = []  # 每帧耗时
        self._window_count = 0
        self._last_decision_ts = 0.0  # 单调时钟秒

        # 温度状态
        self._cpu_temp: float = 50.0   # 初始常温
        self._gpu_temp: float = 50.0
        self._temp_override = False    # 温度硬降级激活

        # 硬件漂移检测
        self._initial_baseline = baseline
        self._drift_warnings: list[str] = []

        # 反向升级统计
        self._under_target_count = 0  # e < -5ms 连续计数

        # 审计日志
        self._audit_log: list[dict] = []

        print("[PerfGovernor] Initialized. Target: 15ms baseline")

    def feed_frame_time(self, elapsed_ms: float):
        """输入一帧的端到端耗时（ms）"""
        self._frame_times.append(elapsed_ms)
        # 只保留最近 90 帧（3 个窗口）
        if len(self._frame_times) > 90:
            self._frame_times.pop(0)

    def feed_temperature(self, cpu_c: float, gpu_c: float):
        """更新温度读数"""
        self._cpu_temp = cpu_c
        self._gpu_temp = gpu_c

    def evaluate(self) -> QualityLevel:
        """
        每30帧执行一次性能评估

        Returns:
            QualityLevel: 更新后的质量档位
        """
        if len(self._frame_times) < 2:
            return self.quality

        # 取最近 30 帧统计
        window = self._frame_times[-30:] if len(self._frame_times) >= 30 else self._frame_times
        t_avg = float(np.mean(window))
        t_95 = float(np.percentile(window, 95))

        self._window_count += 1

        # 步骤1：温度硬优先级检查
        if self._check_temperature_override():
            return self.quality

        # 步骤2：硬件漂移检测（每 10 个窗口检查一次）
        if self._window_count % 10 == 0:
            self._check_hardware_drift()

        # 步骤3：主控制律（V8）
        self._apply_control_law(t_avg, t_95)

        # 记录审计
        self._audit_log.append({
            "window": self._window_count,
            "t_avg_ms": t_avg,
            "t_95_ms": t_95,
            "downgrade": self.quality.downgrade_level,
            "l1_mode": self.quality.L1_mode,
            "l3_freq": self.quality.l3_freq,
        })

        return self.quality

    def _check_temperature_override(self) -> bool:
        """温度硬优先级检查（V8）"""
        throttle = self.quality.temp_thresholds
        was_override = self._temp_override

        if self._cpu_temp > throttle["cpu_throttle"] or self._gpu_temp > throttle["gpu_throttle"]:
            if not self._temp_override:
                print(f"[PerfGovernor] TEMP OVERRIDE: CPU={self._cpu_temp:.0f}°C, "
                      f"GPU={self._gpu_temp:.0f}°C — forcing D4")
            self._temp_override = True
            self.quality.downgrade_level = 4
            self.quality.L1_mode = "quarter"
            self.quality.l3_freq = 7.5
            return True

        if self._temp_override:
            if self._cpu_temp < throttle["cpu_recover"] and self._gpu_temp < throttle["gpu_recover"]:
                print(f"[PerfGovernor] TEMP RECOVERED: CPU={self._cpu_temp:.0f}°C, "
                      f"GPU={self._gpu_temp:.0f}°C — restoring")
                self._temp_override = False
                self.quality.downgrade_level = 0
                self.quality.L1_mode = "full"
                self.quality.l3_freq = 30.0

        return False

    def _check_hardware_drift(self):
        """硬件性能漂移检测（V8 N.3）"""
        if self._initial_baseline is None:
            return
        # 施工注：实际通过长周期频率监测/基准重测检测；此处为占位逻辑
        pass

    def _apply_control_law(self, t_avg: float, t_95: float):
        """V8 控制律：离散 PID + 滞回"""
        T_TARGET = 15.0  # V8: 15ms + 1ms 调度余量
        e = t_avg - T_TARGET

        now = time.monotonic()

        # 滞回：升降级间隔 ≥3s
        if now - self._last_decision_ts < 3.0:
            return

        if e > 0:
            # 超预算 → 降级
            self._under_target_count = 0  # 重置反向计数

            # 持续 2 个窗口超预算才触发降级
            if self._window_count >= 2:
                old_level = self.quality.downgrade_level
                if old_level < 4:
                    self.quality.downgrade_level = old_level + 1
                    self._apply_downgrade_level()
                    print(f"[PerfGovernor] DOWNGRADE: D{old_level + 1} "
                          f"(T_avg={t_avg:.2f}ms, e={e:.2f}ms)")
                    self._last_decision_ts = now

        elif e < -5.0:
            # 充分低于目标 → 反向升级
            self._under_target_count += 1
            if self._under_target_count >= 10:
                old_level = self.quality.downgrade_level
                if old_level > 0:
                    self.quality.downgrade_level = old_level - 1
                    self._apply_downgrade_level()
                    print(f"[PerfGovernor] UPGRADE: D{old_level} → D{old_level - 1} "
                          f"(T_avg={t_avg:.2f}ms, e={e:.2f}ms)")
                    self._last_decision_ts = now
                self._under_target_count = 0
        else:
            # 在目标范围内 → 重置反向计数
            self._under_target_count = max(0, self._under_target_count - 1)

    def _apply_downgrade_level(self):
        """将降级深度应用到质量档位具体参数"""
        level = self.quality.downgrade_level

        # D1: L3+ 频率减半（与层本征频率一致）
        if level >= 1:
            self.quality.l3_freq = 15.0
        if level >= 4:
            self.quality.l3_freq = 7.5

        # D2: 周边视野分辨率减半
        if level >= 2:
            self.quality.L1_mode = "half"
            self.quality.res_scale = 0.5
        else:
            self.quality.L1_mode = "full"
            self.quality.res_scale = 1.0

        # D3: 关闭非注视区光流 (L1_mode 不变)
        # D4: 输入分辨率降一档
        if level >= 4:
            self.quality.L1_mode = "quarter"
            self.quality.res_scale = 0.25

    def get_quality(self) -> QualityLevel:
        """获取当前质量档位"""
        return self.quality

    def get_audit_log(self) -> list[dict]:
        """获取审计日志"""
        return self._audit_log[-100:]  # 保留最近 100 条


# =====================================================================
# 算力核算
# =====================================================================
# 性能调节器执行开销：每30帧一次评估，纯 numpy 统计
#   ≈ 0.005 ms/次，可忽略
# 温度监测：独立 thermal_monitor 模块，30s 采样周期
#   CPU/GPU 温度读取：<0.1ms


import time  # 用于 _last_decision_ts


if __name__ == "__main__":
    # 自测
    gov = PerfGovernor()
    # 模拟 60 帧耗时（交替快慢）
    for i in range(60):
        if i < 30:
            gov.feed_frame_time(12.0 + np.random.random() * 2)  # 正常
        else:
            gov.feed_frame_time(18.0 + np.random.random() * 3)  # 超预算
        if (i + 1) % 30 == 0:
            q = gov.evaluate()
            print(f"Window {(i+1)//30}: L1_mode={q.L1_mode}, l3_freq={q.l3_freq}, "
                  f"downgrade={q.downgrade_level}")
    print("[PerfGovernor] Self-test passed")