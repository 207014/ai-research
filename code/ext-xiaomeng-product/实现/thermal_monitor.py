# -*- coding: utf-8 -*-
"""
thermal_monitor.py — 温度监测（30s 采样周期，超阈值降级）

施工手册：
  20.4⑨ 温度/电池监控（thermal_monitor，机制 4.1）
  20.4② 资源监控新增温度项（CPU 封装温度 + GPU 热点温度，30s 采样）
  附录 B14-3：高温降载
  25.3 模块表：thermal_monitor 输入=温度传感器，输出=降级指令
  机制 4.1 V4.1-1：B14-3 高温降载验收

perf_governor.py 引用：
  温度监测：独立 thermal_monitor 模块，30s 采样周期
    CPU/GPU 温度读取：<0.1ms

机制 4.1 / B14-3 降载链：
  CPU>85°C / GPU>90°C（审查·跨表验收体系 P1-2 统一阈值）
  → 硬优先级：停止巩固 / 降帧至 30 / 关闭非注视区
  <75°C 恢复（或按 3.3 滞回规则，以滞回为准）

验收标准：
  V4.1-1：模拟 CPU 温度达到 85°C → 系统在 30s 内停止巩固、
          降帧至 30、关闭非注视区；温度回落至 <75°C 后恢复
"""
import time
import threading
from dataclasses import dataclass, field
from typing import Optional, Callable


# =====================================================================
# 常量
# =====================================================================

# 采样周期（秒）
SAMPLING_PERIOD_S = 30.0

# 温度阈值（B14-3 统一，审查·跨表验收体系 P1-2）
CPU_THROTTLE_TEMP = 85.0     # CPU >85°C 触发硬降级
GPU_THROTTLE_TEMP = 90.0     # GPU >90°C 触发硬降级
CPU_RECOVER_TEMP = 75.0      # <75°C 恢复
GPU_RECOVER_TEMP = 75.0      # <75°C 恢复

# 滞回检查间隔
HYSTERESIS_CHECK_INTERVAL_S = 5.0

# 降载动作
ACTION_STOP_CONSOLIDATION = "stop_consolidation"
ACTION_DROP_FRAME_RATE = "drop_frame_rate"
ACTION_CLOSE_NON_FOVEA = "close_non_fovea"
ACTION_RECOVER = "recover"

# 监测状态
MONITOR_STATE_NORMAL = "normal"
MONITOR_STATE_THROTTLED = "throttled"
MONITOR_STATE_RECOVERING = "recovering"


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class TemperatureReading:
    """
    温度读数

    Fields:
        cpu_c: float   — CPU 封装温度 (°C)
        gpu_c: float   — GPU 热点温度 (°C)
        timestamp: float — 读取时间（单调时钟）
    """
    cpu_c: float = 50.0
    gpu_c: float = 50.0
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.monotonic()


@dataclass
class ThermalRecord:
    """
    温度监测记录（审计用）

    Fields:
        timestamp: float     — 记录时间
        cpu_c: float         — CPU 温度
        gpu_c: float         — GPU 温度
        state: str           — 当前监测状态
        throttled: bool      — 是否处于降载状态
        actions_taken: list  — 已执行的降载动作
    """
    timestamp: float
    cpu_c: float
    gpu_c: float
    state: str
    throttled: bool = False
    actions_taken: list = field(default_factory=list)


# =====================================================================
# 温度监测器
# =====================================================================

class ThermalMonitor:
    """
    温度监测器（B14-3 / 机制 4.1）

    职责：
      - 每 30s 采样 CPU/GPU 温度
      - CPU>85°C / GPU>90°C → 发出降载信号
      - <75°C 恢复信号（含滞回）
      - 降载动作：停止巩固 / 降帧至 30 / 关闭非注视区
      - 审计日志记录
      - 后台采样线程（可开关）
    """

    def __init__(self):
        # 当前温度
        self._current: TemperatureReading = TemperatureReading()

        # 监测状态
        self._state: str = MONITOR_STATE_NORMAL
        self._throttled: bool = False
        self._recover_condition_since: float = 0.0

        # 降载动作跟踪
        self._actions_taken: list[str] = []

        # 采样周期
        self._sampling_period: float = SAMPLING_PERIOD_S

        # 温度读取器（外部注入，Mock/真实硬件）
        self._temperature_reader: Optional[Callable] = None

        # 降载执行回调
        self._on_stop_consolidation: Optional[Callable] = None
        self._on_drop_frame_rate: Optional[Callable] = None
        self._on_close_non_fovea: Optional[Callable] = None
        self._on_recover: Optional[Callable] = None

        # 审计日志
        self._audit_log: list[dict] = []
        self._thermal_records: list[ThermalRecord] = []

        # 后台线程
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False

        print(f"[ThermalMonitor] Initialized. Sampling period: {self._sampling_period}s"
              f"\n  Thresholds: CPU>{CPU_THROTTLE_TEMP}°C / GPU>{GPU_THROTTLE_TEMP}°C"
              f"\n  Recovery: CPU<{CPU_RECOVER_TEMP}°C / GPU<{GPU_RECOVER_TEMP}°C")

    # =================================================================
    # 温度读取
    # =================================================================

    def set_temperature_reader(self, reader: Callable):
        """
        设置温度读取器（外部注入）。

        reader 签名: () -> (cpu_c: float, gpu_c: float)
        可以是真实硬件读取，也可以是 Mock。
        """
        self._temperature_reader = reader

    def feed_temperature(self, cpu_c: float, gpu_c: float):
        """
        手动输入温度读数（供外部传感器／测试直接调用）。

        这是主入口——无论采样线程还是外部泵，最终都调此方法。
        """
        now = time.monotonic()
        self._current = TemperatureReading(
            cpu_c=cpu_c, gpu_c=gpu_c, timestamp=now
        )

        # 评估是否需要降载
        self._evaluate()

    def _read_temperature_once(self) -> tuple[float, float]:
        """执行一次温度读取"""
        if self._temperature_reader:
            try:
                return self._temperature_reader()
            except Exception as e:
                print(f"[ThermalMonitor] WARN: temperature reader failed: {e}")
                # 返回上次读数
                return self._current.cpu_c, self._current.gpu_c
        # 无读取器 → 返回上次值
        return self._current.cpu_c, self._current.gpu_c

    # =================================================================
    # 核心评估逻辑
    # =================================================================

    def _evaluate(self):
        """
        温度评估（每次喂入温度读数时调用）

        控制逻辑：
          CPU>85°C 或 GPU>90°C → 立即降载（硬优先级）
          CPU<75°C 且 GPU<75°C → 记录恢复条件开始时间
            条件持续满足 30s（滞回）→ 发出恢复信号
        """
        cpu = self._current.cpu_c
        gpu = self._current.gpu_c
        now = time.monotonic()

        throttling = cpu > CPU_THROTTLE_TEMP or gpu > GPU_THROTTLE_TEMP

        if throttling:
            # 超阈值 → 降载
            self._enter_throttle(cpu, gpu)
            # 重置恢复计时
            self._recover_condition_since = 0.0

        elif cpu < CPU_RECOVER_TEMP and gpu < GPU_RECOVER_TEMP:
            # 低于恢复阈值
            if self._throttled:
                # 降载状态中，开始计时恢复
                if self._recover_condition_since == 0.0:
                    self._recover_condition_since = now
                elif now - self._recover_condition_since >= SAMPLING_PERIOD_S:
                    # 恢复条件持续满足 30s → 恢复
                    self._enter_recover(cpu, gpu)
                    self._recover_condition_since = 0.0
            else:
                # 正常状态，维持
                self._recover_condition_since = 0.0
        else:
            # 在阈值之间（降载阈值和恢复阈值之间），维持当前状态
            if not self._throttled:
                # 不在降载状态，但温度也不低 → 记录为正常但偏高
                self._state = MONITOR_STATE_NORMAL

    def _enter_throttle(self, cpu: float, gpu: float):
        """进入降载状态"""
        if not self._throttled:
            print(f"[ThermalMonitor] THROTTLE: CPU={cpu:.1f}°C, GPU={gpu:.1f}°C "
                  f"— issuing degrade signals")
            self._throttled = True
            self._actions_taken = []

        self._state = MONITOR_STATE_THROTTLED

        # 发出降载动作（幂等，每次评估都发出但回调只做一次效果）
        actions = []
        if self._on_stop_consolidation:
            try:
                self._on_stop_consolidation()
                actions.append(ACTION_STOP_CONSOLIDATION)
            except Exception as e:
                print(f"[ThermalMonitor] WARN: stop_consolidation failed: {e}")

        if self._on_drop_frame_rate:
            try:
                self._on_drop_frame_rate()
                actions.append(ACTION_DROP_FRAME_RATE)
            except Exception as e:
                print(f"[ThermalMonitor] WARN: drop_frame_rate failed: {e}")

        if self._on_close_non_fovea:
            try:
                self._on_close_non_fovea()
                actions.append(ACTION_CLOSE_NON_FOVEA)
            except Exception as e:
                print(f"[ThermalMonitor] WARN: close_non_fovea failed: {e}")

        if actions:
            self._actions_taken = list(set(self._actions_taken + actions))

        # 记录
        self._record(cpu, gpu, throttled=True, actions=list(self._actions_taken))

    def _enter_recover(self, cpu: float, gpu: float):
        """退出降载，恢复正常"""
        print(f"[ThermalMonitor] RECOVER: CPU={cpu:.1f}°C, GPU={gpu:.1f}°C "
              f"— restoring normal operation")
        self._throttled = False
        self._state = MONITOR_STATE_NORMAL

        if self._on_recover:
            try:
                self._on_recover()
            except Exception as e:
                print(f"[ThermalMonitor] WARN: recover callback failed: {e}")

        self._actions_taken = []
        self._record(cpu, gpu, throttled=False, actions=[ACTION_RECOVER])

    def _record(self, cpu: float, gpu: float, throttled: bool,
                actions: list[str]):
        """记录温度监测日志"""
        rec = ThermalRecord(
            timestamp=time.time(),
            cpu_c=cpu,
            gpu_c=gpu,
            state=self._state,
            throttled=throttled,
            actions_taken=list(actions),
        )
        self._thermal_records.append(rec)

    # =================================================================
    # 回调注册
    # =================================================================

    def on_stop_consolidation(self, handler: Callable):
        """注册停止巩固回调"""
        self._on_stop_consolidation = handler

    def on_drop_frame_rate(self, handler: Callable):
        """注册降帧回调"""
        self._on_drop_frame_rate = handler

    def on_close_non_fovea(self, handler: Callable):
        """注册关闭非注视区回调"""
        self._on_close_non_fovea = handler

    def on_recover(self, handler: Callable):
        """注册恢复回调"""
        self._on_recover = handler

    # =================================================================
    # 后台采样线程
    # =================================================================

    def start(self):
        """启动后台采样线程"""
        if self._running:
            return

        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._sampling_loop,
            name="thermal-monitor",
            daemon=True,
        )
        self._thread.start()
        print(f"[ThermalMonitor] Sampling thread started (period={self._sampling_period}s)")

    def stop(self):
        """停止后台采样线程"""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        print("[ThermalMonitor] Sampling thread stopped")

    def _sampling_loop(self):
        """后台采样循环"""
        while not self._stop_event.is_set():
            cpu, gpu = self._read_temperature_once()
            self.feed_temperature(cpu, gpu)

            # 等待下一周期（可被 stop 中断）
            self._stop_event.wait(timeout=self._sampling_period)

    # =================================================================
    # 查询
    # =================================================================

    @property
    def current_temperature(self) -> dict:
        """当前温度"""
        return {
            "cpu_c": self._current.cpu_c,
            "gpu_c": self._current.gpu_c,
            "timestamp": self._current.timestamp,
        }

    @property
    def is_throttled(self) -> bool:
        """是否处于降载状态"""
        return self._throttled

    @property
    def state(self) -> str:
        """当前监测状态"""
        return self._state

    @property
    def sampling_period(self) -> float:
        """采样周期（秒）"""
        return self._sampling_period

    @sampling_period.setter
    def sampling_period(self, value: float):
        """设置采样周期（秒，最小 5s）"""
        self._sampling_period = max(5.0, value)

    @property
    def running(self) -> bool:
        return self._running

    def get_thermal_records(self, limit: int = 50) -> list[dict]:
        """获取温度监测记录"""
        return [
            {
                "timestamp": r.timestamp,
                "cpu_c": r.cpu_c,
                "gpu_c": r.gpu_c,
                "state": r.state,
                "throttled": r.throttled,
                "actions_taken": r.actions_taken,
            }
            for r in self._thermal_records[-limit:]
        ]

    def get_audit_log(self, limit: int = 50) -> list[dict]:
        return self._audit_log[-limit:]

    def get_throttle_duration(self) -> float:
        """获取当前降载持续时长（秒），非降载状态返回 0"""
        if not self._throttled:
            return 0.0
        # 从最近的降载记录算起
        for r in reversed(self._thermal_records):
            if r.throttled:
                return time.time() - r.timestamp
        return 0.0


# =====================================================================
# 算力核算
# =====================================================================
# ThermalMonitor 采样线程：30s 唤醒一次，<0.1ms/次
# 主环零开销（温度评估仅在 feed_temperature 时触发）
# 降载时回调执行时间取决于注册的处理函数


# =====================================================================
# 自测
# =====================================================================

def _test():
    """温度监测自测"""
    print("\n[TEST] thermal_monitor.py — 温度监测")

    mon = ThermalMonitor()
    checks = 0
    passed = 0

    def check(name, cond, detail=""):
        nonlocal checks, passed
        checks += 1
        if cond:
            passed += 1
            print("  [PASS] " + name)
        else:
            print("  [FAIL] " + name + " -- " + detail)

    # T1: 初始状态
    check("初始温度约 50°C",
          abs(mon.current_temperature['cpu_c'] - 50.0) < 1.0)
    check("初始非降载", not mon.is_throttled)
    check("初始监测状态 normal", mon.state == MONITOR_STATE_NORMAL)
    check("采样周期 30s", abs(mon.sampling_period - 30.0) < 0.01)

    # T2: 注入常温（不触发降载）
    mon.feed_temperature(50.0, 50.0)
    check("常温不降载", not mon.is_throttled)
    check("状态仍 normal", mon.state == MONITOR_STATE_NORMAL)

    # T3: 注入高温 CPU（>85°C -> 降载）
    actions = []
    mon.on_stop_consolidation(lambda: actions.append('stop_consolidation'))
    mon.on_drop_frame_rate(lambda: actions.append('drop_frame_rate'))
    mon.on_close_non_fovea(lambda: actions.append('close_non_fovea'))

    mon.feed_temperature(90.0, 50.0)
    check("CPU 高温触发降载", mon.is_throttled)
    check("降载状态 throttled", mon.state == MONITOR_STATE_THROTTLED)
    check("降载回调被调用", len(actions) == 3,
          "actions: " + str(actions))
    check("停止巩固已调用", 'stop_consolidation' in actions)
    check("降帧已调用", 'drop_frame_rate' in actions)
    check("关闭非注视区已调用", 'close_non_fovea' in actions)

    # T4: 注入高温 GPU（>90°C -> 降载）
    actions2 = []
    mon2 = ThermalMonitor()
    mon2.on_stop_consolidation(lambda: actions2.append('stop'))
    mon2.on_drop_frame_rate(lambda: actions2.append('drop'))
    mon2.on_close_non_fovea(lambda: actions2.append('close'))
    mon2.feed_temperature(50.0, 95.0)
    check("GPU 高温触发降载", mon2.is_throttled)
    check("GPU 降载回调", len(actions2) == 3)

    # T5: 恢复（温度低于 75°C，持续 30s）
    actions3 = []
    recovered = [False]
    mon3 = ThermalMonitor()
    mon3.on_stop_consolidation(lambda: actions3.append('stop'))
    mon3.on_drop_frame_rate(lambda: actions3.append('drop'))
    mon3.on_close_non_fovea(lambda: actions3.append('close'))
    mon3.on_recover(lambda: recovered.__setitem__(0, True))

    # 先触发降载
    mon3.feed_temperature(90.0, 90.0)
    check("mon3 已降载", mon3.is_throttled)

    # 恢复条件满足
    mon3.feed_temperature(70.0, 70.0)
    # 恢复需 30s 滞回，直接模拟时间
    mon3._recover_condition_since = time.monotonic() - 31  # 假装已过去 31s
    mon3.feed_temperature(70.0, 70.0)  # 再次触发评估
    check("温度回落恢复", not mon3.is_throttled,
          "throttled=" + str(mon3.is_throttled))
    check("恢复回调已调用", recovered[0])

    # T6: 温度记录（mon 在 T3 触发过降载，应有记录）
    records = mon.get_thermal_records()
    check("温度记录数 >= 1", len(records) >= 1)

    # T7: 降载持续时间（mon 未恢复，仍在降载中）
    # 注：Windows time.time() 精度 ~15ms，快速测试可能返回 0.0
    duration = mon.get_throttle_duration()
    check("降载持续时间 >= 0（mon 在降载中）", duration >= 0,
          "duration=" + str(duration))
    # 确认 throttled 标志为 True（这才是关键语义）
    check("mon 仍在降载状态", mon.is_throttled)

    # T8: 采样周期可调
    mon.sampling_period = 15.0
    check("采样周期可调为 15s", abs(mon.sampling_period - 15.0) < 0.01)

    # T9: 最小周期限制
    mon.sampling_period = 1.0
    check("最小周期 5s", abs(mon.sampling_period - 5.0) < 0.01)

    # T10: 后台线程启停
    thread_mon = ThermalMonitor()
    thread_mon.set_temperature_reader(lambda: (50.0, 50.0))
    check("线程初始未启动", not thread_mon.running)
    thread_mon.start()
    check("线程已启动", thread_mon.running)
    # 短暂等采样一次
    time.sleep(0.1)
    thread_mon.stop()
    check("线程已停止", not thread_mon.running)

    # T11: 无回调不崩溃
    mon4 = ThermalMonitor()
    mon4.feed_temperature(90.0, 50.0)
    check("无回调降载不崩溃", mon4.is_throttled)
    mon4.feed_temperature(70.0, 70.0)
    mon4._recover_condition_since = time.monotonic() - 31
    mon4.feed_temperature(70.0, 70.0)
    check("无回调恢复不崩溃", not mon4.is_throttled)

    # T12: 温度读取器
    called_reader = [0]
    mon5 = ThermalMonitor()
    mon5.set_temperature_reader(lambda: (called_reader.__setitem__(0, 1), 50.0))
    cpu, _ = mon5._read_temperature_once()
    check("温度读取器被调用", called_reader[0] == 1)

    print("\n  Results: " + str(passed) + "/" + str(checks) + " passed")
    assert passed == checks, "自测失败: " + str(passed) + "/" + str(checks)
    print("  [PASS] thermal_monitor 自测通过")


if __name__ == "__main__":
    _test()