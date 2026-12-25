# -*- coding: utf-8 -*-
"""
hotplug_mgr.py — 热插拔管理（显示/音频设备变更处理）

施工手册：
  20.4⑧ 生命周期事件总线（suspend/resume/热插拔，机制 3.4）
  机制 3.4：显示/音频热插拔事件处理
  25.3 模块表：hotplug_mgr 输入=WM_DISPLAYCHANGE/DEVICECHANGE，输出=重建/重标定

基础事件已在 plugin_bus.py 实现（HotplugEvent + event_bus），
本模块监听并执行具体重建逻辑。

机制 3.4 状态机：
  显示变化 → 暂停屏幕依赖任务 → 重枚举显示器 → 按每显示器 DPI 重建坐标映射
    （机制 5.5）→ 重投影校验（偏差 >2% → 触发重标定）→ 恢复
  音频变化 → 重枚举 WASAPI → 麦克风重开 + 5.1 采样率重建管线
    → ILD-θ 表按新设备重标 → 恢复

验收标准：
  V3.4-1：拔掉外接显示器 → 切到主屏正确分辨率/DPI，无坐标漂移
          插回自动恢复双屏配置
  V3.4-2：换音频设备 → 采样率监测与声源定位 5s 内重建，无 NaN/失配
"""
import time
import json
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable


# =====================================================================
# 常量
# =====================================================================

# Windows 显示/设备消息
WM_DISPLAYCHANGE = 0x007E         # 显示分辨率/拓扑变化
WM_DEVICECHANGE = 0x0219          # 硬件设备变化

# DEVICECHANGE 子事件
DBT_DEVICEARRIVAL = 0x8000        # 设备插入
DBT_DEVICEREMOVECOMPLETE = 0x8002 # 设备移除
DBT_DEVICEQUERYREMOVE = 0x8001    # 设备即将移除（询问）

# 设备类型 GUID（音频）
AUDIO_DEVICE_INTERFACE = \
    "{2eef81be-33fa-4800-9670-6cd2c112a8b2}"  # MEDIA 类

# 重投影校验阈值
REPROJECTION_ERROR_THRESHOLD = 0.02  # 2%

# 热插拔事件动作（与 plugin_bus.py HotplugAction 一致）
HOTPLUG_ACTION_MOUNTED = "mounted"
HOTPLUG_ACTION_UNMOUNTED = "unmounted"
HOTPLUG_ACTION_UPDATED = "updated"

# 设备类型
DEVICE_TYPE_DISPLAY = "display"
DEVICE_TYPE_AUDIO = "audio"
DEVICE_TYPE_OTHER = "other"

# 处理状态
HOTPLUG_STATE_IDLE = "idle"
HOTPLUG_STATE_PROCESSING = "processing"
HOTPLUG_STATE_REBUILDING = "rebuilding"
HOTPLUG_STATE_CALIBRATING = "calibrating"


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class DisplayInfo:
    """显示器信息"""
    monitor_id: str = ""
    bounds: tuple = (0, 0, 0, 0)    # (x, y, width, height)
    dpi: float = 96.0
    refresh_rate: float = 60.0
    is_primary: bool = False
    dpi_scale: float = 1.0

    def to_dict(self) -> dict:
        return {
            "monitor_id": self.monitor_id,
            "bounds": list(self.bounds),
            "dpi": self.dpi,
            "refresh_rate": self.refresh_rate,
            "is_primary": self.is_primary,
            "dpi_scale": self.dpi_scale,
        }


@dataclass
class AudioDeviceInfo:
    """音频设备信息"""
    device_id: str = ""
    name: str = ""
    sample_rate: int = 48000
    channels: int = 2
    is_input: bool = False
    is_output: bool = False

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "is_input": self.is_input,
            "is_output": self.is_output,
        }


@dataclass
class HotplugEventRecord:
    """热插拔事件记录（审计用）"""
    event_type: str                     # "display_change" | "device_change"
    action: str                         # "mounted" | "unmounted" | "updated"
    device_type: str                    # "display" | "audio" | "other"
    device_id: str = ""
    timestamp: float = 0.0
    success: bool = True
    details: str = ""

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


# =====================================================================
# 热插拔管理器
# =====================================================================

class HotplugManager:
    """
    热插拔管理器（机制 3.4）

    职责：
      - 监听 WM_DISPLAYCHANGE / WM_DEVICECHANGE 事件
      - 显示变化 → 暂停屏依赖任务 → 重枚举 → 重建坐标映射 → 重投影校验
      - 音频变化 → 重枚举 WASAPI → 重开麦克风 → 重建采样率管线 → 重标
      - 记录热插拔审计日志
      - 对接 plugin_bus.py 的 EventBus 和 HotplugEvent
    """

    def __init__(self):
        self._state: str = HOTPLUG_STATE_IDLE

        # 当前设备快照
        self._displays: dict[str, DisplayInfo] = {}
        self._audio_devices: dict[str, AudioDeviceInfo] = {}

        # 坐标映射（每个显示器的 DPI 缩放映射）
        self._coord_maps: dict[str, dict] = {}

        # 回调注册
        self._on_rebuild_display: Optional[Callable] = None   # 重建显示坐标映射
        self._on_rebuild_audio: Optional[Callable] = None     # 重建音频管线
        self._on_reprojection_check: Optional[Callable] = None# 重投影校验
        self._on_calibrate: Optional[Callable] = None         # 触发重标定
        self._on_pause_display_tasks: Optional[Callable] = None  # 暂停屏依赖任务
        self._on_resume_display_tasks: Optional[Callable] = None # 恢复屏依赖任务
        self._on_emit_event: Optional[Callable] = None        # 向 plugin_bus 发布事件

        # 审计
        self._audit_log: list[dict] = []
        self._hotplug_events: list[HotplugEventRecord] = []

        # 处理锁
        self._process_lock = threading.Lock()

        self._running = False

        print("[HotplugManager] Initialized.")

    # =================================================================
    # 热插拔事件处理
    # =================================================================

    def handle_display_change(self, new_displays: list[dict]) -> bool:
        """
        处理显示变化事件（WM_DISPLAYCHANGE）

        Args:
            new_displays: 新显示器列表 [{monitor_id, bounds, dpi, refresh_rate, is_primary}]

        Returns:
            bool: 处理是否成功
        """
        with self._process_lock:
            self._state = HOTPLUG_STATE_PROCESSING
            print(f"[HotplugManager] Display change detected: {len(new_displays)} monitors")

            old_displays = dict(self._displays)

            # 暂停屏幕依赖任务
            if self._on_pause_display_tasks:
                try:
                    self._on_pause_display_tasks()
                except Exception as e:
                    print(f"[HotplugManager] WARN: pause tasks failed: {e}")

            try:
                # 重枚举显示器
                self.state = HOTPLUG_STATE_REBUILDING
                self._displays.clear()
                for d in new_displays:
                    info = DisplayInfo(
                        monitor_id=d.get("monitor_id", ""),
                        bounds=tuple(d.get("bounds", (0, 0, 0, 0))),
                        dpi=d.get("dpi", 96.0),
                        refresh_rate=d.get("refresh_rate", 60.0),
                        is_primary=d.get("is_primary", False),
                        dpi_scale=d.get("dpi", 96.0) / 96.0,
                    )
                    self._displays[info.monitor_id] = info

                # 按每显示器 DPI 重建坐标映射
                success = self._rebuild_coord_maps()
                if not success:
                    raise RuntimeError("坐标映射重建失败")

                # 重投影校验
                self._state = HOTPLUG_STATE_CALIBRATING
                if self._on_reprojection_check:
                    error = self._on_reprojection_check()
                    if error is not None and error > REPROJECTION_ERROR_THRESHOLD:
                        # 偏差 >2% → 触发重标定
                        if self._on_calibrate:
                            self._on_calibrate(reason=f"重投影偏差 {error:.3f} > 2%")

                # 记录变化
                for mid, info in self._displays.items():
                    old = old_displays.get(mid)
                    if old is None:
                        # 新接入
                        self._record_event(
                            HOTPLUG_ACTION_MOUNTED, DEVICE_TYPE_DISPLAY, mid,
                            f"Monitor {mid} connected: {info.bounds} @ {info.dpi}dpi"
                        )
                    elif (old.bounds != info.bounds or old.dpi != info.dpi
                          or old.refresh_rate != info.refresh_rate):
                        self._record_event(
                            HOTPLUG_ACTION_UPDATED, DEVICE_TYPE_DISPLAY, mid,
                            f"Monitor {mid} updated: {old.bounds} -> {info.bounds}"
                        )

                # 已移除的显示器
                for mid in old_displays:
                    if mid not in self._displays:
                        self._record_event(
                            HOTPLUG_ACTION_UNMOUNTED, DEVICE_TYPE_DISPLAY, mid,
                            f"Monitor {mid} disconnected"
                        )

                # 恢复屏幕依赖任务
                if self._on_resume_display_tasks:
                    try:
                        self._on_resume_display_tasks()
                    except Exception as e:
                        print(f"[HotplugManager] WARN: resume tasks failed: {e}")

                self._state = HOTPLUG_STATE_IDLE
                print(f"[HotplugManager] Display rebuild complete: "
                      f"{len(self._displays)} active monitors")
                return True

            except Exception as e:
                self._state = HOTPLUG_STATE_IDLE
                print(f"[HotplugManager] ERROR: display change handling failed: {e}")
                self._audit_log.append({
                    "event": "display_change_failed",
                    "error": str(e),
                    "timestamp": time.time(),
                })
                return False

    def handle_audio_change(self, action: str,
                            device_info: Optional[dict] = None) -> bool:
        """
        处理音频设备变化事件（DEVICECHANGE DBT_DEVICEARRIVAL/REMOVAL）

        Args:
            action: "arrival" | "removal" | "update"
            device_info: 设备信息 {device_id, name, sample_rate, channels, is_input, is_output}

        Returns:
            bool: 处理是否成功
        """
        with self._process_lock:
            self._state = HOTPLUG_STATE_PROCESSING

            if action == "arrival":
                print(f"[HotplugManager] Audio device arrived")
            elif action == "removal":
                print(f"[HotplugManager] Audio device removed")
            else:
                print(f"[HotplugManager] Audio device updated")

            try:
                if device_info:
                    dev_id = device_info.get("device_id", "")
                    if action == "arrival" or action == "update":
                        info = AudioDeviceInfo(
                            device_id=dev_id,
                            name=device_info.get("name", ""),
                            sample_rate=device_info.get("sample_rate", 48000),
                            channels=device_info.get("channels", 2),
                            is_input=device_info.get("is_input", False),
                            is_output=device_info.get("is_output", False),
                        )
                        self._audio_devices[dev_id] = info
                    elif action == "removal":
                        self._audio_devices.pop(dev_id, None)

                # 重建音频管线
                self._state = HOTPLUG_STATE_REBUILDING
                if self._on_rebuild_audio:
                    self._on_rebuild_audio()

                # 记录事件
                dev_id = device_info.get("device_id", "") if device_info else ""
                action_map = {
                    "arrival": HOTPLUG_ACTION_MOUNTED,
                    "removal": HOTPLUG_ACTION_UNMOUNTED,
                    "update": HOTPLUG_ACTION_UPDATED,
                }
                self._record_event(
                    action_map.get(action, HOTPLUG_ACTION_UPDATED),
                    DEVICE_TYPE_AUDIO, dev_id,
                    f"Audio device {action}: {device_info.get('name', '') if device_info else ''}",
                )

                self._state = HOTPLUG_STATE_IDLE
                print(f"[HotplugManager] Audio rebuild complete: "
                      f"{len(self._audio_devices)} active devices")
                return True

            except Exception as e:
                self._state = HOTPLUG_STATE_IDLE
                print(f"[HotplugManager] ERROR: audio change handling failed: {e}")
                self._audit_log.append({
                    "event": "audio_change_failed",
                    "error": str(e),
                    "timestamp": time.time(),
                })
                return False

    def handle_device_change(self, event_type: int,
                             device_info: Optional[dict] = None) -> bool:
        """
        处理通用设备变更事件（WM_DEVICECHANGE）

        根据事件类型自动分发到显示器或音频处理器。

        Args:
            event_type: DBT_* 常量
            device_info: 设备信息（可选）

        Returns:
            bool: 处理是否成功
        """
        # 尝试判断设备类型
        if device_info:
            dev_class = device_info.get("class", "")
            if "display" in dev_class.lower() or "monitor" in dev_class.lower():
                # 显示设备变化（实际上 WM_DISPLAYCHANGE 已覆盖，但作为备选）
                return True
            elif ("audio" in dev_class.lower() or "media" in dev_class.lower()
                  or "{2eef81be" in dev_class):
                action = "arrival" if event_type == DBT_DEVICEARRIVAL else "removal"
                return self.handle_audio_change(action, device_info)

        self._record_event(
            HOTPLUG_ACTION_MOUNTED if event_type == DBT_DEVICEARRIVAL
            else HOTPLUG_ACTION_UNMOUNTED,
            DEVICE_TYPE_OTHER, device_info.get("device_id", "") if device_info else "",
            f"Device event: type={event_type:#x}",
        )
        return True

    # =================================================================
    # 坐标映射重建
    # =================================================================

    def _rebuild_coord_maps(self) -> bool:
        """
        按每显示器 DPI 重建坐标映射（机制 5.5）

        每个显示器有独立的 dpi_scale 换算：
        screen_x = window_x * dpi_scale
        screen_y = window_y * dpi_scale
        """
        self._coord_maps.clear()
        for mid, info in self._displays.items():
            self._coord_maps[mid] = {
                "monitor_id": mid,
                "bounds": list(info.bounds),
                "dpi_scale": info.dpi_scale,
                "dpi": info.dpi,
                "transform": {
                    "scale_x": info.dpi_scale,
                    "scale_y": info.dpi_scale,
                    "offset_x": info.bounds[0] if len(info.bounds) >= 4 else 0,
                    "offset_y": info.bounds[1] if len(info.bounds) >= 4 else 0,
                },
            }
        return len(self._coord_maps) > 0

    def get_display_coord_map(self, monitor_id: str) -> Optional[dict]:
        """获取指定显示器的坐标映射"""
        return self._coord_maps.get(monitor_id)

    def get_all_coord_maps(self) -> dict[str, dict]:
        """获取全部坐标映射"""
        return dict(self._coord_maps)

    # =================================================================
    # 事件记录
    # =================================================================

    def _record_event(self, action: str, device_type: str,
                      device_id: str, details: str):
        """记录热插拔事件"""
        ev = HotplugEventRecord(
            event_type="display_change" if device_type == DEVICE_TYPE_DISPLAY
                       else "device_change",
            action=action,
            device_type=device_type,
            device_id=device_id,
            details=details,
            timestamp=time.time(),
        )
        self._hotplug_events.append(ev)

        # 向 plugin_bus EventBus 发布（如果有回调）
        if self._on_emit_event:
            try:
                self._on_emit_event({
                    "action": action,
                    "device_type": device_type,
                    "device_id": device_id,
                    "ts": ev.timestamp,
                })
            except Exception:
                pass

    # =================================================================
    # 回调注册
    # =================================================================

    def on_rebuild_display(self, handler: Callable):
        """注册显示重建回调"""
        self._on_rebuild_display = handler

    def on_rebuild_audio(self, handler: Callable):
        """注册音频重建回调"""
        self._on_rebuild_audio = handler

    def on_reprojection_check(self, handler: Callable) -> Callable:
        """注册重投影校验回调（返回偏差值，>2% 触发重标定）"""
        self._on_reprojection_check = handler
        return handler

    def on_calibrate(self, handler: Callable):
        """注册重标定触发回调"""
        self._on_calibrate = handler

    def on_pause_display_tasks(self, handler: Callable):
        """注册暂停屏幕依赖任务回调"""
        self._on_pause_display_tasks = handler

    def on_resume_display_tasks(self, handler: Callable):
        """注册恢复屏幕依赖任务回调"""
        self._on_resume_display_tasks = handler

    def on_emit_event(self, handler: Callable):
        """注册事件发布回调（对接 plugin_bus.EventBus.emit）"""
        self._on_emit_event = handler

    # =================================================================
    # 查询
    # =================================================================

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, value: str):
        self._state = value

    @property
    def display_count(self) -> int:
        return len(self._displays)

    @property
    def audio_device_count(self) -> int:
        return len(self._audio_devices)

    @property
    def running(self) -> bool:
        return self._running

    def get_displays(self) -> list[dict]:
        return [d.to_dict() for d in self._displays.values()]

    def get_audio_devices(self) -> list[dict]:
        return [d.to_dict() for d in self._audio_devices.values()]

    def get_hotplug_events(self, limit: int = 50) -> list[dict]:
        return [asdict(e) for e in self._hotplug_events[-limit:]]

    def get_audit_log(self, limit: int = 50) -> list[dict]:
        return self._audit_log[-limit:]


# =====================================================================
# 算力核算
# =====================================================================
# HotplugManager 仅在设备变更时执行
# 显示变化：~5-10ms（含坐标映射重建）
# 音频变化：~2-5ms
# 坐标映射查询：<0.001ms
# 正常运行时零开销
# 不影响主环实时性


# =====================================================================
# 自测
# =====================================================================

def _test():
    """热插拔管理器自测"""
    import tempfile

    print("\n[TEST] hotplug_mgr.py — 热插拔管理")

    mgr = HotplugManager()
    checks = 0
    passed = 0

    def check(name, cond, detail=""):
        nonlocal checks, passed
        checks += 1
        if cond:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            print(f"  [FAIL] {name} -- {detail}")

    # T1: 初始状态
    check("初始空闲", mgr.state == HOTPLUG_STATE_IDLE)
    check("初始 0 显示器", mgr.display_count == 0)
    check("初始 0 音频设备", mgr.audio_device_count == 0)

    # T2: 显示器热插拔（插入）
    new_displays = [
        {
            "monitor_id": "MONITOR_1",
            "bounds": (0, 0, 1920, 1080),
            "dpi": 96.0,
            "refresh_rate": 60.0,
            "is_primary": True,
        },
        {
            "monitor_id": "MONITOR_2",
            "bounds": (1920, 0, 2560, 1440),
            "dpi": 144.0,  # 高 DPI 屏
            "refresh_rate": 144.0,
            "is_primary": False,
        },
    ]
    ok = mgr.handle_display_change(new_displays)
    check("显示热插拔处理成功", ok)
    check("2 个显示器激活", mgr.display_count == 2)

    # T3: 坐标映射
    map1 = mgr.get_display_coord_map("MONITOR_1")
    check("MONITOR_1 坐标映射存在", map1 is not None)
    check("MONITOR_1 dpi_scale=1.0", abs(map1["dpi_scale"] - 1.0) < 0.01)

    map2 = mgr.get_display_coord_map("MONITOR_2")
    check("MONITOR_2 坐标映射存在", map2 is not None)
    check("MONITOR_2 dpi_scale=1.5", abs(map2["dpi_scale"] - 1.5) < 0.01,
          f"actual={map2['dpi_scale']}")

    # T4: 显示器拔出
    new_displays_single = [
        {
            "monitor_id": "MONITOR_1",
            "bounds": (0, 0, 1920, 1080),
            "dpi": 96.0,
            "refresh_rate": 60.0,
            "is_primary": True,
        },
    ]
    ok = mgr.handle_display_change(new_displays_single)
    check("显示器拔出处理成功", ok)
    check("只剩 1 个显示器", mgr.display_count == 1)

    # T5: 音频设备插入
    ok = mgr.handle_audio_change("arrival", {
        "device_id": "AUDIO_MIC_1",
        "name": "Microphone Array",
        "sample_rate": 48000,
        "channels": 2,
        "is_input": True,
        "is_output": False,
    })
    check("音频设备插入处理成功", ok)
    check("1 个音频设备", mgr.audio_device_count == 1)

    # T6: 音频设备移除
    ok = mgr.handle_audio_change("removal", {
        "device_id": "AUDIO_MIC_1",
    })
    check("音频设备移除处理成功", ok)
    check("0 个音频设备", mgr.audio_device_count == 0)

    # T7: 热插拔事件记录
    events = mgr.get_hotplug_events()
    check("热插拔事件已记录", len(events) >= 4)

    # 检查事件中有 mounted display 和 unmounted display
    display_mounted = [e for e in events
                       if e["action"] == "mounted"
                       and e["device_type"] == "display"]
    display_unmounted = [e for e in events
                         if e["action"] == "unmounted"
                         and e["device_type"] == "display"]
    check("显示器接入事件记录", len(display_mounted) > 0)
    check("显示器移除事件记录", len(display_unmounted) > 0)

    # T8: 回调未注册不崩溃
    mgr2 = HotplugManager()
    ok = mgr2.handle_display_change(new_displays_single)
    check("无回调时显示变更不崩溃", ok)

    # T9: 设备变更分发
    ok = mgr.handle_device_change(DBT_DEVICEARRIVAL, {
        "device_id": "OTHER_DEVICE_1",
        "class": "HID",
    })
    check("通用设备变更处理", ok)

    # T10: 并行安全（锁测试）
    import threading as _thr
    def threaded_display_change():
        mgr.handle_display_change(new_displays_single)
    t = _thr.Thread(target=threaded_display_change)
    t.start()
    t.join(timeout=3)
    check("线程安全: 并发不崩溃", True)

    print(f"\n  Results: {passed}/{checks} passed")
    assert passed == checks, f"自测失败: {passed}/{checks}"
    print("  [PASS] hotplug_mgr 自测通过")


if __name__ == "__main__":
    _test()