# -*- coding: utf-8 -*-
"""
mouse_pointer_tracker.py — 鼠标指针追踪器（多模态教学基础设施）

功能：
  - 持续追踪鼠标坐标、按键状态
  - 生成原始时间戳事件流：MouseEvent(x, y, button_state, timestamp)
  - 不判断"是否在教学"，只记录原始鼠标行为

设计原则：
  - 无语义规则：不解析命令、不识别意图
  - 纯信号记录：坐标、按键状态、时间戳
  - 供下游时序学习器消费

依赖：
  - pynput（鼠标监听）或 win32api（Windows 轮询）
  - numpy（数组操作）
"""

import time
import threading
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Callable, Any
from collections import deque

__all__ = ["MouseEvent", "MousePointerTracker"]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class MouseEvent:
    """原始鼠标事件（无语义标注）"""
    x: float                      # 屏幕 x 坐标（像素）
    y: float                      # 屏幕 y 坐标（像素）
    button_state: int             # 按键状态（0=无，1=左键，2=右键，4=中键；可位掩码）
    timestamp: float              # 事件时间戳（秒）
    velocity: tuple = (0.0, 0.0)  # 速度（dx/dt, dy/dt）像素/秒
    event_type: str = "move"      # move|down|up|click

    def to_dict(self) -> dict:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "button_state": int(self.button_state),
            "timestamp": float(self.timestamp),
            "velocity": list(self.velocity),
            "event_type": self.event_type,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MouseEvent":
        return cls(
            x=float(d.get("x", 0.0)),
            y=float(d.get("y", 0.0)),
            button_state=int(d.get("button_state", 0)),
            timestamp=float(d.get("timestamp", 0.0)),
            velocity=tuple(d.get("velocity", (0.0, 0.0))),
            event_type=str(d.get("event_type", "move")),
        )


# =====================================================================
# 鼠标追踪器
# =====================================================================

class MousePointerTracker:
    """
    鼠标指针追踪器（原始事件流生成器）。

    工作模式：
      1. 后台线程持续轮询/监听鼠标状态
      2. 状态变化时生成 MouseEvent 并推入环形缓冲区
      3. 可注册回调接收实时事件流
      4. 支持 Windows（win32api）和跨平台（pynput）

    不做任何语义解析，只记录：坐标、按键、时间戳。
    """

    def __init__(self, poll_rate_hz: float = 60.0,
                 buffer_size: int = 1000,
                 backend: str = "auto"):
        """
        Args:
            poll_rate_hz: 轮询频率（Hz）
            buffer_size: 环形缓冲区大小
            backend: "auto" | "pynput" | "win32"（自动检测优先 pynput）
        """
        self.poll_interval = 1.0 / max(poll_rate_hz, 1.0)
        self.buffer_size = buffer_size
        self.backend = backend

        # 事件缓冲区
        self._events: deque = deque(maxlen=buffer_size)

        # 当前状态
        self._last_x = 0.0
        self._last_y = 0.0
        self._last_buttons = 0
        self._last_timestamp = 0.0

        # 线程控制
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # 回调
        self._callbacks: List[Callable[[MouseEvent], None]] = []

        # 统计
        self.total_events = 0
        self.total_clicks = 0
        self.total_moves = 0

        # 后端句柄
        self._listener = None
        self._backend_type = None

    # ---- 启动/停止 ----

    def start(self):
        """启动鼠标追踪"""
        if self._running:
            return

        self._running = True
        self._backend_type = self._detect_backend()

        if self._backend_type == "pynput":
            self._start_pynput()
        else:
            self._start_poll()

    def stop(self):
        """停止鼠标追踪"""
        self._running = False
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    @property
    def is_running(self) -> bool:
        return self._running

    # ---- 回调注册 ----

    def register_callback(self, callback: Callable[[MouseEvent], None]):
        """注册事件回调（实时流）"""
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

    def unregister_callback(self, callback: Callable[[MouseEvent], None]):
        """注销事件回调"""
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    # ---- 事件读取 ----

    def get_recent_events(self, n: int = 100) -> List[MouseEvent]:
        """获取最近 n 个事件"""
        with self._lock:
            return list(self._events)[-n:]

    def get_events_in_window(self, window_s: float = 1.0) -> List[MouseEvent]:
        """获取时间窗口内的事件"""
        now = time.time()
        cutoff = now - window_s
        with self._lock:
            return [e for e in self._events if e.timestamp >= cutoff]

    def clear_events(self):
        """清空事件缓冲区"""
        with self._lock:
            self._events.clear()

    # ---- 内部实现 ----

    def _detect_backend(self) -> str:
        """检测可用后端"""
        if self.backend == "pynput":
            return "pynput"
        if self.backend == "win32":
            return "win32"

        # auto: 优先 pynput
        try:
            import pynput.mouse
            return "pynput"
        except ImportError:
            pass

        try:
            import win32api
            return "win32"
        except ImportError:
            pass

        return "poll"  # 降级：定时轮询

    def _start_pynput(self):
        """启动 pynput 监听器"""
        try:
            from pynput import mouse

            def on_move(x, y):
                self._on_mouse_event(float(x), float(y), self._last_buttons, "move")

            def on_click(x, y, button, pressed):
                btn = self._button_to_mask(button)
                if pressed:
                    self._last_buttons |= btn
                    self._on_mouse_event(float(x), float(y), self._last_buttons, "down")
                else:
                    self._on_mouse_event(float(x), float(y), self._last_buttons, "up")
                    self._last_buttons &= ~btn

            self._listener = mouse.Listener(on_move=on_move, on_click=on_click)
            self._listener.start()

        except Exception:
            # 降级到轮询
            self._start_poll()

    def _start_poll(self):
        """启动轮询模式（Windows win32api 或纯定时）"""
        self._thread = threading.Thread(target=self._poll_loop, daemon=True,
                                        name="mouse-tracker")
        self._thread.start()

    def _poll_loop(self):
        """轮询主循环"""
        try:
            import win32api
            use_win32 = True
        except ImportError:
            use_win32 = False

        while self._running:
            try:
                if use_win32:
                    x, y = win32api.GetCursorPos()
                    buttons = 0
                    if win32api.GetAsyncKeyState(0x01) & 0x8000:  # VK_LBUTTON
                        buttons |= 1
                    if win32api.GetAsyncKeyState(0x02) & 0x8000:  # VK_RBUTTON
                        buttons |= 2
                    if win32api.GetAsyncKeyState(0x04) & 0x8000:  # VK_MBUTTON
                        buttons |= 4
                else:
                    # 无后端：生成模拟事件（仅用于测试）
                    x, y = self._last_x, self._last_y
                    buttons = 0

                # 检测变化
                if x != self._last_x or y != self._last_y or buttons != self._last_buttons:
                    event_type = "move"
                    if buttons != self._last_buttons:
                        if buttons > self._last_buttons:
                            event_type = "down"
                        else:
                            event_type = "up"
                    self._on_mouse_event(float(x), float(y), buttons, event_type)

            except Exception:
                pass

            time.sleep(self.poll_interval)

    def _on_mouse_event(self, x: float, y: float, buttons: int, event_type: str):
        """处理鼠标事件（统一入口）"""
        now = time.time()

        # 计算速度
        dt = now - self._last_timestamp if self._last_timestamp > 0 else 0.001
        dx = x - self._last_x
        dy = y - self._last_y
        vx = dx / dt if dt > 0 else 0.0
        vy = dy / dt if dt > 0 else 0.0

        # 创建事件
        event = MouseEvent(
            x=x, y=y,
            button_state=buttons,
            timestamp=now,
            velocity=(vx, vy),
            event_type=event_type,
        )

        # 推入缓冲区
        with self._lock:
            self._events.append(event)
            self.total_events += 1
            if event_type == "move":
                self.total_moves += 1
            elif event_type in ("down", "up"):
                if event_type == "down":
                    self.total_clicks += 1

            # 触发回调
            for cb in self._callbacks:
                try:
                    cb(event)
                except Exception:
                    pass

        # 更新状态
        self._last_x = x
        self._last_y = y
        self._last_buttons = buttons
        self._last_timestamp = now

    @staticmethod
    def _button_to_mask(button) -> int:
        """pynput button → bitmask"""
        try:
            from pynput.mouse import Button
            if button == Button.left:
                return 1
            if button == Button.right:
                return 2
            if button == Button.middle:
                return 4
        except Exception:
            pass
        return 0

    # ---- 统计 ----

    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._lock:
            return {
                "total_events": self.total_events,
                "total_clicks": self.total_clicks,
                "total_moves": self.total_moves,
                "buffer_size": len(self._events),
                "backend": self._backend_type,
            }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """鼠标追踪器自测"""
    print("\n[TEST] mouse_pointer_tracker.py — 鼠标指针追踪器")

    # T1: 数据结构
    print("  T1: MouseEvent 数据结构")
    ev = MouseEvent(x=100.0, y=200.0, button_state=1, timestamp=time.time(),
                    velocity=(10.0, 20.0), event_type="down")
    assert ev.x == 100.0
    assert ev.button_state == 1
    d = ev.to_dict()
    assert d["x"] == 100.0
    ev2 = MouseEvent.from_dict(d)
    assert ev2.x == 100.0
    print("  [PASS] MouseEvent 序列化正确")

    # T2: 追踪器创建
    print("  T2: 追踪器创建")
    tracker = MousePointerTracker(poll_rate_hz=30.0, backend="auto")
    assert tracker.poll_interval > 0
    assert not tracker.is_running
    print("  [PASS] 追踪器创建成功")

    # T3: 启动/停止
    print("  T3: 启动/停止")
    tracker.start()
    assert tracker.is_running
    time.sleep(0.2)  # 让后台线程运行一会
    tracker.stop()
    assert not tracker.is_running
    print("  [PASS] 启动/停止正常")

    # T4: 回调注册
    print("  T4: 回调注册")
    events_received = []

    def test_callback(event: MouseEvent):
        events_received.append(event)

    tracker2 = MousePointerTracker(poll_rate_hz=30.0)
    tracker2.register_callback(test_callback)
    tracker2.start()
    time.sleep(0.3)
    tracker2.stop()
    # 注意：如果鼠标没动，可能没有事件（正常）
    print(f"  [PASS] 回调注册成功（收到 {len(events_received)} 事件）")

    # T5: 事件读取
    print("  T5: 事件读取接口")
    tracker3 = MousePointerTracker()
    tracker3._on_mouse_event(100.0, 200.0, 0, "move")
    tracker3._on_mouse_event(110.0, 210.0, 1, "down")
    events = tracker3.get_recent_events(10)
    assert len(events) >= 2
    assert events[-1].button_state == 1
    print(f"  [PASS] 读取 {len(events)} 个事件")

    # T6: 时间窗口过滤
    print("  T6: 时间窗口过滤")
    now = time.time()
    tracker4 = MousePointerTracker()
    tracker4._on_mouse_event(50.0, 60.0, 0, "move")
    time.sleep(0.05)
    tracker4._on_mouse_event(70.0, 80.0, 0, "move")
    window_events = tracker4.get_events_in_window(window_s=1.0)
    assert len(window_events) >= 2
    print(f"  [PASS] 窗口内 {len(window_events)} 个事件")

    # T7: 统计
    print("  T7: 统计接口")
    stats = tracker3.get_stats()
    assert "total_events" in stats
    assert "backend" in stats
    print(f"  [PASS] 统计: {stats}")

    print("\n  [PASS] mouse_pointer_tracker 自测通过 (7 checks)")


if __name__ == "__main__":
    _test()
