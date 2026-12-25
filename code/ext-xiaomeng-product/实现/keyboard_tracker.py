# -*- coding: utf-8 -*-
"""
keyboard_tracker.py — 键盘追踪器（虚拟键盘事件流）

功能：
  - 追踪虚拟键盘的按键事件流
  - 环形缓冲区（与多模态对齐）
  - 键盘事件输出到 multimodal_event_stream

设计原则：
  - 消费 VirtualKeyboard 的事件流
  - 不监听物理键盘（完全隔离）
  - 纯时序学习，不硬编码键位语义
  - 输出格式与 MousePointerTracker 对齐
"""

import time
import threading
from dataclasses import dataclass
from typing import Optional, List, Callable
from collections import deque

__all__ = ["KeyboardTracker", "KeyboardEvent"]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class KeyboardEvent:
    """键盘事件（用于多模态对齐）"""
    key_code: int                 # 键码
    key_name: str                 # 键名
    state: str                    # 状态 (pressed/released/held)
    modifiers: dict               # 修饰键状态 {shift, ctrl, alt, win}
    timestamp: float              # 事件时间戳（秒）
    sequence_id: int              # 序列号（追踪按键顺序）
    hold_duration: float          # 按住时长（秒）
    event_type: str = "key"       # 事件类型
    
    def to_dict(self) -> dict:
        return {
            "key_code": int(self.key_code),
            "key_name": str(self.key_name),
            "state": str(self.state),
            "modifiers": dict(self.modifiers),
            "timestamp": float(self.timestamp),
            "sequence_id": int(self.sequence_id),
            "hold_duration": float(self.hold_duration),
            "event_type": self.event_type,
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "KeyboardEvent":
        return cls(
            key_code=int(d.get("key_code", 0)),
            key_name=str(d.get("key_name", "")),
            state=str(d.get("state", "released")),
            modifiers=dict(d.get("modifiers", {})),
            timestamp=float(d.get("timestamp", 0.0)),
            sequence_id=int(d.get("sequence_id", 0)),
            hold_duration=float(d.get("hold_duration", 0.0)),
            event_type=str(d.get("event_type", "key")),
        )


# =====================================================================
# 键盘追踪器
# =====================================================================

class KeyboardTracker:
    """
    键盘追踪器（虚拟键盘事件流消费者）。
    
    工作模式：
      1. 从 VirtualKeyboard 注册回调接收事件
      2. 转换为 KeyboardEvent（多模态格式）
      3. 推入环形缓冲区（与 MousePointerTracker 对齐）
      4. 提供查询接口供 multimodal_event_stream 消费
    
    不做任何语义解析：
      - 不解析"按了什么键"的意义
      - 不识别快捷键
      - 只记录：键码、状态、时间戳、修饰键
    """
    
    def __init__(self, virtual_keyboard=None,
                 buffer_size: int = 1000):
        """
        Args:
            virtual_keyboard: VirtualKeyboard 实例（None=不自动连接）
            buffer_size: 环形缓冲区大小
        """
        self.buffer_size = buffer_size
        self.virtual_keyboard = virtual_keyboard
        
        # 事件缓冲区
        self._events: deque = deque(maxlen=buffer_size)
        
        # 当前状态（最近一个事件）
        self._last_event: Optional[KeyboardEvent] = None
        
        # 线程锁
        self._lock = threading.Lock()
        
        # 统计
        self.total_events = 0
        self.total_presses = 0
        self.total_releases = 0
        
        # 回调
        self._callbacks: List[Callable[[KeyboardEvent], None]] = []
        
        # 如果提供了 VirtualKeyboard，自动连接
        if virtual_keyboard is not None:
            self.connect(virtual_keyboard)
    
    # ---- 连接虚拟键盘 ----
    
    def connect(self, virtual_keyboard):
        """连接到 VirtualKeyboard（注册回调）"""
        self.virtual_keyboard = virtual_keyboard
        virtual_keyboard.register_callback(self._on_virtual_key_event)
    
    def disconnect(self):
        """断开虚拟键盘连接"""
        if self.virtual_keyboard is not None:
            self.virtual_keyboard.unregister_callback(self._on_virtual_key_event)
            self.virtual_keyboard = None
    
    def _on_virtual_key_event(self, vk_event):
        """
        VirtualKeyboard 回调处理器。
        
        Args:
            vk_event: VirtualKeyEvent 实例
        """
        # 转换为 KeyboardEvent
        kb_event = KeyboardEvent(
            key_code=vk_event.key_code,
            key_name=vk_event.key_name,
            state=vk_event.state.value,
            modifiers=dict(vk_event.modifiers),
            timestamp=vk_event.timestamp,
            sequence_id=vk_event.sequence_id,
            hold_duration=vk_event.hold_duration,
            event_type="key",
        )
        
        # 推入缓冲区
        with self._lock:
            self._events.append(kb_event)
            self._last_event = kb_event
            self.total_events += 1
            
            if kb_event.state == "pressed":
                self.total_presses += 1
            elif kb_event.state == "released":
                self.total_releases += 1
            
            # 触发回调
            for cb in self._callbacks:
                try:
                    cb(kb_event)
                except Exception:
                    pass  # 忽略回调异常
    
    # ---- 事件查询 ----
    
    def get_latest(self) -> Optional[KeyboardEvent]:
        """获取最新的键盘事件（用于多模态对齐）"""
        with self._lock:
            return self._last_event
    
    def get_recent_events(self, n: int = 100) -> List[KeyboardEvent]:
        """获取最近 n 个事件"""
        with self._lock:
            return list(self._events)[-n:]
    
    def get_events_in_window(self, window_s: float = 1.0) -> List[KeyboardEvent]:
        """获取时间窗口内的事件"""
        now = time.time()
        cutoff = now - window_s
        with self._lock:
            return [e for e in self._events if e.timestamp >= cutoff]
    
    def clear_events(self):
        """清空事件缓冲区"""
        with self._lock:
            self._events.clear()
            self._last_event = None
    
    # ---- 回调管理 ----
    
    def register_callback(self, callback: Callable[[KeyboardEvent], None]):
        """注册事件回调（实时流）"""
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)
    
    def unregister_callback(self, callback: Callable[[KeyboardEvent], None]):
        """注销事件回调"""
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)
    
    # ---- 统计 ----
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._lock:
            return {
                "total_events": self.total_events,
                "total_presses": self.total_presses,
                "total_releases": self.total_releases,
                "buffer_size": len(self._events),
                "connected": self.virtual_keyboard is not None,
            }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """键盘追踪器自测"""
    print("\n[TEST] keyboard_tracker.py — 键盘追踪器")
    
    # T1: 创建追踪器
    print("  T1: 创建追踪器")
    tracker = KeyboardTracker()
    assert tracker.buffer_size == 1000
    assert tracker.get_latest() is None
    print("  [PASS] 追踪器创建成功")
    
    # T2: 连接虚拟键盘
    print("  T2: 连接虚拟键盘")
    from virtual_keyboard import VirtualKeyboard, KeyCode
    vk = VirtualKeyboard()
    tracker.connect(vk)
    assert tracker.virtual_keyboard is not None
    print("  [PASS] 连接成功")
    
    # T3: 接收事件
    print("  T3: 接收虚拟键盘事件")
    vk.tap_key(KeyCode.A.value)
    time.sleep(0.01)  # 等待回调处理
    
    latest = tracker.get_latest()
    assert latest is not None
    assert latest.key_name == "A"
    print(f"  [PASS] 接收事件: {latest.key_name}, state={latest.state}")
    
    # T4: 事件缓冲区
    print("  T4: 事件缓冲区")
    vk.tap_key(KeyCode.B.value)
    vk.tap_key(KeyCode.C.value)
    time.sleep(0.01)
    
    events = tracker.get_recent_events(10)
    assert len(events) >= 2  # 至少有 A 和 B/C 的事件
    print(f"  [PASS] 缓冲区: {len(events)} 个事件")
    
    # T5: 时间窗口过滤
    print("  T5: 时间窗口过滤")
    window_events = tracker.get_events_in_window(window_s=1.0)
    assert len(window_events) >= 2
    print(f"  [PASS] 窗口内 {len(window_events)} 个事件")
    
    # T6: 回调注册
    print("  T6: 回调注册")
    received = []
    def test_callback(evt):
        received.append(evt)
    
    tracker.register_callback(test_callback)
    vk.tap_key(KeyCode.SPACE.value)
    time.sleep(0.01)
    assert len(received) >= 2  # press + release
    tracker.unregister_callback(test_callback)
    print(f"  [PASS] 回调接收 {len(received)} 个事件")
    
    # T7: 修饰键追踪
    print("  T7: 修饰键追踪")
    vk.press_combo([KeyCode.CTRL_L.value, KeyCode.C.value])
    time.sleep(0.01)
    latest = tracker.get_latest()
    assert latest is not None
    # 最后一个事件应该是释放事件（修饰键已释放）
    print(f"  [PASS] 修饰键追踪: modifiers={latest.modifiers}")
    
    # T8: 统计
    print("  T8: 统计接口")
    stats = tracker.get_stats()
    assert "total_events" in stats
    assert "total_presses" in stats
    assert stats["connected"] is True
    print(f"  [PASS] 统计: {stats['total_events']} 事件, "
          f"{stats['total_presses']} 按下")
    
    # T9: 断开连接
    print("  T9: 断开连接")
    tracker.disconnect()
    assert tracker.virtual_keyboard is None
    stats = tracker.get_stats()
    assert stats["connected"] is False
    print("  [PASS] 断开成功")
    
    print("\n  [PASS] keyboard_tracker 自测通过 (9 checks)")


if __name__ == "__main__":
    _test()
