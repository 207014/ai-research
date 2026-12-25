# -*- coding: utf-8 -*-
"""
mouse_tracker.py — 鼠标追踪器（虚拟鼠标事件流）

功能：
  - 追踪虚拟鼠标的相对运动事件流
  - 环形缓冲区（与多模态对齐）
  - 鼠标事件输出到 multimodal_event_stream

设计原则：
  - 消费 VirtualMouse 的相对运动事件流
  - 不监听物理鼠标（完全隔离）
  - 纯时序学习，不硬编码语义
  - 输出格式与 KeyboardTracker 对齐

核心：
  - 追踪相对运动（delta_x, delta_y），不是绝对坐标
  - 支持2D桌面和3D第一人称游戏
"""

import time
import threading
from dataclasses import dataclass
from typing import Optional, List, Callable
from collections import deque

__all__ = ["MouseTracker", "MouseEvent"]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class MouseEvent:
    """鼠标事件（用于多模态对齐，相对运动模式）"""
    delta_x: float                # 相对X移动
    delta_y: float                # 相对Y移动
    buttons: list                 # 按下的按键列表
    timestamp: float              # 事件时间戳（秒）
    velocity: float               # 运动速度
    direction: float              # 运动方向（弧度）
    acceleration: float           # 加速度
    pattern: str                  # 运动模式
    sequence_id: int              # 序列号
    event_type: str = "mouse"     # 事件类型
    
    def to_dict(self) -> dict:
        return {
            "delta_x": float(self.delta_x),
            "delta_y": float(self.delta_y),
            "buttons": list(self.buttons),
            "timestamp": float(self.timestamp),
            "velocity": float(self.velocity),
            "direction": float(self.direction),
            "acceleration": float(self.acceleration),
            "pattern": str(self.pattern),
            "sequence_id": int(self.sequence_id),
            "event_type": self.event_type,
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "MouseEvent":
        return cls(
            delta_x=float(d.get("delta_x", 0.0)),
            delta_y=float(d.get("delta_y", 0.0)),
            buttons=list(d.get("buttons", [])),
            timestamp=float(d.get("timestamp", 0.0)),
            velocity=float(d.get("velocity", 0.0)),
            direction=float(d.get("direction", 0.0)),
            acceleration=float(d.get("acceleration", 0.0)),
            pattern=str(d.get("pattern", "stationary")),
            sequence_id=int(d.get("sequence_id", 0)),
            event_type=str(d.get("event_type", "mouse")),
        )


# =====================================================================
# 鼠标追踪器
# =====================================================================

class MouseTracker:
    """
    鼠标追踪器（虚拟鼠标相对运动事件流消费者）。
    
    工作模式：
      1. 从 VirtualMouse 注册回调接收事件
      2. 转换为 MouseEvent（多模态格式）
      3. 推入环形缓冲区（与 KeyboardTracker 对齐）
      4. 提供查询接口供 multimodal_event_stream 消费
    
    核心特性：
      - 追踪相对运动（delta_x, delta_y）
      - 不存储绝对坐标（支持3D游戏）
      - 运动模式识别（直线/曲线/停顿）
    
    不做任何语义解析：
      - 不解析"鼠标移到哪里"
      - 不识别拖拽、双击等高级操作
      - 只记录：相对移动、按键、速度、方向
    """
    
    def __init__(self, virtual_mouse=None,
                 buffer_size: int = 1000):
        """
        Args:
            virtual_mouse: VirtualMouse 实例（None=不自动连接）
            buffer_size: 环形缓冲区大小
        """
        self.buffer_size = buffer_size
        self.virtual_mouse = virtual_mouse
        
        # 事件缓冲区
        self._events: deque = deque(maxlen=buffer_size)
        
        # 当前状态（最近一个事件）
        self._last_event: Optional[MouseEvent] = None
        
        # 线程锁
        self._lock = threading.Lock()
        
        # 统计
        self.total_events = 0
        self.total_movements = 0
        self.total_clicks = 0
        self.total_distance = 0.0
        
        # 回调
        self._callbacks: List[Callable[[MouseEvent], None]] = []
        
        # 如果提供了 VirtualMouse，自动连接
        if virtual_mouse is not None:
            self.connect(virtual_mouse)
    
    # ---- 连接虚拟鼠标 ----
    
    def connect(self, virtual_mouse):
        """连接到 VirtualMouse（注册回调）"""
        self.virtual_mouse = virtual_mouse
        virtual_mouse.register_callback(self._on_virtual_mouse_event)
    
    def disconnect(self):
        """断开虚拟鼠标连接"""
        if self.virtual_mouse is not None:
            self.virtual_mouse.unregister_callback(self._on_virtual_mouse_event)
            self.virtual_mouse = None
    
    def _on_virtual_mouse_event(self, vm_event):
        """
        VirtualMouse 回调处理器。
        
        Args:
            vm_event: MouseDeltaEvent 实例
        """
        # 转换为 MouseEvent
        mouse_event = MouseEvent(
            delta_x=vm_event.delta_x,
            delta_y=vm_event.delta_y,
            buttons=list(vm_event.buttons),
            timestamp=vm_event.timestamp,
            velocity=vm_event.velocity,
            direction=vm_event.direction,
            acceleration=vm_event.acceleration,
            pattern=vm_event.pattern.value,
            sequence_id=vm_event.sequence_id,
            event_type="mouse",
        )
        
        # 推入缓冲区
        with self._lock:
            self._events.append(mouse_event)
            self._last_event = mouse_event
            self.total_events += 1
            
            # 统计
            import math
            distance = math.sqrt(mouse_event.delta_x**2 + mouse_event.delta_y**2)
            if distance > 0.1:
                self.total_movements += 1
                self.total_distance += distance
            
            if mouse_event.buttons:
                self.total_clicks += 1
            
            # 触发回调
            for cb in self._callbacks:
                try:
                    cb(mouse_event)
                except Exception:
                    pass  # 忽略回调异常
    
    # ---- 事件查询 ----
    
    def get_latest(self) -> Optional[MouseEvent]:
        """获取最新的鼠标事件（用于多模态对齐）"""
        with self._lock:
            return self._last_event
    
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
            self._last_event = None
    
    # ---- 回调管理 ----
    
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
    
    # ---- 统计 ----
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._lock:
            return {
                "total_events": self.total_events,
                "total_movements": self.total_movements,
                "total_clicks": self.total_clicks,
                "total_distance": round(self.total_distance, 2),
                "buffer_size": len(self._events),
                "connected": self.virtual_mouse is not None,
            }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """鼠标追踪器自测"""
    print("\n[TEST] mouse_tracker.py — 鼠标追踪器（相对运动）")
    
    # T1: 创建追踪器
    print("  T1: 创建追踪器")
    tracker = MouseTracker()
    assert tracker.buffer_size == 1000
    assert tracker.get_latest() is None
    print("  [PASS] 追踪器创建成功")
    
    # T2: 连接虚拟鼠标
    print("  T2: 连接虚拟鼠标")
    from virtual_mouse import VirtualMouse
    vm = VirtualMouse()
    tracker.connect(vm)
    assert tracker.virtual_mouse is not None
    print("  [PASS] 连接成功")
    
    # T3: 接收相对运动事件
    print("  T3: 接收相对运动事件")
    vm.move(10, 0)  # 向右移动10单位
    time.sleep(0.01)  # 等待回调处理
    
    latest = tracker.get_latest()
    assert latest is not None
    assert latest.delta_x == 10
    assert latest.delta_y == 0
    # 验证：无绝对坐标
    assert not hasattr(latest, 'x')
    assert not hasattr(latest, 'y')
    print(f"  [PASS] 接收事件: delta=({latest.delta_x}, {latest.delta_y}), "
          f"velocity={latest.velocity:.2f}")
    
    # T4: 事件缓冲区
    print("  T4: 事件缓冲区")
    vm.move(0, -5)   # 向上移动5单位
    vm.move(20, 10)  # 右下移动
    time.sleep(0.01)
    
    events = tracker.get_recent_events(10)
    assert len(events) >= 3
    print(f"  [PASS] 缓冲区: {len(events)} 个事件")
    
    # T5: 点击事件
    print("  T5: 点击事件")
    vm.click("left")
    time.sleep(0.01)
    
    latest = tracker.get_latest()
    assert latest is not None
    # 点击事件应该有按键信息
    print(f"  [PASS] 点击事件: buttons={latest.buttons}")
    
    # T6: 运动模式追踪
    print("  T6: 运动模式追踪")
    vm2 = VirtualMouse()
    tracker2 = MouseTracker(vm2)
    # 模拟直线运动
    for i in range(5):
        vm2.move(10, 0, timestamp=time.time() + i * 0.01)
    time.sleep(0.01)
    latest = tracker2.get_latest()
    assert latest is not None
    assert latest.pattern in ("linear", "accelerating", "stationary")
    print(f"  [PASS] 运动模式: {latest.pattern}")
    
    # T7: 时间窗口过滤
    print("  T7: 时间窗口过滤")
    window_events = tracker.get_events_in_window(window_s=1.0)
    assert len(window_events) >= 1
    print(f"  [PASS] 窗口内 {len(window_events)} 个事件")
    
    # T8: 回调注册
    print("  T8: 回调注册")
    received = []
    def test_callback(evt):
        received.append(evt)
    
    tracker.register_callback(test_callback)
    vm.move(5, 5)
    time.sleep(0.01)
    assert len(received) >= 1
    tracker.unregister_callback(test_callback)
    print(f"  [PASS] 回调接收 {len(received)} 个事件")
    
    # T9: 统计
    print("  T9: 统计接口")
    stats = tracker.get_stats()
    assert "total_events" in stats
    assert "total_distance" in stats
    assert stats["connected"] is True
    print(f"  [PASS] 统计: {stats['total_events']} 事件, "
          f"{stats['total_distance']:.2f} 总距离")
    
    # T10: 3D游戏场景验证
    print("  T10: 3D游戏场景（无绝对坐标）")
    vm3 = VirtualMouse()
    tracker3 = MouseTracker(vm3)
    # 模拟3D游戏中的视角转动
    vm3.move(-50, 0)   # 视角左转
    vm3.move(0, -30)   # 视角上仰
    time.sleep(0.01)
    events = tracker3.get_recent_events(2)
    assert len(events) >= 2
    for evt in events:
        # 验证：只有delta，无绝对坐标
        assert hasattr(evt, 'delta_x')
        assert hasattr(evt, 'delta_y')
        assert not hasattr(evt, 'x')
        assert not hasattr(evt, 'y')
    print("  [PASS] 3D游戏场景：纯相对运动，无绝对坐标")
    
    # T11: 断开连接
    print("  T11: 断开连接")
    tracker.disconnect()
    assert tracker.virtual_mouse is None
    stats = tracker.get_stats()
    assert stats["connected"] is False
    print("  [PASS] 断开成功")
    
    print("\n  [PASS] mouse_tracker 自测通过 (11 checks)")


if __name__ == "__main__":
    _test()
