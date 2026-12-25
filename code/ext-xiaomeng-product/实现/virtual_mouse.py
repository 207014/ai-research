# -*- coding: utf-8 -*-
"""
virtual_mouse.py — 虚拟鼠标（相对运动模式）

功能：
  - 虚拟鼠标状态机（相对运动，非绝对坐标）
  - 支持2D桌面和3D第一人称游戏
  - delta_x/delta_y 相对移动
  - 按键状态（left/right/middle）
  - 运动模式识别（直线/曲线/停顿）

设计原则：
  - 相对运动是底层原语（人类鼠标真实工作方式）
  - 不存储绝对坐标（3D游戏中根本没有坐标）
  - 通用性：相对运动 → 坐标（2D桌面）或视角（3D游戏）
  - 纯时序学习，不硬编码语义

核心原理：
  - 人类移动鼠标 = "向右移动一点"，不是"移到(500,300)"
  - 3D第一人称：鼠标移动 = 视角旋转，无屏幕坐标
  - 相对运动可以转换成坐标，但坐标无法转换成运动意图
"""

import time
import math
import threading
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Callable, Any
from collections import deque
from enum import Enum

__all__ = ["VirtualMouse", "MouseDeltaEvent", "MouseButton", "MovementPattern"]


# =====================================================================
# 枚举定义
# =====================================================================

class MouseButton(Enum):
    """鼠标按键"""
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


class MovementPattern(Enum):
    """运动模式（统计学习用）"""
    STATIONARY = "stationary"      # 静止
    LINEAR = "linear"              # 直线运动
    CURVED = "curved"              # 曲线运动
    JERKY = "jerky"                # 抖动（快速变向）
    ACCELERATING = "accelerating"  # 加速
    DECELERATING = "decelerating"  # 减速


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class MouseDeltaEvent:
    """虚拟鼠标事件（相对运动，无绝对坐标）"""
    delta_x: float                # 相对X移动（像素或归一化单位）
    delta_y: float                # 相对Y移动
    buttons: List[str]            # 按下的按键列表 ['left', 'right', 'middle']
    timestamp: float              # 事件时间戳（秒）
    velocity: float = 0.0         # 运动速度（单位/秒）
    direction: float = 0.0        # 运动方向（弧度，0=右，π/2=上，π=左，-π/2=下）
    acceleration: float = 0.0     # 加速度（单位/秒²）
    pattern: MovementPattern = MovementPattern.STATIONARY
    sequence_id: int = 0          # 序列号
    
    def to_dict(self) -> dict:
        return {
            "delta_x": float(self.delta_x),
            "delta_y": float(self.delta_y),
            "buttons": list(self.buttons),
            "timestamp": float(self.timestamp),
            "velocity": float(self.velocity),
            "direction": float(self.direction),
            "acceleration": float(self.acceleration),
            "pattern": self.pattern.value,
            "sequence_id": int(self.sequence_id),
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "MouseDeltaEvent":
        return cls(
            delta_x=float(d.get("delta_x", 0.0)),
            delta_y=float(d.get("delta_y", 0.0)),
            buttons=list(d.get("buttons", [])),
            timestamp=float(d.get("timestamp", 0.0)),
            velocity=float(d.get("velocity", 0.0)),
            direction=float(d.get("direction", 0.0)),
            acceleration=float(d.get("acceleration", 0.0)),
            pattern=MovementPattern(d.get("pattern", "stationary")),
            sequence_id=int(d.get("sequence_id", 0)),
        )


# =====================================================================
# 虚拟鼠标（相对运动模式）
# =====================================================================

class VirtualMouse:
    """
    虚拟鼠标状态机（相对运动模式）。
    
    核心能力：
      1. 相对运动生成（delta_x, delta_y）
      2. 按键状态管理（left/right/middle）
      3. 运动模式识别（直线/曲线/停顿）
      4. 通用性：支持2D桌面和3D第一人称游戏
      5. 完全隔离真实鼠标（不监听物理输入）
    
    工作模式：
      - 系统通过 move()/click() 触发虚拟鼠标操作
      - 生成 MouseDeltaEvent（相对运动）推入事件流
      - 不存储绝对坐标（3D游戏中无意义）
    
    3D游戏支持：
      - 鼠标左移 → 视角左转（delta_x < 0）
      - 鼠标右移 → 视角右转（delta_x > 0）
      - 鼠标上移 → 视角上仰（delta_y < 0）
      - 鼠标下移 → 视角下俯（delta_y > 0）
    """
    
    def __init__(self, buffer_size: int = 200,
                 velocity_smooth_window: int = 5,
                 pattern_window_size: int = 10):
        """
        Args:
            buffer_size: 事件缓冲区大小
            velocity_smooth_window: 速度平滑窗口（帧数）
            pattern_window_size: 运动模式识别窗口（帧数）
        """
        self.buffer_size = buffer_size
        self.velocity_smooth_window = velocity_smooth_window
        self.pattern_window_size = pattern_window_size
        
        # 按键状态
        self._button_states = {
            MouseButton.LEFT.value: False,
            MouseButton.RIGHT.value: False,
            MouseButton.MIDDLE.value: False,
        }
        
        # 相对运动缓冲（用于运动模式识别）
        self._delta_buffer: deque = deque(maxlen=pattern_window_size)
        self._velocity_buffer: deque = deque(maxlen=velocity_smooth_window)
        
        # 事件缓冲区
        self._event_buffer: deque = deque(maxlen=buffer_size)
        self._sequence_counter = 0
        
        # 上一次事件时间（用于计算速度/加速度）
        self._last_event_time = 0.0
        self._last_velocity = 0.0
        
        # 回调
        self._callbacks: List[Callable[[MouseDeltaEvent], None]] = []
        
        # 统计
        self.total_movements = 0
        self.total_clicks = 0
        self.total_distance = 0.0  # 累积运动距离
        
        # 线程锁
        self._lock = threading.Lock()
    
    # ---- 鼠标操作 ----
    
    def move(self, delta_x: float, delta_y: float,
             timestamp: Optional[float] = None) -> MouseDeltaEvent:
        """
        相对移动鼠标。
        
        Args:
            delta_x: 相对X移动（正=右，负=左）
            delta_y: 相对Y移动（正=下，负=上，注意：屏幕坐标系）
            timestamp: 时间戳（None=当前时间）
        
        Returns:
            MouseDeltaEvent
        
        示例：
            move(10, 0)    # 向右移动10个单位
            move(0, -5)    # 向上移动5个单位
            move(-20, 10)  # 左下移动
        """
        now = timestamp if timestamp is not None else time.time()
        
        with self._lock:
            # 计算速度（单位/秒）
            dt = now - self._last_event_time if self._last_event_time > 0 else 0.001
            dt = max(dt, 0.001)  # 避免除零
            
            distance = math.sqrt(delta_x**2 + delta_y**2)
            velocity = distance / dt
            
            # 平滑速度
            self._velocity_buffer.append(velocity)
            smoothed_velocity = sum(self._velocity_buffer) / len(self._velocity_buffer)
            
            # 计算加速度
            acceleration = (velocity - self._last_velocity) / dt
            
            # 计算方向（弧度，0=右，π/2=下，π=左，-π/2=上）
            direction = math.atan2(delta_y, delta_x) if distance > 0.1 else 0.0
            
            # 运动模式识别
            self._delta_buffer.append((delta_x, delta_y, now))
            pattern = self._detect_movement_pattern()
            
            # 获取当前按键状态
            buttons = [btn for btn, pressed in self._button_states.items() if pressed]
            
            # 创建事件
            event = MouseDeltaEvent(
                delta_x=delta_x,
                delta_y=delta_y,
                buttons=buttons,
                timestamp=now,
                velocity=smoothed_velocity,
                direction=direction,
                acceleration=acceleration,
                pattern=pattern,
                sequence_id=self._sequence_counter,
            )
            
            self._sequence_counter += 1
            self._last_event_time = now
            self._last_velocity = velocity
            self.total_movements += 1
            self.total_distance += distance
            
            self._push_event(event)
            
            return event
    
    def click(self, button: str, timestamp: Optional[float] = None) -> List[MouseDeltaEvent]:
        """
        点击鼠标按键（按下+释放）。
        
        Args:
            button: 按键名称（'left'/'right'/'middle'）
            timestamp: 时间戳（None=当前时间）
        
        Returns:
            [press_event, release_event]
        """
        now = timestamp if timestamp is not None else time.time()
        
        press_event = self.press_button(button, timestamp=now)
        release_event = self.release_button(button, timestamp=now + 0.05)  # 50ms后释放
        
        return [press_event, release_event]
    
    def press_button(self, button: str, timestamp: Optional[float] = None) -> MouseDeltaEvent:
        """
        按下鼠标按键。
        
        Args:
            button: 按键名称（'left'/'right'/'middle'）
            timestamp: 时间戳（None=当前时间）
        
        Returns:
            MouseDeltaEvent（按键按下状态）
        """
        now = timestamp if timestamp is not None else time.time()
        
        with self._lock:
            if button not in self._button_states:
                raise ValueError(f"Invalid button: {button}")
            
            # 更新按键状态
            self._button_states[button] = True
            
            # 创建事件（delta=0，仅按键变化）
            buttons = [btn for btn, pressed in self._button_states.items() if pressed]
            event = MouseDeltaEvent(
                delta_x=0.0,
                delta_y=0.0,
                buttons=buttons,
                timestamp=now,
                velocity=0.0,
                direction=0.0,
                acceleration=0.0,
                pattern=MovementPattern.STATIONARY,
                sequence_id=self._sequence_counter,
            )
            
            self._sequence_counter += 1
            self.total_clicks += 1
            
            self._push_event(event)
            
            return event
    
    def release_button(self, button: str, timestamp: Optional[float] = None) -> MouseDeltaEvent:
        """
        释放鼠标按键。
        
        Args:
            button: 按键名称（'left'/'right'/'middle'）
            timestamp: 时间戳（None=当前时间）
        
        Returns:
            MouseDeltaEvent（按键释放状态）
        """
        now = timestamp if timestamp is not None else time.time()
        
        with self._lock:
            if button not in self._button_states:
                raise ValueError(f"Invalid button: {button}")
            
            # 更新按键状态
            self._button_states[button] = False
            
            # 创建事件
            buttons = [btn for btn, pressed in self._button_states.items() if pressed]
            event = MouseDeltaEvent(
                delta_x=0.0,
                delta_y=0.0,
                buttons=buttons,
                timestamp=now,
                velocity=0.0,
                direction=0.0,
                acceleration=0.0,
                pattern=MovementPattern.STATIONARY,
                sequence_id=self._sequence_counter,
            )
            
            self._sequence_counter += 1
            
            self._push_event(event)
            
            return event
    
    def move_and_click(self, delta_x: float, delta_y: float,
                      button: str = "left",
                      timestamp: Optional[float] = None) -> List[MouseDeltaEvent]:
        """
        移动并点击（常见操作组合）。
        
        Args:
            delta_x: 相对X移动
            delta_y: 相对Y移动
            button: 按键名称
            timestamp: 时间戳（None=当前时间）
        
        Returns:
            [move_event, press_event, release_event]
        """
        now = timestamp if timestamp is not None else time.time()
        events = []
        
        # 移动
        move_evt = self.move(delta_x, delta_y, timestamp=now)
        events.append(move_evt)
        
        # 点击
        click_evts = self.click(button, timestamp=now + 0.05)
        events.extend(click_evts)
        
        return events
    
    # ---- 状态查询 ----
    
    def is_button_pressed(self, button: str) -> bool:
        """检查按键是否按下"""
        with self._lock:
            return self._button_states.get(button, False)
    
    def get_button_states(self) -> Dict[str, bool]:
        """获取所有按键状态"""
        with self._lock:
            return dict(self._button_states)
    
    def get_recent_movement_vector(self) -> tuple:
        """
        获取最近的累积运动向量（delta_x总和, delta_y总和）。
        
        用于判断"最近在往哪个方向移动"。
        """
        with self._lock:
            if not self._delta_buffer:
                return (0.0, 0.0)
            
            total_dx = sum(dx for dx, dy, t in self._delta_buffer)
            total_dy = sum(dy for dx, dy, t in self._delta_buffer)
            
            return (total_dx, total_dy)
    
    def get_current_velocity(self) -> float:
        """获取当前速度（平滑后）"""
        with self._lock:
            if not self._velocity_buffer:
                return 0.0
            return sum(self._velocity_buffer) / len(self._velocity_buffer)
    
    # ---- 事件管理 ----
    
    def register_callback(self, callback: Callable[[MouseDeltaEvent], None]):
        """注册事件回调"""
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)
    
    def unregister_callback(self, callback: Callable[[MouseDeltaEvent], None]):
        """注销事件回调"""
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)
    
    def get_recent_events(self, n: int = 10) -> List[MouseDeltaEvent]:
        """获取最近 n 个事件"""
        with self._lock:
            return list(self._event_buffer)[-n:]
    
    def get_events_in_window(self, window_s: float = 1.0) -> List[MouseDeltaEvent]:
        """获取时间窗口内的事件"""
        now = time.time()
        cutoff = now - window_s
        with self._lock:
            return [e for e in self._event_buffer if e.timestamp >= cutoff]
    
    def clear_events(self):
        """清空事件缓冲区"""
        with self._lock:
            self._event_buffer.clear()
    
    def reset(self):
        """重置鼠标状态（释放所有按键）"""
        with self._lock:
            for btn in self._button_states:
                if self._button_states[btn]:
                    self.release_button(btn)
    
    # ---- 内部实现 ----
    
    def _push_event(self, event: MouseDeltaEvent):
        """推送事件到缓冲区并触发回调"""
        self._event_buffer.append(event)
        
        # 触发回调
        for cb in self._callbacks:
            try:
                cb(event)
            except Exception:
                pass  # 忽略回调异常
    
    def _detect_movement_pattern(self) -> MovementPattern:
        """
        运动模式识别（基于最近的运动历史）。
        
        策略：
          - stationary: 几乎无移动
          - linear: 方向一致
          - curved: 方向平滑变化
          - jerky: 方向快速变化
          - accelerating: 速度递增
          - decelerating: 速度递减
        """
        if len(self._delta_buffer) < 3:
            return MovementPattern.STATIONARY
        
        deltas = list(self._delta_buffer)
        
        # 计算总距离
        total_distance = sum(math.sqrt(dx**2 + dy**2) for dx, dy, t in deltas)
        
        if total_distance < 1.0:
            return MovementPattern.STATIONARY
        
        # 计算方向变化
        directions = []
        for dx, dy, t in deltas:
            if abs(dx) > 0.1 or abs(dy) > 0.1:
                directions.append(math.atan2(dy, dx))
        
        if len(directions) < 2:
            return MovementPattern.STATIONARY
        
        # 方向变化率
        direction_changes = [abs(directions[i] - directions[i-1])
                           for i in range(1, len(directions))]
        avg_direction_change = sum(direction_changes) / len(direction_changes)
        
        # 速度变化
        velocities = []
        for i in range(1, len(deltas)):
            dx1, dy1, t1 = deltas[i-1]
            dx2, dy2, t2 = deltas[i]
            dt = max(t2 - t1, 0.001)
            dist = math.sqrt(dx2**2 + dy2**2)
            velocities.append(dist / dt)
        
        if len(velocities) > 1:
            velocity_trend = velocities[-1] - velocities[0]
            
            if velocity_trend > 10.0:
                return MovementPattern.ACCELERATING
            elif velocity_trend < -10.0:
                return MovementPattern.DECELERATING
        
        # 方向稳定性
        if avg_direction_change < 0.3:  # ~17度
            return MovementPattern.LINEAR
        elif avg_direction_change < 0.8:  # ~46度
            return MovementPattern.CURVED
        else:
            return MovementPattern.JERKY
    
    # ---- 统计 ----
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._lock:
            return {
                "total_movements": self.total_movements,
                "total_clicks": self.total_clicks,
                "total_distance": round(self.total_distance, 2),
                "current_velocity": round(self.get_current_velocity(), 2),
                "button_states": dict(self._button_states),
                "event_buffer_size": len(self._event_buffer),
            }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """虚拟鼠标自测"""
    print("\n[TEST] virtual_mouse.py — 虚拟鼠标（相对运动）")
    
    # T1: 创建虚拟鼠标
    print("  T1: 创建虚拟鼠标")
    vm = VirtualMouse()
    assert not vm.is_button_pressed("left")
    print("  [PASS] 虚拟鼠标创建成功")
    
    # T2: 相对移动
    print("  T2: 相对移动（delta模式）")
    evt1 = vm.move(10, 0)  # 向右移动10单位
    assert evt1.delta_x == 10
    assert evt1.delta_y == 0
    assert evt1.velocity >= 0
    
    evt2 = vm.move(0, -5)  # 向上移动5单位
    assert evt2.delta_x == 0
    assert evt2.delta_y == -5
    print(f"  [PASS] 相对移动: dx={evt1.delta_x}, dy={evt2.delta_y}")
    
    # T3: 按键操作
    print("  T3: 按键操作")
    press_evt = vm.press_button("left")
    assert vm.is_button_pressed("left")
    assert "left" in press_evt.buttons
    
    release_evt = vm.release_button("left")
    assert not vm.is_button_pressed("left")
    assert "left" not in release_evt.buttons
    print("  [PASS] 按键按下/释放正确")
    
    # T4: 点击操作
    print("  T4: 点击操作")
    click_evts = vm.click("right")
    assert len(click_evts) == 2  # press + release
    assert not vm.is_button_pressed("right")
    print(f"  [PASS] 点击生成 {len(click_evts)} 个事件")
    
    # T5: 运动模式识别
    print("  T5: 运动模式识别")
    vm2 = VirtualMouse()
    # 模拟直线运动
    for i in range(5):
        vm2.move(10, 0, timestamp=time.time() + i * 0.01)
    last_evt = vm2.get_recent_events(1)[0]
    assert last_evt.pattern in (MovementPattern.LINEAR, MovementPattern.ACCELERATING,
                                MovementPattern.STATIONARY)
    print(f"  [PASS] 运动模式: {last_evt.pattern.value}")
    
    # T6: 累积运动向量
    print("  T6: 累积运动向量")
    vm3 = VirtualMouse()
    vm3.move(10, 0)
    vm3.move(10, 0)
    vm3.move(10, 0)
    total_dx, total_dy = vm3.get_recent_movement_vector()
    assert total_dx == 30
    assert total_dy == 0
    print(f"  [PASS] 累积运动: ({total_dx}, {total_dy})")
    
    # T7: 速度计算
    print("  T7: 速度计算")
    vm4 = VirtualMouse()
    t0 = time.time()
    vm4.move(100, 0, timestamp=t0)
    vm4.move(100, 0, timestamp=t0 + 0.1)  # 100单位/0.1秒 = 1000单位/秒
    velocity = vm4.get_current_velocity()
    assert velocity > 0
    print(f"  [PASS] 当前速度: {velocity:.2f} 单位/秒")
    
    # T8: 3D游戏场景测试
    print("  T8: 3D游戏场景（视角旋转）")
    vm5 = VirtualMouse()
    # 模拟3D游戏中的视角转动
    evt_left = vm5.move(-50, 0)    # 视角左转
    evt_up = vm5.move(0, -30)      # 视角上仰
    evt_right = vm5.move(50, 0)    # 视角右转
    # 验证：只有delta，无绝对坐标
    assert hasattr(evt_left, 'delta_x')
    assert not hasattr(evt_left, 'x')  # 不应该有绝对坐标
    assert not hasattr(evt_left, 'y')
    print("  [PASS] 3D游戏场景：纯相对运动，无绝对坐标")
    
    # T9: 统计
    print("  T9: 统计接口")
    stats = vm4.get_stats()
    assert "total_movements" in stats
    assert "total_distance" in stats
    print(f"  [PASS] 统计: {stats['total_movements']} 移动, "
          f"{stats['total_distance']:.2f} 总距离")
    
    print("\n  [PASS] virtual_mouse 自测通过 (9 checks)")


if __name__ == "__main__":
    _test()
