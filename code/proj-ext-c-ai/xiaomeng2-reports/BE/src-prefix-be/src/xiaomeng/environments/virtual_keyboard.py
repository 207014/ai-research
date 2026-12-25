# -*- coding: utf-8 -*-
"""
virtual_keyboard.py — 虚拟键盘（隔离真实键盘）

功能：
  - 虚拟键盘状态机（独立于物理键盘）
  - 108键标准布局（字母、数字、符号、功能键、方向键、小键盘）
  - 每个键的状态：released/pressed/held
  - 按键序列缓冲区（最近N次按键）
  - 修饰键状态（Shift/Ctrl/Alt/Win）

设计原则：
  - 完全隔离真实键盘：不监听物理键盘输入
  - 系统的键盘动作全部走虚拟键盘
  - 真实键盘只给用户自己用
  - 纯时序学习，不硬编码键位语义
"""

import time
import threading
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Callable, Any
from collections import deque
from enum import Enum

__all__ = ["VirtualKeyboard", "VirtualKeyEvent", "KeyState", "KeyCode"]


# =====================================================================
# 枚举定义
# =====================================================================

class KeyState(Enum):
    """键状态"""
    RELEASED = "released"
    PRESSED = "pressed"
    HELD = "held"


class KeyCode(Enum):
    """标准键位编码（108键布局）"""
    # 字母键（26个）
    A = 0x41; B = 0x42; C = 0x43; D = 0x44; E = 0x45; F = 0x46; G = 0x47
    H = 0x48; I = 0x49; J = 0x4A; K = 0x4B; L = 0x4C; M = 0x4D; N = 0x4E
    O = 0x4F; P = 0x50; Q = 0x51; R = 0x52; S = 0x53; T = 0x54; U = 0x55
    V = 0x56; W = 0x57; X = 0x58; Y = 0x59; Z = 0x5A
    
    # 数字键（10个）
    NUM_0 = 0x30; NUM_1 = 0x31; NUM_2 = 0x32; NUM_3 = 0x33; NUM_4 = 0x34
    NUM_5 = 0x35; NUM_6 = 0x36; NUM_7 = 0x37; NUM_8 = 0x38; NUM_9 = 0x39
    
    # 功能键（12个）
    F1 = 0x70; F2 = 0x71; F3 = 0x72; F4 = 0x73; F5 = 0x74; F6 = 0x75
    F7 = 0x76; F8 = 0x77; F9 = 0x78; F10 = 0x79; F11 = 0x7A; F12 = 0x7B
    
    # 修饰键（8个）
    SHIFT_L = 0xA0; SHIFT_R = 0xA1
    CTRL_L = 0xA2; CTRL_R = 0xA3
    ALT_L = 0xA4; ALT_R = 0xA5
    WIN_L = 0x5B; WIN_R = 0x5C
    
    # 特殊键（14个）
    SPACE = 0x20; ENTER = 0x0D; TAB = 0x09; BACKSPACE = 0x08
    ESC = 0x1B; CAPS_LOCK = 0x14; DELETE = 0x2E; INSERT = 0x2D
    HOME = 0x24; END = 0x23; PAGE_UP = 0x21; PAGE_DOWN = 0x22
    PRINT_SCREEN = 0x2C; PAUSE = 0x13
    
    # 方向键（4个）
    UP = 0x26; DOWN = 0x28; LEFT = 0x25; RIGHT = 0x27
    
    # 小键盘（17个）
    NUMPAD_0 = 0x60; NUMPAD_1 = 0x61; NUMPAD_2 = 0x62; NUMPAD_3 = 0x63
    NUMPAD_4 = 0x64; NUMPAD_5 = 0x65; NUMPAD_6 = 0x66; NUMPAD_7 = 0x67
    NUMPAD_8 = 0x68; NUMPAD_9 = 0x69
    NUMPAD_MULTIPLY = 0x6A; NUMPAD_ADD = 0x6B; NUMPAD_SEPARATOR = 0x6C
    NUMPAD_SUBTRACT = 0x6D; NUMPAD_DECIMAL = 0x6E; NUMPAD_DIVIDE = 0x6F
    NUM_LOCK = 0x90
    
    # 符号键（17个）
    MINUS = 0xBD; EQUAL = 0xBB; BRACKET_LEFT = 0xDB; BRACKET_RIGHT = 0xDD
    BACKSLASH = 0xDC; SEMICOLON = 0xBA; QUOTE = 0xDE; COMMA = 0xBC
    PERIOD = 0xBE; SLASH = 0xBF; BACKTICK = 0xC0
    SCROLL_LOCK = 0x91; CONTEXT_MENU = 0x5D
    VOLUME_MUTE = 0xAD; VOLUME_DOWN = 0xAE; VOLUME_UP = 0xAF
    MEDIA_PLAY_PAUSE = 0xB3


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class VirtualKeyEvent:
    """虚拟键盘事件（纯信号，无语义）"""
    key_code: int                 # 键码（KeyCode.value）
    key_name: str                 # 键名（KeyCode.name）
    state: KeyState               # 键状态（pressed/released/held）
    modifiers: Dict[str, bool]    # 修饰键状态 {shift, ctrl, alt, win}
    timestamp: float              # 事件时间戳（秒）
    sequence_id: int = 0          # 序列号（用于追踪按键顺序）
    hold_duration: float = 0.0    # 按住时长（秒，仅held状态）
    
    def to_dict(self) -> dict:
        return {
            "key_code": int(self.key_code),
            "key_name": str(self.key_name),
            "state": self.state.value,
            "modifiers": dict(self.modifiers),
            "timestamp": float(self.timestamp),
            "sequence_id": int(self.sequence_id),
            "hold_duration": float(self.hold_duration),
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "VirtualKeyEvent":
        return cls(
            key_code=int(d.get("key_code", 0)),
            key_name=str(d.get("key_name", "")),
            state=KeyState(d.get("state", "released")),
            modifiers=dict(d.get("modifiers", {})),
            timestamp=float(d.get("timestamp", 0.0)),
            sequence_id=int(d.get("sequence_id", 0)),
            hold_duration=float(d.get("hold_duration", 0.0)),
        )


# =====================================================================
# 虚拟键盘
# =====================================================================

class VirtualKeyboard:
    """
    虚拟键盘状态机（独立于物理键盘）。
    
    核心能力：
      1. 108键标准布局状态管理
      2. 修饰键状态追踪（Shift/Ctrl/Alt/Win）
      3. 按键序列缓冲区（最近N次按键）
      4. 键盘事件生成器（VirtualKeyEvent）
      5. 完全隔离真实键盘（不监听物理输入）
    
    工作模式：
      - 系统通过 press_key()/release_key() 触发虚拟按键
      - 生成 VirtualKeyEvent 推入事件流
      - 不触发真实键盘输入（用户打字不受影响）
    """
    
    def __init__(self, buffer_size: int = 200,
                 hold_threshold_s: float = 0.5):
        """
        Args:
            buffer_size: 按键序列缓冲区大小
            hold_threshold_s: 按键持续多久视为"held"状态（秒）
        """
        self.buffer_size = buffer_size
        self.hold_threshold = hold_threshold_s
        
        # 108键状态表 {key_code: (state, press_time)}
        self._key_states: Dict[int, tuple] = {}
        self._init_key_states()
        
        # 修饰键状态
        self._modifiers = {
            "shift": False,
            "ctrl": False,
            "alt": False,
            "win": False,
        }
        
        # 按键序列缓冲区
        self._event_buffer: deque = deque(maxlen=buffer_size)
        self._sequence_counter = 0
        
        # 回调
        self._callbacks: List[Callable[[VirtualKeyEvent], None]] = []
        
        # 统计
        self.total_key_presses = 0
        self.total_key_releases = 0
        
        # 线程锁
        self._lock = threading.Lock()
    
    def _init_key_states(self):
        """初始化所有键状态为 released"""
        for key in KeyCode:
            self._key_states[key.value] = (KeyState.RELEASED, 0.0)
    
    # ---- 按键操作 ----
    
    def press_key(self, key_code: int, timestamp: Optional[float] = None) -> VirtualKeyEvent:
        """
        按下键（从 released → pressed）。
        
        Args:
            key_code: 键码（KeyCode.value）
            timestamp: 时间戳（None=当前时间）
        
        Returns:
            VirtualKeyEvent（pressed状态）
        """
        now = timestamp if timestamp is not None else time.time()
        
        with self._lock:
            # 检查键是否已按下
            current_state, press_time = self._key_states.get(key_code, (KeyState.RELEASED, 0.0))
            if current_state != KeyState.RELEASED:
                # 已经按下，忽略重复按下
                return None
            
            # 更新状态
            self._key_states[key_code] = (KeyState.PRESSED, now)
            
            # 更新修饰键状态
            self._update_modifiers(key_code, True)
            
            # 创建事件
            event = self._create_event(key_code, KeyState.PRESSED, now)
            self._push_event(event)
            
            self.total_key_presses += 1
            
            return event
    
    def release_key(self, key_code: int, timestamp: Optional[float] = None) -> VirtualKeyEvent:
        """
        释放键（从 pressed/held → released）。
        
        Args:
            key_code: 键码（KeyCode.value）
            timestamp: 时间戳（None=当前时间）
        
        Returns:
            VirtualKeyEvent（released状态）
        """
        now = timestamp if timestamp is not None else time.time()
        
        with self._lock:
            # 检查键是否按下
            current_state, press_time = self._key_states.get(key_code, (KeyState.RELEASED, 0.0))
            if current_state == KeyState.RELEASED:
                # 未按下，忽略释放
                return None
            
            # 计算按住时长
            hold_duration = now - press_time
            
            # 更新状态
            self._key_states[key_code] = (KeyState.RELEASED, 0.0)
            
            # 更新修饰键状态
            self._update_modifiers(key_code, False)
            
            # 创建事件
            event = self._create_event(key_code, KeyState.RELEASED, now, hold_duration)
            self._push_event(event)
            
            self.total_key_releases += 1
            
            return event
    
    def tap_key(self, key_code: int, hold_ms: float = 50.0) -> List[VirtualKeyEvent]:
        """
        快速点击键（press + release）。
        
        Args:
            key_code: 键码（KeyCode.value）
            hold_ms: 按住时长（毫秒）
        
        Returns:
            [press_event, release_event]
        """
        now = time.time()
        press_event = self.press_key(key_code, timestamp=now)
        release_time = now + hold_ms / 1000.0
        release_event = self.release_key(key_code, timestamp=release_time)
        
        return [e for e in [press_event, release_event] if e is not None]
    
    def press_combo(self, key_codes: List[int], hold_ms: float = 50.0) -> List[VirtualKeyEvent]:
        """
        按组合键（例如 Ctrl+C）。
        
        Args:
            key_codes: 键码列表（按顺序按下）
            hold_ms: 按住时长（毫秒）
        
        Returns:
            事件列表（所有 press + 所有 release）
        """
        now = time.time()
        events = []
        
        # 按顺序按下
        for i, kc in enumerate(key_codes):
            t = now + i * 0.001  # 每个键间隔1ms
            evt = self.press_key(kc, timestamp=t)
            if evt:
                events.append(evt)
        
        # 按逆序释放
        release_start = now + hold_ms / 1000.0
        for i, kc in enumerate(reversed(key_codes)):
            t = release_start + i * 0.001
            evt = self.release_key(kc, timestamp=t)
            if evt:
                events.append(evt)
        
        return events
    
    # ---- 状态查询 ----
    
    def get_key_state(self, key_code: int) -> KeyState:
        """获取键状态"""
        with self._lock:
            state, press_time = self._key_states.get(key_code, (KeyState.RELEASED, 0.0))
            
            # 检查是否应该是 held 状态
            if state == KeyState.PRESSED and press_time > 0:
                if time.time() - press_time >= self.hold_threshold:
                    return KeyState.HELD
            
            return state
    
    def is_key_pressed(self, key_code: int) -> bool:
        """检查键是否按下（pressed或held）"""
        state = self.get_key_state(key_code)
        return state in (KeyState.PRESSED, KeyState.HELD)
    
    def get_modifiers(self) -> Dict[str, bool]:
        """获取修饰键状态"""
        with self._lock:
            return dict(self._modifiers)
    
    def get_pressed_keys(self) -> List[int]:
        """获取所有按下的键"""
        with self._lock:
            return [kc for kc, (state, _) in self._key_states.items()
                    if state != KeyState.RELEASED]
    
    # ---- 事件管理 ----
    
    def register_callback(self, callback: Callable[[VirtualKeyEvent], None]):
        """注册事件回调"""
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)
    
    def unregister_callback(self, callback: Callable[[VirtualKeyEvent], None]):
        """注销事件回调"""
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)
    
    def get_recent_events(self, n: int = 10) -> List[VirtualKeyEvent]:
        """获取最近 n 个事件"""
        with self._lock:
            return list(self._event_buffer)[-n:]
    
    def get_events_in_window(self, window_s: float = 1.0) -> List[VirtualKeyEvent]:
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
        """重置所有键状态（释放所有按下的键）"""
        with self._lock:
            now = time.time()
            for kc in list(self._key_states.keys()):
                state, _ = self._key_states[kc]
                if state != KeyState.RELEASED:
                    self.release_key(kc, timestamp=now)
    
    # ---- 内部实现 ----
    
    def _create_event(self, key_code: int, state: KeyState,
                     timestamp: float, hold_duration: float = 0.0) -> VirtualKeyEvent:
        """创建键盘事件"""
        # 查找键名
        key_name = self._get_key_name(key_code)
        
        # 序列号
        self._sequence_counter += 1
        
        # 创建事件
        event = VirtualKeyEvent(
            key_code=key_code,
            key_name=key_name,
            state=state,
            modifiers=dict(self._modifiers),
            timestamp=timestamp,
            sequence_id=self._sequence_counter,
            hold_duration=hold_duration,
        )
        
        return event
    
    def _push_event(self, event: VirtualKeyEvent):
        """推送事件到缓冲区并触发回调"""
        self._event_buffer.append(event)
        
        # 触发回调
        for cb in self._callbacks:
            try:
                cb(event)
            except Exception:
                pass  # 忽略回调异常
    
    def _get_key_name(self, key_code: int) -> str:
        """根据键码获取键名"""
        for key in KeyCode:
            if key.value == key_code:
                return key.name
        return f"UNKNOWN_{key_code:04X}"
    
    def _update_modifiers(self, key_code: int, pressed: bool):
        """更新修饰键状态"""
        if key_code in (KeyCode.SHIFT_L.value, KeyCode.SHIFT_R.value):
            self._modifiers["shift"] = pressed
        elif key_code in (KeyCode.CTRL_L.value, KeyCode.CTRL_R.value):
            self._modifiers["ctrl"] = pressed
        elif key_code in (KeyCode.ALT_L.value, KeyCode.ALT_R.value):
            self._modifiers["alt"] = pressed
        elif key_code in (KeyCode.WIN_L.value, KeyCode.WIN_R.value):
            self._modifiers["win"] = pressed
    
    # ---- 统计 ----
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._lock:
            return {
                "total_key_presses": self.total_key_presses,
                "total_key_releases": self.total_key_releases,
                "pressed_keys_count": len(self.get_pressed_keys()),
                "event_buffer_size": len(self._event_buffer),
                "modifiers": dict(self._modifiers),
            }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """虚拟键盘自测"""
    print("\n[TEST] virtual_keyboard.py — 虚拟键盘")
    
    # T1: 创建虚拟键盘
    print("  T1: 创建虚拟键盘")
    vk = VirtualKeyboard()
    assert vk.buffer_size == 200
    assert not vk.is_key_pressed(KeyCode.A.value)
    print("  [PASS] 虚拟键盘创建成功")
    
    # T2: 单键按下/释放
    print("  T2: 单键按下/释放")
    press_evt = vk.press_key(KeyCode.A.value)
    assert press_evt is not None
    assert press_evt.state == KeyState.PRESSED
    assert press_evt.key_name == "A"
    assert vk.is_key_pressed(KeyCode.A.value)
    
    release_evt = vk.release_key(KeyCode.A.value)
    assert release_evt is not None
    assert release_evt.state == KeyState.RELEASED
    assert not vk.is_key_pressed(KeyCode.A.value)
    print("  [PASS] 单键按下/释放正确")
    
    # T3: 组合键
    print("  T3: 组合键（Ctrl+C）")
    events = vk.press_combo([KeyCode.CTRL_L.value, KeyCode.C.value])
    assert len(events) == 4  # 2 press + 2 release
    assert not vk.is_key_pressed(KeyCode.CTRL_L.value)
    assert not vk.is_key_pressed(KeyCode.C.value)
    print(f"  [PASS] 组合键生成 {len(events)} 个事件")
    
    # T4: 修饰键状态
    print("  T4: 修饰键状态")
    vk.press_key(KeyCode.SHIFT_L.value)
    mods = vk.get_modifiers()
    assert mods["shift"] is True
    vk.release_key(KeyCode.SHIFT_L.value)
    mods = vk.get_modifiers()
    assert mods["shift"] is False
    print("  [PASS] 修饰键状态追踪正确")
    
    # T5: 事件缓冲区
    print("  T5: 事件缓冲区")
    vk.clear_events()
    vk.tap_key(KeyCode.SPACE.value)
    events = vk.get_recent_events(10)
    assert len(events) >= 2
    print(f"  [PASS] 事件缓冲区: {len(events)} 个事件")
    
    # T6: 回调注册
    print("  T6: 回调注册")
    received = []
    def test_cb(evt):
        received.append(evt)
    
    vk.register_callback(test_cb)
    vk.tap_key(KeyCode.ENTER.value)
    assert len(received) >= 2
    vk.unregister_callback(test_cb)
    print(f"  [PASS] 回调接收 {len(received)} 个事件")
    
    # T7: 统计
    print("  T7: 统计接口")
    stats = vk.get_stats()
    assert "total_key_presses" in stats
    assert "modifiers" in stats
    print(f"  [PASS] 统计: {stats['total_key_presses']} 按键")
    
    # T8: 重置
    print("  T8: 重置")
    vk.press_key(KeyCode.A.value)
    vk.press_key(KeyCode.B.value)
    assert len(vk.get_pressed_keys()) == 2
    vk.reset()
    assert len(vk.get_pressed_keys()) == 0
    print("  [PASS] 重置成功")
    
    print("\n  [PASS] virtual_keyboard 自测通过 (8 checks)")


if __name__ == "__main__":
    _test()
