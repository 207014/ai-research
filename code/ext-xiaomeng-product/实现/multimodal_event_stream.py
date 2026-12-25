# -*- coding: utf-8 -*-
"""
multimodal_event_stream.py — 多模态原始事件流对齐器（多模态教学基础设施）

功能：
  - 收集多模态原始事件：VoiceEvent, MouseEvent, VisualEvent
  - 按时间窗口对齐事件（例如 ±500ms）
  - 输出 MultimodalSnapshot（时间对齐的多模态快照）
  - 不硬编码"语音命令"解析逻辑

设计原则：
  - 无语义规则：不解析"这是XX"、不识别命令词
  - 纯信号对齐：audio_features + mouse_coords + visual_features
  - 时间戳驱动：滑动窗口内最近邻匹配
  - 供时序关联学习器消费

复用资产：
  - audio_io.py：音频帧（320点/20ms，16kHz）
  - mouse_pointer_tracker.py：MouseEvent
  - visual_learner_v2.py：FrameObjects（对象级视觉特征）
"""

import time
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from collections import deque

__all__ = [
    "VoiceEvent", "VisualEvent", "MultimodalSnapshot",
    "MultimodalEventStream",
]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class VoiceEvent:
    """原始语音事件（无语义解析）"""
    audio_features: np.ndarray    # 音频特征（如 RMS、MFCC、频谱等）
    timestamp: float              # 事件时间戳（秒）
    duration_ms: float = 20.0     # 帧时长（默认 20ms）
    energy: float = 0.0           # 能量（RMS）
    pitch: float = 0.0            # 基频（Hz，0=无音高）
    is_speech: bool = False       # 是否为语音（VAD）
    raw_audio: Optional[np.ndarray] = None  # 原始音频帧（可选）

    def to_dict(self) -> dict:
        return {
            "audio_features": self.audio_features.tolist() if isinstance(self.audio_features, np.ndarray) else list(self.audio_features),
            "timestamp": float(self.timestamp),
            "duration_ms": float(self.duration_ms),
            "energy": float(self.energy),
            "pitch": float(self.pitch),
            "is_speech": bool(self.is_speech),
        }


@dataclass
class VisualEvent:
    """原始视觉事件（无语义标注）"""
    frame_features: np.ndarray    # 帧特征（如 signature_64）
    objects: List[Dict]           # 对象列表（来自 visual_learner_v2）
    timestamp: float              # 帧时间戳
    change_magnitude: float = 0.0 # 帧间变化幅度
    has_motion: bool = False      # 是否含运动
    roi_count: int = 0            # 对象数量
    frame_ref: str = ""          # 不可变 FramePacket 证据引用

    def to_dict(self) -> dict:
        return {
            "frame_features": self.frame_features.tolist() if isinstance(self.frame_features, np.ndarray) else list(self.frame_features),
            "objects": list(self.objects),
            "timestamp": float(self.timestamp),
            "change_magnitude": float(self.change_magnitude),
            "has_motion": bool(self.has_motion),
            "roi_count": int(self.roi_count),
            "frame_ref": self.frame_ref,
        }


@dataclass
class MultimodalSnapshot:
    """时间对齐的多模态快照（原始信号，无语义）"""
    time_window: Tuple[float, float]  # 时间窗口（start, end）
    center_timestamp: float           # 中心时间戳

    # 各模态事件（None = 该模态在此窗口内无事件）
    voice: Optional[VoiceEvent] = None
    mouse: Optional[Any] = None       # 遗留兼容字段
    user_pointer: Optional[Any] = None  # 用户物理鼠标观察（绝对坐标）
    agent_mouse: Optional[Any] = None   # 系统虚拟鼠标动作（相对位移）
    keyboard: Optional[Any] = None    # 系统虚拟键盘动作
    visual: Optional[VisualEvent] = None

    # 对齐质量
    alignment_quality: float = 0.0    # 0-1，时间对齐紧密度
    max_time_delta: float = 0.0       # 最大时间偏差（秒）
    available_modalities: int = 0     # 可用模态数

    # 元数据
    snapshot_id: str = ""
    created_at: float = 0.0

    def to_dict(self) -> dict:
        d = {
            "time_window": list(self.time_window),
            "center_timestamp": float(self.center_timestamp),
            "alignment_quality": float(self.alignment_quality),
            "max_time_delta": float(self.max_time_delta),
            "available_modalities": int(self.available_modalities),
            "snapshot_id": self.snapshot_id,
            "created_at": float(self.created_at),
        }
        if self.voice is not None:
            d["voice"] = self.voice.to_dict()
        if self.mouse is not None:
            d["mouse"] = self.mouse.to_dict() if hasattr(self.mouse, "to_dict") else str(self.mouse)
        if self.user_pointer is not None:
            d["user_pointer"] = self.user_pointer.to_dict() if hasattr(self.user_pointer, "to_dict") else str(self.user_pointer)
        if self.agent_mouse is not None:
            d["agent_mouse"] = self.agent_mouse.to_dict() if hasattr(self.agent_mouse, "to_dict") else str(self.agent_mouse)
        if self.keyboard is not None:
            d["keyboard"] = self.keyboard.to_dict() if hasattr(self.keyboard, "to_dict") else str(self.keyboard)
        if self.visual is not None:
            d["visual"] = self.visual.to_dict()
        return d


# =====================================================================
# 多模态事件流对齐器
# =====================================================================

class MultimodalEventStream:
    """
    多模态原始事件流对齐器。

    工作流程：
      1. 各模态推送原始事件到各自缓冲区
      2. 定期对齐：在时间窗口内匹配最近事件
      3. 输出 MultimodalSnapshot（时间对齐的多模态快照）

    对齐策略：
      - 滑动窗口（默认 ±500ms）
      - 最近邻匹配：选择时间戳最接近窗口中心的事件
      - 容忍缺失模态（部分对齐）

    不做任何语义判断：
      - 不解析"这是XX"
      - 不识别命令词
      - 不判断"教学"vs"非教学"
    """

    def __init__(self, window_size_ms: float = 500.0,
                 max_buffer_size: int = 200,
                 alignment_hz: float = 20.0,
                 monotonic_clock=None):
        """
        Args:
            window_size_ms: 对齐时间窗口（毫秒）
            max_buffer_size: 每模态最大缓冲事件数
            alignment_hz: 对齐频率（Hz）
        """
        self.window_size_s = window_size_ms / 1000.0
        self.max_buffer_size = max_buffer_size
        self.alignment_interval = 1.0 / max(alignment_hz, 1.0)
        self._clock = monotonic_clock or time.monotonic

        # 各模态缓冲区
        self._voice_buffer: deque = deque(maxlen=max_buffer_size)
        self._mouse_buffer: deque = deque(maxlen=max_buffer_size)  # legacy compatibility only
        self._user_pointer_buffer: deque = deque(maxlen=max_buffer_size)
        self._agent_mouse_buffer: deque = deque(maxlen=max_buffer_size)
        self._keyboard_buffer: deque = deque(maxlen=max_buffer_size)
        self._visual_buffer: deque = deque(maxlen=max_buffer_size)

        # 输出快照缓冲
        self._snapshots: deque = deque(maxlen=100)

        # 对齐控制
        self._last_alignment_time = 0.0
        self._snapshot_counter = 0

        # 统计
        self.total_snapshots = 0
        self.total_voice_events = 0
        self.total_mouse_events = 0
        self.total_keyboard_events = 0
        self.total_visual_events = 0

    # ---- 事件推送 ----

    def push_voice(self, voice_event: VoiceEvent):
        """推送语音事件"""
        self._voice_buffer.append(voice_event)
        self.total_voice_events += 1

    @staticmethod
    def _timestamp(event: Any) -> float:
        timestamp = getattr(event, "timestamp", None)
        if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise TypeError("multimodal event must carry a finite timestamp")
        return float(timestamp)

    def push_mouse(self, mouse_event: Any):
        """Push a legacy mixed mouse event; new runtimes must use explicit sources."""
        self._timestamp(mouse_event)
        self._mouse_buffer.append(mouse_event)
        self.total_mouse_events += 1

    def push_user_pointer(self, mouse_event: Any):
        """Push an observed physical pointer event, never an agent control event."""
        if not hasattr(mouse_event, "x") or hasattr(mouse_event, "delta_x"):
            raise TypeError("user_pointer must be an absolute physical pointer event")
        self._timestamp(mouse_event)
        self._user_pointer_buffer.append(mouse_event)

    def push_agent_mouse(self, mouse_event: Any):
        """Push an agent virtual relative-motion event, never physical input."""
        if not hasattr(mouse_event, "delta_x"):
            raise TypeError("agent_mouse must be a relative virtual mouse event")
        self._timestamp(mouse_event)
        self._agent_mouse_buffer.append(mouse_event)

    def push_keyboard(self, keyboard_event: Any):
        """推送键盘事件"""
        self._timestamp(keyboard_event)
        self._keyboard_buffer.append(keyboard_event)
        self.total_keyboard_events += 1

    def push_visual(self, visual_event: VisualEvent):
        """推送视觉事件"""
        self._timestamp(visual_event)
        self._visual_buffer.append(visual_event)
        self.total_visual_events += 1

    # ---- 对齐 ----

    def align(self, center_time: Optional[float] = None,
              force: bool = False) -> Optional[MultimodalSnapshot]:
        """
        执行一次多模态对齐。

        Args:
            center_time: 对齐中心时间（None=当前时间）
            force: 强制对齐（忽略频率限制）

        Returns:
            MultimodalSnapshot 或 None（无可用事件）
        """
        now = self._clock()

        # 频率控制
        if not force and now - self._last_alignment_time < self.alignment_interval:
            return None
        self._last_alignment_time = now

        # 对齐中心时间
        if center_time is None:
            center_time = now

        # 时间窗口
        window_start = center_time - self.window_size_s / 2
        window_end = center_time + self.window_size_s / 2

        # 在窗口内查找各模态最近事件
        voice_event = self._find_nearest_in_window(
            self._voice_buffer, center_time, window_start, window_end
        )
        mouse_event = self._find_nearest_in_window(
            self._mouse_buffer, center_time, window_start, window_end
        )
        user_pointer_event = self._find_nearest_in_window(
            self._user_pointer_buffer, center_time, window_start, window_end
        )
        agent_mouse_event = self._find_nearest_in_window(
            self._agent_mouse_buffer, center_time, window_start, window_end
        )
        keyboard_event = self._find_nearest_in_window(
            self._keyboard_buffer, center_time, window_start, window_end
        )
        visual_event = self._find_nearest_in_window(
            self._visual_buffer, center_time, window_start, window_end
        )

        # 至少需要 1 个模态才有意义
        available = sum([
            voice_event is not None,
            mouse_event is not None,
            user_pointer_event is not None,
            agent_mouse_event is not None,
            keyboard_event is not None,
            visual_event is not None,
        ])
        if available == 0:
            return None

        # 计算对齐质量
        timestamps = []
        if voice_event is not None:
            timestamps.append(voice_event.timestamp)
        if mouse_event is not None:
            timestamps.append(mouse_event.timestamp)
        if user_pointer_event is not None:
            timestamps.append(user_pointer_event.timestamp)
        if agent_mouse_event is not None:
            timestamps.append(agent_mouse_event.timestamp)
        if keyboard_event is not None:
            timestamps.append(keyboard_event.timestamp)
        if visual_event is not None:
            timestamps.append(visual_event.timestamp)

        max_delta = 0.0
        if len(timestamps) > 1:
            max_delta = max(timestamps) - min(timestamps)

        # 对齐质量：1.0 = 完美对齐（<10ms），0.0 = 窗口边界
        alignment_quality = 1.0 - min(1.0, max_delta / self.window_size_s)

        # 创建快照
        self._snapshot_counter += 1
        snapshot = MultimodalSnapshot(
            time_window=(window_start, window_end),
            center_timestamp=center_time,
            voice=voice_event,
            mouse=mouse_event,
            user_pointer=user_pointer_event,
            agent_mouse=agent_mouse_event,
            keyboard=keyboard_event,
            visual=visual_event,
            alignment_quality=alignment_quality,
            max_time_delta=max_delta,
            available_modalities=available,
            snapshot_id=f"snap_{self._snapshot_counter:06d}",
            created_at=now,
        )

        self._snapshots.append(snapshot)
        self.total_snapshots += 1

        return snapshot

    def _find_nearest_in_window(self, buffer: deque, center: float,
                                window_start: float, window_end: float) -> Optional[Any]:
        """在时间窗口内查找最接近中心的事件"""
        if not buffer:
            return None

        best_event = None
        best_distance = float('inf')

        for event in buffer:
            ts = event.timestamp
            if window_start <= ts <= window_end:
                distance = abs(ts - center)
                if distance < best_distance:
                    best_distance = distance
                    best_event = event

        return best_event

    # ---- 批量对齐 ----

    def align_all(self, force: bool = True) -> List[MultimodalSnapshot]:
        """
        对缓冲区内所有事件进行对齐（批量模式）。

        策略：
          - 以最早事件时间为起点
          - 滑动窗口每次前进 window_size/2
          - 直到没有新事件
        """
        snapshots = []

        # 找到所有事件的时间范围
        all_timestamps = []
        for event in self._voice_buffer:
            all_timestamps.append(event.timestamp)
        for event in self._mouse_buffer:
            all_timestamps.append(event.timestamp)
        for event in self._user_pointer_buffer:
            all_timestamps.append(event.timestamp)
        for event in self._agent_mouse_buffer:
            all_timestamps.append(event.timestamp)
        for event in self._keyboard_buffer:
            all_timestamps.append(event.timestamp)
        for event in self._visual_buffer:
            all_timestamps.append(event.timestamp)

        if not all_timestamps:
            return snapshots

        start_time = min(all_timestamps)
        end_time = max(all_timestamps)

        # 滑动窗口对齐
        current_center = start_time + self.window_size_s / 2
        step = self.window_size_s / 2  # 50% 重叠

        while current_center <= end_time + self.window_size_s / 2:
            snapshot = self.align(center_time=current_center, force=True)
            if snapshot is not None and snapshot.available_modalities > 0:
                snapshots.append(snapshot)
            current_center += step

        return snapshots

    # ---- 读取快照 ----

    def get_recent_snapshots(self, n: int = 10) -> List[MultimodalSnapshot]:
        """获取最近 n 个快照"""
        return list(self._snapshots)[-n:]

    def get_snapshots_in_window(self, window_s: float = 5.0) -> List[MultimodalSnapshot]:
        """获取时间窗口内的快照"""
        now = self._clock()
        cutoff = now - window_s
        return [s for s in self._snapshots if s.center_timestamp >= cutoff]

    def clear(self):
        """清空所有缓冲区"""
        self._voice_buffer.clear()
        self._mouse_buffer.clear()
        self._user_pointer_buffer.clear()
        self._agent_mouse_buffer.clear()
        self._keyboard_buffer.clear()
        self._visual_buffer.clear()
        self._snapshots.clear()

    # ---- 统计 ----

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "total_snapshots": self.total_snapshots,
            "total_voice_events": self.total_voice_events,
            "total_mouse_events": self.total_mouse_events,
            "total_user_pointer_events": len(self._user_pointer_buffer),
            "total_agent_mouse_events": len(self._agent_mouse_buffer),
            "total_keyboard_events": self.total_keyboard_events,
            "total_visual_events": self.total_visual_events,
            "buffer_sizes": {
                "voice": len(self._voice_buffer),
                "mouse": len(self._mouse_buffer),
                "keyboard": len(self._keyboard_buffer),
                "visual": len(self._visual_buffer),
            },
            "snapshots_buffered": len(self._snapshots),
        }


# =====================================================================
# 便捷函数：从现有模块创建事件
# =====================================================================

def create_voice_event_from_audio_frame(audio_frame: np.ndarray,
                                        timestamp: float,
                                        sample_rate: int = 16000) -> VoiceEvent:
    """
    从音频帧（audio_io）创建 VoiceEvent。

    Args:
        audio_frame: 音频帧（320点/20ms，float32）
        timestamp: 时间戳
        sample_rate: 采样率（默认 16kHz）
    """
    # 提取基础特征
    energy = float(np.sqrt(np.mean(audio_frame ** 2)))  # RMS
    
    # 简单基频估计（自相关峰值）
    pitch = 0.0
    if energy > 0.01:  # 有能量才估计音高
        autocorr = np.correlate(audio_frame, audio_frame, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        # 查找 80-400Hz 范围内的峰值
        min_lag = sample_rate // 400
        max_lag = sample_rate // 80
        if max_lag < len(autocorr):
            peak_lag = np.argmax(autocorr[min_lag:max_lag]) + min_lag
            if peak_lag > 0:
                pitch = float(sample_rate / peak_lag)
    
    # VAD（简单能量阈值）
    is_speech = energy > 0.02
    
    # 音频特征：简单统计量（可扩展为 MFCC）
    features = np.array([
        energy,
        pitch / 500.0,  # 归一化
        float(np.mean(audio_frame)),
        float(np.std(audio_frame)),
        float(np.max(np.abs(audio_frame))),
    ], dtype=np.float32)
    
    return VoiceEvent(
        audio_features=features,
        timestamp=timestamp,
        duration_ms=20.0,
        energy=energy,
        pitch=pitch,
        is_speech=is_speech,
        raw_audio=audio_frame,
    )


def create_visual_event_from_frame_objects(frame_objects: dict,
                                          timestamp: float,
                                          frame_ref: str = "") -> VisualEvent:
    """
    从 visual_learner_v2 的 FrameObjects 创建 VisualEvent。

    Args:
        frame_objects: FrameObjects.to_dict() 的输出
        timestamp: 时间戳
    """
    signature = frame_objects.get("signature_64", [0.0] * 64)
    features = np.array(signature, dtype=np.float32)
    
    return VisualEvent(
        frame_features=features,
        objects=frame_objects.get("objects", []),
        timestamp=timestamp,
        change_magnitude=frame_objects.get("change_magnitude", 0.0),
        has_motion=frame_objects.get("has_motion", False),
        roi_count=frame_objects.get("roi_count", 0),
        frame_ref=frame_ref,
    )


# =====================================================================
# 自测
# =====================================================================

def _test():
    """多模态事件流自测"""
    print("\n[TEST] multimodal_event_stream.py — 多模态事件流对齐器")

    # T1: 数据结构
    print("  T1: 数据结构")
    voice = VoiceEvent(
        audio_features=np.array([0.1, 0.2, 0.3]),
        timestamp=1.0,
        energy=0.1,
    )
    assert voice.energy == 0.1
    d = voice.to_dict()
    assert d["energy"] == 0.1
    print("  [PASS] VoiceEvent 序列化正确")

    visual = VisualEvent(
        frame_features=np.array([0.5] * 64),
        objects=[{"id": 1, "bbox": [0, 0, 10, 10]}],
        timestamp=1.0,
    )
    assert len(visual.objects) == 1
    d2 = visual.to_dict()
    assert d2["roi_count"] == 0
    print("  [PASS] VisualEvent 序列化正确")

    # T2: 事件流创建
    print("  T2: 事件流创建")
    stream = MultimodalEventStream(window_size_ms=500.0)
    assert stream.window_size_s == 0.5
    print("  [PASS] 事件流创建成功")

    # T3: 推送事件
    print("  T3: 推送事件")
    t0 = time.time()
    
    # 模拟 MouseEvent
    from mouse_pointer_tracker import MouseEvent
    mouse = MouseEvent(x=100.0, y=200.0, button_state=0, timestamp=t0)
    
    stream.push_voice(voice)
    stream.push_mouse(mouse)
    stream.push_visual(visual)
    
    stats = stream.get_stats()
    assert stats["total_voice_events"] == 1
    assert stats["total_mouse_events"] == 1
    assert stats["total_visual_events"] == 1
    print(f"  [PASS] 推送 {stats['total_voice_events']} voice, "
          f"{stats['total_mouse_events']} mouse, "
          f"{stats['total_visual_events']} visual")

    # T4: 对齐（3 模态同时）
    print("  T4: 完美对齐（3 模态，<1ms 差）")
    stream2 = MultimodalEventStream(window_size_ms=500.0)
    t1 = time.time()
    
    voice1 = VoiceEvent(audio_features=np.array([0.2] * 5), timestamp=t1, energy=0.2)
    mouse1 = MouseEvent(x=150.0, y=250.0, button_state=1, timestamp=t1)
    visual1 = VisualEvent(frame_features=np.array([0.6] * 64), objects=[], timestamp=t1)
    
    stream2.push_voice(voice1)
    stream2.push_mouse(mouse1)
    stream2.push_visual(visual1)
    
    snapshot = stream2.align(center_time=t1, force=True)
    assert snapshot is not None
    assert snapshot.available_modalities == 3
    assert snapshot.voice is not None
    assert snapshot.mouse is not None
    assert snapshot.visual is not None
    assert snapshot.max_time_delta < 0.01  # <10ms
    assert snapshot.alignment_quality > 0.95  # 接近完美对齐
    print(f"  [PASS] 对齐成功: {snapshot.available_modalities} 模态, "
          f"质量={snapshot.alignment_quality:.3f}, "
          f"最大偏差={snapshot.max_time_delta*1000:.1f}ms")

    # T5: 部分对齐（缺失模态）
    print("  T5: 部分对齐（缺失 mouse）")
    stream3 = MultimodalEventStream(window_size_ms=500.0)
    t2 = time.time()
    
    voice2 = VoiceEvent(audio_features=np.array([0.3] * 5), timestamp=t2, energy=0.3)
    visual2 = VisualEvent(frame_features=np.array([0.7] * 64), objects=[], timestamp=t2)
    
    stream3.push_voice(voice2)
    stream3.push_visual(visual2)
    
    snapshot2 = stream3.align(center_time=t2, force=True)
    assert snapshot2 is not None
    assert snapshot2.available_modalities == 2
    assert snapshot2.mouse is None
    print(f"  [PASS] 部分对齐: {snapshot2.available_modalities} 模态（缺 mouse）")

    # T6: 时间偏移对齐
    print("  T6: 时间偏移对齐（voice 在 t, mouse 在 t+0.1）")
    stream4 = MultimodalEventStream(window_size_ms=500.0)
    t3 = time.time()
    
    voice3 = VoiceEvent(audio_features=np.array([0.4] * 5), timestamp=t3, energy=0.4)
    mouse3 = MouseEvent(x=200.0, y=300.0, button_state=0, timestamp=t3 + 0.1)
    
    stream4.push_voice(voice3)
    stream4.push_mouse(mouse3)
    
    snapshot3 = stream4.align(center_time=t3 + 0.05, force=True)  # 中心在两者之间
    assert snapshot3 is not None
    assert snapshot3.available_modalities == 2
    assert abs(snapshot3.max_time_delta - 0.1) < 0.01  # 100ms 偏差
    assert snapshot3.alignment_quality < 1.0  # 非完美对齐
    print(f"  [PASS] 时间偏移对齐: 偏差={snapshot3.max_time_delta*1000:.1f}ms, "
          f"质量={snapshot3.alignment_quality:.3f}")

    # T7: 批量对齐
    print("  T7: 批量对齐")
    stream5 = MultimodalEventStream(window_size_ms=200.0)
    base_t = time.time()
    
    # 推送一系列事件
    for i in range(5):
        t = base_t + i * 0.1
        stream5.push_voice(VoiceEvent(audio_features=np.array([float(i)] * 5), timestamp=t, energy=0.1))
        stream5.push_mouse(MouseEvent(x=float(i * 10), y=float(i * 10), button_state=0, timestamp=t))
    
    snapshots = stream5.align_all()
    assert len(snapshots) > 0
    print(f"  [PASS] 批量对齐: 生成 {len(snapshots)} 个快照")

    # T8: 便捷函数
    print("  T8: 便捷函数（audio_frame → VoiceEvent）")
    audio_frame = np.random.randn(320).astype(np.float32) * 0.1
    voice_ev = create_voice_event_from_audio_frame(audio_frame, time.time())
    assert voice_ev.energy >= 0
    assert len(voice_ev.audio_features) == 5
    print(f"  [PASS] 从 audio_frame 创建: energy={voice_ev.energy:.4f}, "
          f"pitch={voice_ev.pitch:.1f}Hz")

    # T9: 快照读取
    print("  T9: 快照读取接口")
    recent = stream5.get_recent_snapshots(n=3)
    assert len(recent) <= 3
    print(f"  [PASS] 读取最近 {len(recent)} 个快照")

    print("\n  [PASS] multimodal_event_stream 自测通过 (9 checks)")


if __name__ == "__main__":
    _test()
