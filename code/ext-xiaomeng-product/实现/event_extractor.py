# -*- coding: utf-8 -*-
"""
event_extractor.py — 多感官事件对齐器（J51）

Step 14 实时学习通道：
  - 输入：声音事件(J52) + 视觉变化(J01/J04) + 操作记录(J26) + 发声反馈(J54)
  - 输出：多感官对齐事件(J51) → observational_learner / video_learner /
          realtime_causal / schema_lib / memory
  - 对齐误差 >16ms 时标记 unaligned + 记录同步残差
  - 频率：10-30Hz（事件驱动）

设计：
  - 时间戳驱动的多模态对齐：各通道事件按到达时间放入滑动窗口
  - 对齐策略：贪心最近邻匹配（时间戳距离最小化）
  - 支持缺失模态（部分对齐）
  - 同步残差以 RMS 时差报告对齐质量

接线：
  IN:  J52（SoundEvent — 声音分类）
       J04（FeatureMap — 视觉特征变化）
       J26（ActionPrimitive — 操作记录）
       J54（VocalFeedback — 发声反馈）
  OUT: J51（MultiSensoryEvent — 多感官对齐事件）

验收：
  - 完美对齐：各模态时间戳差 < 1ms → 标记 aligned
  - 含延迟对齐：最大差 10ms → 仍 aligned
  - 超限对齐：最大差 > 16ms → 标记 unaligned + 同步残差
  - 含缺失模态：missing_modalities 列表正确
"""

import time
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Any
from collections import deque
from collections.abc import Mapping
from enum import Enum


# =====================================================================
# 全局常量
# =====================================================================

ALIGNMENT_TOLERANCE_MS = 16.0     # 对齐容差（>16ms 标记 unaligned）
ALIGNMENT_TOLERANCE_S = ALIGNMENT_TOLERANCE_MS / 1000.0
WINDOW_SIZE_S = 0.5               # 滑动窗口大小（500ms）
MAX_EVENTS_PER_MODALITY = 50      # 每模态事件缓冲上限
MIN_EVENTS_FOR_ALIGNMENT = 2      # 至少 2 个模态才能对齐
OUTPUT_FREQUENCY_HZ = 20          # 输出频率（默认 20Hz）
CLEANUP_INTERVAL_S = 5.0          # 清理过期事件间隔


class AlignmentStatus(Enum):
    """对齐状态"""
    ALIGNED = "aligned"
    UNALIGNED = "unaligned"
    PARTIAL = "partial"            # 部分对齐（至少缺一个模态）


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class VocalFeedback:
    """J54 发声反馈（TTS 回放/用户发声反馈）"""
    vocal_type: str                # "tts_playback" | "user_utterance" | "barge_in"
    content: str                   # 文本内容（如有）
    timestamp: float               # 发声时间戳
    duration_ms: float = 0.0       # 发声持续时间（ms）
    confidence: float = 0.0        # ASR 置信度（若有）
    is_active: bool = True         # 是否正在发声

    def to_dict(self) -> dict:
        return {
            "vocal_type": self.vocal_type,
            "content": self.content,
            "timestamp": self.timestamp,
            "duration_ms": self.duration_ms,
            "confidence": self.confidence,
            "is_active": self.is_active,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VocalFeedback":
        return cls(
            vocal_type=d.get("vocal_type", "unknown"),
            content=d.get("content", ""),
            timestamp=d.get("timestamp", 0.0),
            duration_ms=d.get("duration_ms", 0.0),
            confidence=d.get("confidence", 0.0),
            is_active=d.get("is_active", True),
        )


@dataclass
class VisualChange:
    """J01/J04 视觉变化摘要（对齐用投影）"""
    frame_id: int                  # 帧 ID
    timestamp: float               # 帧时间戳
    change_magnitude: float        # 变化幅度（0-1）
    has_motion: bool = False       # 是否含运动
    roi_count: int = 0             # 感兴趣区域数
    dominant_motion: tuple = (0.0, 0.0)  # 主导运动 (dx, dy)

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "change_magnitude": self.change_magnitude,
            "has_motion": self.has_motion,
            "roi_count": self.roi_count,
            "dominant_motion": list(self.dominant_motion),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VisualChange":
        dm = d.get("dominant_motion", [0.0, 0.0])
        return cls(
            frame_id=d.get("frame_id", 0),
            timestamp=d.get("timestamp", 0.0),
            change_magnitude=d.get("change_magnitude", 0.0),
            has_motion=d.get("has_motion", False),
            roi_count=d.get("roi_count", 0),
            dominant_motion=tuple(dm),
        )


@dataclass
class ActionRecord:
    """J26 动作记录投影（对齐用）"""
    action_type: str               # click|drag|type_text|hotkey|scroll|turn|move|...
    timestamp: float               # 动作时间戳
    target_desc: str = ""          # 目标描述
    effect_delay_ms: float = 0.0   # 预期生效延迟

    def to_dict(self) -> dict:
        return {
            "action_type": self.action_type,
            "timestamp": self.timestamp,
            "target_desc": self.target_desc,
            "effect_delay_ms": self.effect_delay_ms,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ActionRecord":
        return cls(
            action_type=d.get("action_type", ""),
            timestamp=d.get("timestamp", 0.0),
            target_desc=d.get("target_desc", ""),
            effect_delay_ms=d.get("effect_delay_ms", 0.0),
        )


@dataclass
class MultiSensoryEvent:
    """J51 多感官对齐事件（Step 14 实时学习通道核心数据结构）"""

    event_id: str                  # 事件唯一标识
    timestamp: float               # 事件聚合时间戳（各模态中心时间）
    alignment_status: str          # "aligned" | "unaligned" | "partial"

    # 各模态数据（None = 该模态未参与对齐）
    sound_event: Optional[Any] = None       # J52
    visual_change: Optional[Any] = None     # J04 投影
    action_record: Optional[Any] = None     # J26 投影
    vocal_feedback: Optional[Any] = None    # J54

    # 同步残差（各模态时间戳相对于事件时间戳的偏移秒数）
    sync_residuals: dict = field(default_factory=dict)

    # 缺失模态列表
    missing_modalities: list = field(default_factory=list)

    # 对齐质量
    max_sync_error_s: float = 0.0
    rms_sync_error_s: float = 0.0

    # 元数据
    source_modalities: int = 0     # 参与对齐的模态数
    created_at: float = 0.0        # 创建时间

    def to_dict(self) -> dict:
        """序列化为 dict"""
        d = {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "alignment_status": self.alignment_status,
            "sync_residuals": dict(self.sync_residuals),
            "missing_modalities": list(self.missing_modalities),
            "max_sync_error_s": self.max_sync_error_s,
            "rms_sync_error_s": self.rms_sync_error_s,
            "source_modalities": self.source_modalities,
            "created_at": self.created_at,
        }
        if self.sound_event is not None:
            d["sound_event"] = self.sound_event if isinstance(self.sound_event, dict) \
                else self.sound_event.to_dict() if hasattr(self.sound_event, "to_dict") \
                else str(self.sound_event)
        if self.visual_change is not None:
            d["visual_change"] = self.visual_change if isinstance(self.visual_change, dict) \
                else self.visual_change.to_dict() if hasattr(self.visual_change, "to_dict") \
                else str(self.visual_change)
        if self.action_record is not None:
            d["action_record"] = self.action_record if isinstance(self.action_record, dict) \
                else self.action_record.to_dict() if hasattr(self.action_record, "to_dict") \
                else str(self.action_record)
        if self.vocal_feedback is not None:
            d["vocal_feedback"] = self.vocal_feedback if isinstance(self.vocal_feedback, dict) \
                else self.vocal_feedback.to_dict() if hasattr(self.vocal_feedback, "to_dict") \
                else str(self.vocal_feedback)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "MultiSensoryEvent":
        """从 dict 反序列化"""
        return cls(
            event_id=d.get("event_id", ""),
            timestamp=d.get("timestamp", 0.0),
            alignment_status=d.get("alignment_status", "partial"),
            sync_residuals=d.get("sync_residuals", {}),
            missing_modalities=d.get("missing_modalities", []),
            max_sync_error_s=d.get("max_sync_error_s", 0.0),
            rms_sync_error_s=d.get("rms_sync_error_s", 0.0),
            source_modalities=d.get("source_modalities", 0),
            created_at=d.get("created_at", 0.0),
        )


# =====================================================================
# 多感官事件对齐器
# =====================================================================

class EventExtractor:
    """
    多感官事件对齐器（J51 接线点）

    滑动窗口 + 贪心时间最近邻对齐：

    1. 各模态事件推入各自的环形缓冲区
    2. 定期（~20Hz）尝试对齐：从各模态缓冲区取最近事件
    3. 时间戳中位数作为事件时间 → 计算各模态同步残差
    4. max_sync_error > 16ms → unaligned
    5. 缺失 ≥1 模态 → partial

    频率控制：事件驱动（模态缓冲区有数据时才触发对齐）
    """

    def __init__(self, tolerance_ms: float = ALIGNMENT_TOLERANCE_MS,
                 window_size_s: float = WINDOW_SIZE_S,
                 output_hz: float = OUTPUT_FREQUENCY_HZ):
        self.tolerance_s = tolerance_ms / 1000.0
        self.window_size_s = window_size_s
        self.output_interval_s = 1.0 / max(output_hz, 1.0)

        # 各模态环形缓冲区
        self._sound_buffer: deque = deque(maxlen=MAX_EVENTS_PER_MODALITY)
        self._visual_buffer: deque = deque(maxlen=MAX_EVENTS_PER_MODALITY)
        self._action_buffer: deque = deque(maxlen=MAX_EVENTS_PER_MODALITY)
        self._vocal_buffer: deque = deque(maxlen=MAX_EVENTS_PER_MODALITY)

        # 事件计数器
        self._event_counter = 0
        self._last_output_time = 0.0
        self._last_cleanup_time = time.time()

        # 统计
        self.total_aligned = 0
        self.total_unaligned = 0
        self.total_partial = 0
        self.total_events = 0

    # ---- 模态数据注入 ----

    @staticmethod
    def _resolve_timestamp(obj: Any, timestamp: Optional[float]) -> float:
        """Resolve an explicit timestamp or read it from the event object."""
        if timestamp:
            return timestamp
        if isinstance(obj, Mapping):
            return obj.get("timestamp", time.time())
        return getattr(obj, "timestamp", time.time())

    def feed_sound(self, sound_event: Any, timestamp: Optional[float] = None):
        """注入 J52 声音事件"""
        ts = self._resolve_timestamp(sound_event, timestamp)
        self._sound_buffer.append((ts, sound_event))

    def feed_visual(self, visual_change: Any, timestamp: Optional[float] = None):
        """注入 J04 视觉变化"""
        ts = self._resolve_timestamp(visual_change, timestamp)
        self._visual_buffer.append((ts, visual_change))

    def feed_action(self, action_record: Any, timestamp: Optional[float] = None):
        """注入 J26 操作记录"""
        ts = self._resolve_timestamp(action_record, timestamp)
        self._action_buffer.append((ts, action_record))

    def feed_vocal(self, vocal_feedback: Any, timestamp: Optional[float] = None):
        """注入 J54 发声反馈"""
        ts = self._resolve_timestamp(vocal_feedback, timestamp)
        self._vocal_buffer.append((ts, vocal_feedback))

    # ---- 对齐核心 ----

    def align(self, force: bool = False) -> Optional[MultiSensoryEvent]:
        """
        执行一次多感官对齐

        Args:
            force: 强制对齐（忽略时间间隔）

        Returns:
            MultiSensoryEvent 或 None（无可用事件）
        """
        now = time.time()

        # 频率控制
        if not force and now - self._last_output_time < self.output_interval_s:
            return None
        self._last_output_time = now

        # 定期清理过期事件
        if now - self._last_cleanup_time > CLEANUP_INTERVAL_S:
            self._cleanup_expired(now)
            self._last_cleanup_time = now

        # 从各缓冲区取最近事件
        events = {}
        buffers = [
            ("sound", self._sound_buffer),
            ("visual", self._visual_buffer),
            ("action", self._action_buffer),
            ("vocal", self._vocal_buffer),
        ]

        for name, buf in buffers:
            if buf:
                events[name] = buf[-1]  # (timestamp, data)
            else:
                events[name] = None

        # 至少 2 个模态才有意义
        available = {k: v for k, v in events.items() if v is not None}
        if len(available) < MIN_EVENTS_FOR_ALIGNMENT:
            return None

        # 计算聚合时间戳（可用模态的中位数）
        timestamps = [v[0] for v in available.values()]
        center_ts = float(np.median(timestamps))

        # 计算各模态同步残差
        sync_residuals = {}
        max_error = 0.0
        errors_sq_sum = 0.0
        n_errors = 0

        for name, ev in events.items():
            if ev is not None:
                err = ev[0] - center_ts
                sync_residuals[name] = err
                abs_err = abs(err)
                if abs_err > max_error:
                    max_error = abs_err
                errors_sq_sum += err ** 2
                n_errors += 1
            else:
                sync_residuals[name] = None

        rms_error = math.sqrt(errors_sq_sum / max(n_errors, 1))

        # 判定对齐状态
        missing = [name for name, ev in events.items() if ev is None]

        if max_error > self.tolerance_s:
            # 超限优先（无论是否缺失模态）
            status = AlignmentStatus.UNALIGNED.value
            self.total_unaligned += 1
        elif len(missing) > 0:
            status = AlignmentStatus.PARTIAL.value
            self.total_partial += 1
        else:
            status = AlignmentStatus.ALIGNED.value
            self.total_aligned += 1

        # 构造事件
        self._event_counter += 1
        self.total_events += 1

        event = MultiSensoryEvent(
            event_id=f"mse_{self._event_counter:06d}",
            timestamp=center_ts,
            alignment_status=status,
            sound_event=events.get("sound")[1] if events.get("sound") else None,
            visual_change=events.get("visual")[1] if events.get("visual") else None,
            action_record=events.get("action")[1] if events.get("action") else None,
            vocal_feedback=events.get("vocal")[1] if events.get("vocal") else None,
            sync_residuals=sync_residuals,
            missing_modalities=missing,
            max_sync_error_s=max_error,
            rms_sync_error_s=rms_error,
            source_modalities=n_errors,
            created_at=now,
        )

        return event

    def align_all(self, force: bool = False) -> list[MultiSensoryEvent]:
        """
        执行对齐并清空

        用于批量处理（非实时模式）
        """
        events = []
        while True:
            ev = self.align(force=True)
            if ev is None:
                break
            events.append(ev)

        # 清空缓冲区（防止重复）
        for buf in [self._sound_buffer, self._visual_buffer,
                    self._action_buffer, self._vocal_buffer]:
            buf.clear()

        return events

    # ---- 内部 ----

    def _cleanup_expired(self, now: float):
        """清理窗口外的过期事件"""
        cutoff = now - self.window_size_s
        for buf in [self._sound_buffer, self._visual_buffer,
                    self._action_buffer, self._vocal_buffer]:
            while buf and buf[0][0] < cutoff:
                buf.popleft()

    def get_buffer_sizes(self) -> dict:
        """获取各模态缓冲区大小"""
        return {
            "sound": len(self._sound_buffer),
            "visual": len(self._visual_buffer),
            "action": len(self._action_buffer),
            "vocal": len(self._vocal_buffer),
        }

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "total_events": self.total_events,
            "total_aligned": self.total_aligned,
            "total_unaligned": self.total_unaligned,
            "total_partial": self.total_partial,
            "alignment_rate": self.total_aligned / max(self.total_events, 1),
            "unaligned_rate": self.total_unaligned / max(self.total_events, 1),
            "buffer_sizes": self.get_buffer_sizes(),
            "tolerance_ms": self.tolerance_s * 1000,
        }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """多感官事件对齐器自测"""
    print("\n[TEST] event_extractor.py — 多感官事件对齐器（J51）")

    extractor = EventExtractor(tolerance_ms=16.0)

    # ---- T1: 数据结构 ----
    print("  T1: 数据结构")
    vf = VocalFeedback(vocal_type="tts_playback", content="你好", timestamp=100.0)
    assert vf.vocal_type == "tts_playback"
    d = vf.to_dict()
    assert d["vocal_type"] == "tts_playback"
    vf2 = VocalFeedback.from_dict(d)
    assert vf2.content == "你好"

    vc = VisualChange(frame_id=42, timestamp=100.0, change_magnitude=0.5)
    assert vc.change_magnitude == 0.5
    d2 = vc.to_dict()
    assert d2["frame_id"] == 42

    ar = ActionRecord(action_type="click", timestamp=100.0)
    assert ar.action_type == "click"

    ev = MultiSensoryEvent(
        event_id="mse_test",
        timestamp=100.0,
        alignment_status="aligned",
        source_modalities=4,
    )
    assert ev.event_id == "mse_test"
    assert ev.alignment_status == "aligned"
    d3 = ev.to_dict()
    assert d3["event_id"] == "mse_test"
    ev2 = MultiSensoryEvent.from_dict(d3)
    assert ev2.event_id == "mse_test"
    print("  [PASS] 所有数据结构正确")

    # ---- T2: 完美对齐（4 模态同时注入） ----
    print("  T2: 完美对齐（4 模态同时注入）")
    e2 = EventExtractor(tolerance_ms=16.0)
    t_base = time.time()

    # 同时注入 4 模态（<1ms 差）
    e2.feed_sound({"classification": "bird"}, timestamp=t_base)
    e2.feed_visual(VisualChange(frame_id=1, timestamp=t_base, change_magnitude=0.3),
                   timestamp=t_base)
    e2.feed_action(ActionRecord(action_type="click", timestamp=t_base),
                   timestamp=t_base)
    e2.feed_vocal(VocalFeedback(vocal_type="tts_playback", content="test",
                                timestamp=t_base),
                  timestamp=t_base)

    ev = e2.align(force=True)
    assert ev is not None, "应产生对齐事件"
    assert ev.alignment_status == "aligned", \
        f"完美对齐应为 aligned: {ev.alignment_status}"
    assert ev.source_modalities == 4
    assert len(ev.missing_modalities) == 0
    assert ev.max_sync_error_s <= 0.001, \
        f"最大同步残差应 < 1ms: {ev.max_sync_error_s*1000:.1f}ms"
    print(f"  [PASS] 对齐状态: {ev.alignment_status}, 模态数: {ev.source_modalities}, "
          f"最大残差: {ev.max_sync_error_s*1000:.2f}ms")

    # ---- T3: 含延迟但未超限（10ms = 仍 aligned） ----
    print("  T3: 含延迟对齐（10ms，仍 aligned）")
    e3 = EventExtractor(tolerance_ms=16.0)
    t3 = time.time()

    e3.feed_sound({"classification": "rain"}, timestamp=t3)
    e3.feed_visual(VisualChange(frame_id=2, timestamp=t3 + 0.010,
                                change_magnitude=0.5),
                   timestamp=t3 + 0.010)

    ev3 = e3.align(force=True)
    assert ev3 is not None
    # 只有 2 模态 → partial（因为缺 action 和 vocal）
    assert ev3.alignment_status in ("aligned", "partial"), \
        f"10ms 延迟应 aligned 或 partial: {ev3.alignment_status}"
    assert ev3.max_sync_error_s <= 0.016, \
        f"同步残差应 ≤16ms: {ev3.max_sync_error_s*1000:.1f}ms"
    print(f"  [PASS] 状态: {ev3.alignment_status}, 残差: {ev3.max_sync_error_s*1000:.1f}ms")

    # ---- T4: 超限对齐（一个模态偏差 30ms > 16ms → unaligned） ----
    print("  T4: 超限对齐（30ms 差，应 unaligned）")
    e4 = EventExtractor(tolerance_ms=16.0)
    t4 = time.time()

    # 用 3 模态，其中 visual 比 others 晚 30ms
    e4.feed_sound({"classification": "alarm"}, timestamp=t4)
    e4.feed_visual(VisualChange(frame_id=3, timestamp=t4 + 0.030,
                                change_magnitude=0.8),
                   timestamp=t4 + 0.030)
    e4.feed_action(ActionRecord(action_type="click", timestamp=t4),
                   timestamp=t4)

    ev4 = e4.align(force=True)
    assert ev4 is not None
    assert ev4.alignment_status == "unaligned", \
        f"30ms 应标记 unaligned: {ev4.alignment_status}"
    assert ev4.max_sync_error_s > 0.016
    print(f"  [PASS] 状态: {ev4.alignment_status}, 残差: {ev4.max_sync_error_s*1000:.1f}ms")

    # ---- T5: 缺失模态 ----
    print("  T5: 缺失模态检测")
    e5 = EventExtractor(tolerance_ms=16.0)
    t5 = time.time()

    # 只注入 sound 和 action（缺 visual 和 vocal）
    e5.feed_sound({"classification": "music"}, timestamp=t5)
    e5.feed_action(ActionRecord(action_type="scroll", timestamp=t5),
                   timestamp=t5)

    ev5 = e5.align(force=True)
    assert ev5 is not None
    assert "visual" in ev5.missing_modalities
    assert "vocal" in ev5.missing_modalities
    assert ev5.visual_change is None
    assert ev5.vocal_feedback is None
    print(f"  [PASS] 缺失模态: {ev5.missing_modalities}")

    # ---- T6: 无可用事件 ----
    print("  T6: 无可用事件")
    e6 = EventExtractor(tolerance_ms=16.0)
    ev6 = e6.align(force=True)
    assert ev6 is None, "缓冲区空时应返回 None"
    print("  [PASS] 空缓冲区返回 None")

    # ---- T7: 单模态（不足 2 个） ----
    print("  T7: 单模态不足")
    e7 = EventExtractor(tolerance_ms=16.0)
    e7.feed_sound({"classification": "engine"}, timestamp=time.time())
    ev7 = e7.align(force=True)
    assert ev7 is None, "单模态应返回 None"
    print("  [PASS] 单模态返回 None")

    # ---- T8: 同步残差 RMS 计算 ----
    print("  T8: 同步残差 RMS 计算")
    e8 = EventExtractor(tolerance_ms=16.0)
    t8 = time.time()

    e8.feed_sound({"classification": "bird"}, timestamp=t8)
    e8.feed_visual(VisualChange(frame_id=5, timestamp=t8 + 0.005,
                                change_magnitude=0.4),
                   timestamp=t8 + 0.005)
    e8.feed_action(ActionRecord(action_type="click", timestamp=t8 - 0.003),
                   timestamp=t8 - 0.003)

    ev8 = e8.align(force=True)
    assert ev8 is not None
    assert ev8.rms_sync_error_s > 0.0
    assert ev8.max_sync_error_s > 0.0
    print(f"  [PASS] RMS 残差: {ev8.rms_sync_error_s*1000:.2f}ms, "
          f"Max 残差: {ev8.max_sync_error_s*1000:.2f}ms")

    # ---- T9: 统计接口 ----
    print("  T9: 统计接口")
    stats = extractor.get_stats()
    assert "total_events" in stats
    assert "alignment_rate" in stats
    assert "buffer_sizes" in stats
    print(f"  [PASS] 统计接口正常")

    # ---- T10: 事件序列化与反序列化 ----
    print("  T10: 事件序列化")
    ev10 = MultiSensoryEvent(
        event_id="test_serialize",
        timestamp=100.0,
        alignment_status="aligned",
        sound_event={"classification": "test"},
        visual_change={"frame_id": 1},
        action_record={"action_type": "click"},
        vocal_feedback={"vocal_type": "tts"},
        sync_residuals={"sound": 0.0, "visual": 0.001},
        missing_modalities=[],
        max_sync_error_s=0.001,
        rms_sync_error_s=0.0005,
        source_modalities=4,
        created_at=time.time(),
    )
    d10 = ev10.to_dict()
    assert "sound_event" in d10
    assert "visual_change" in d10
    assert "max_sync_error_s" in d10
    print("  [PASS] 事件序列化正确")

    print(f"\n  [PASS] event_extractor 自测通过 ({10} checks)")


if __name__ == "__main__":
    _test()