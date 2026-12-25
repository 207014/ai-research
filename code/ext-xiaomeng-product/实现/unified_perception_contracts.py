"""
统一感知合同：视觉、听觉、动作、验证的时间对齐与证据链

核心原则：
- 所有事件必须用单调递增的 time.monotonic_ns() 时间戳
- 帧、音频段、动作、验证必须带不可变序列号和来源
- 只保留可观察事实（像素、波形、动作参数、后果），不保存游戏内部状态
- 验证必须有明确前后帧证据，无证据时为 INCONCLUSIVE 而非 VERIFIED
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class VisualFrame:
    """
    单个视觉帧的不可变记录
    
    pixels 是实际 BGRA 帧的只读视图或持久化引用；
    features 是 GPU 已计算的灰度/Gabor/边缘等中间结果引用（可选）
    """
    frame_id: str
    mono_ns: int
    width: int
    height: int
    color_format: str  # "BGRA", "RGB", etc.
    source: str  # "dxgi-main-display", "test-window", etc.
    pixels_ref: Optional[str] = None  # 如果帧过大，可以是文件路径或 blob ID
    
    def __post_init__(self):
        if self.mono_ns < 0:
            raise ValueError("mono_ns must be non-negative")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")


@dataclass(frozen=True)
class AudioSegment:
    """
    连续音频段的不可变记录
    
    raw_pcm 是 int16 或 float32 样本；
    features 可包含已计算的 mel/F0/energy 等
    """
    segment_id: str
    start_ns: int
    end_ns: int
    sample_rate: int
    channels: int
    dtype: str  # "int16", "float32"
    pcm_ref: Optional[str] = None  # 原始 PCM 的引用
    features: Optional[dict] = None  # {"mel": ..., "f0": ..., "energy": ...}
    
    def __post_init__(self):
        if self.start_ns < 0 or self.end_ns < self.start_ns:
            raise ValueError("Invalid time range")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")


@dataclass(frozen=True)
class ActionRecord:
    """
    已授权并执行的动作记录
    
    action_code 是抽象动作类型编号；
    parameters 是动作参数（键盘键码、鼠标相对增量等）
    """
    action_id: str
    mono_ns: int
    action_code: int
    parameters: dict
    before_frame_id: Optional[str] = None
    after_frame_id: Optional[str] = None
    authorization_ref: Optional[str] = None  # ActionGate 授权 ID
    
    def __post_init__(self):
        if self.mono_ns < 0:
            raise ValueError("mono_ns must be non-negative")
        if self.action_code < 0:
            raise ValueError("action_code must be non-negative")


@dataclass(frozen=True)
class VerificationEvidence:
    """
    动作后果的像素级验证证据
    
    只能由前后帧的视觉对比产生；
    不能从游戏内部状态、奖励或坐标直接判定
    """
    action_id: str
    before_frame_id: str
    after_frame_id: str
    change_magnitude: float  # 0.0 = 无变化, 1.0 = 完全变化
    changed_regions: list  # [(x, y, w, h), ...]
    observable_change: bool
    verification_status: str  # "VERIFIED", "INCONCLUSIVE", "FAILED"
    
    def __post_init__(self):
        if not (0.0 <= self.change_magnitude <= 1.0):
            raise ValueError("change_magnitude must be in [0, 1]")
        if self.verification_status not in ("VERIFIED", "INCONCLUSIVE", "FAILED"):
            raise ValueError("Invalid verification_status")


@dataclass
class UnifiedEvent:
    """
    统一事件记录：可包含视觉、音频、动作、验证中的一个或多个
    
    用于时间对齐和多模态检索
    """
    event_id: str
    mono_ns: int
    visual: Optional[VisualFrame] = None
    audio: Optional[AudioSegment] = None
    action: Optional[ActionRecord] = None
    verification: Optional[VerificationEvidence] = None
    
    def __post_init__(self):
        if self.mono_ns < 0:
            raise ValueError("mono_ns must be non-negative")
        if all(x is None for x in (self.visual, self.audio, self.action, self.verification)):
            raise ValueError("At least one modality must be present")


def align_events_by_time(events: list[UnifiedEvent], window_ns: int) -> list[list[UnifiedEvent]]:
    """
    在指定时间窗口内对齐事件
    
    返回分组后的事件簇，每个簇内的事件时间戳差异不超过 window_ns
    """
    if not events:
        return []
    sorted_events = sorted(events, key=lambda e: e.mono_ns)
    groups = []
    current_group = [sorted_events[0]]
    anchor_ns = sorted_events[0].mono_ns
    
    for event in sorted_events[1:]:
        if event.mono_ns - anchor_ns <= window_ns:
            current_group.append(event)
        else:
            groups.append(current_group)
            current_group = [event]
            anchor_ns = event.mono_ns
    
    if current_group:
        groups.append(current_group)
    
    return groups


__all__ = [
    "VisualFrame",
    "AudioSegment",
    "ActionRecord",
    "VerificationEvidence",
    "UnifiedEvent",
    "align_events_by_time",
]
