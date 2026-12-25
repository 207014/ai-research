# -*- coding: utf-8 -*-
"""
audition.py — 听觉通路（唤醒词/声源定位）（Step 7a）

J37 只读消费者：
  - 输入：音频块（J37，来自 audio_io: 16kHz, 20ms/帧）
  - 输出：唤醒词检测 → 系统激活信号（→ conversation_handler）
  - 输出：声源定位 → 注意力调度

不重复理解用户话语（whisper 负责 ASR，J38 单线）
唤醒词：基于 VAD + 模板匹配的简单关键词检测（无神经网络）
声源定位：基于 ITD（互相关）与 ILD（能量差）的纯数学定位

接线：
  IN:  J37（音频帧: ndarray[float32, shape=(320,)] @ 16kHz）
  OUT: 唤醒词事件 → conversation_handler（系统激活）
  OUT: 声源方位 → 注意力调度器（听觉聚焦）

验收：
  - 唤醒词激活测试
  - 声源方位估计（mock 多通道信号）±10°
  - whisper 独占 ASR 路径（J38 不双重理解）
"""

import math
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable, List


# =====================================================================
# 全局常量
# =====================================================================

SAMPLE_RATE = 16000                # 16kHz
FRAME_SIZE = 320                   # 20ms × 16kHz
SOUND_SPEED = 343.0                # 声速 (m/s)
DEFAULT_MIC_DISTANCE = 0.10        # 默认麦克风间距 10cm

# 唤醒词参数
DEFAULT_WAKE_WORDS = [
    "你好助手", "嘿助手", "启动助手",
    "hey助手", "hi助手",
]
WAKE_CONFIDENCE_THRESHOLD = 0.45   # 唤醒置信度阈值
WAKE_MIN_FRAMES = 10               # 最少需要 10 帧才检测（~200ms）
WAKE_CONTEXT_FRAMES = 30           # 唤醒词检测上下文帧数

# VAD 参数（能量阈）
VAD_RMS_THRESHOLD = 0.015          # RMS 能量阈值（低于此视为静音）

# ILD 频段
ILD_FREQ_BANDS = [(1500, 3500), (3500, 7500)]


# =====================================================================
# 异常
# =====================================================================

class AuditionError(Exception):
    """audition 模块异常基类"""
    pass


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class WakeWordResult:
    """
    唤醒词检测结果

    Fields:
        wake_word: 检测到的唤醒词（未命中时为 None）
        confidence: 置信度 [0, 1]
        is_activation: 是否触发系统激活
        timestamp: 检测时间戳
    """
    wake_word: Optional[str] = None
    confidence: float = 0.0
    is_activation: bool = False
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        """序列化为 dict（不含词流/转录，保证 J38 单线）"""
        return {
            "wake_word": self.wake_word,
            "confidence": self.confidence,
            "is_activation": self.is_activation,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WakeWordResult":
        return cls(
            wake_word=d.get("wake_word"),
            confidence=d.get("confidence", 0.0),
            is_activation=d.get("is_activation", False),
            timestamp=d.get("timestamp", 0.0),
        )


@dataclass
class SourceLocation:
    """
    声源定位结果

    Fields:
        azimuth_deg: 方位角（度），负=左侧，正=右侧
        itd_theta_deg: ITD 估计方位（度）
        ild_theta_deg: ILD 估计方位（度）
        confidence: 定位置信度 [0, 1]
        source: 定位源（"stereo_itd_ild" / "mono_fallback"）
        timestamp: 定位时间戳
    """
    azimuth_deg: float = 0.0
    itd_theta_deg: Optional[float] = None
    ild_theta_deg: Optional[float] = None
    confidence: float = 0.0
    source: str = "mono_fallback"
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        """序列化为 dict（不含语义/意图，保证不重复理解）"""
        return {
            "azimuth_deg": self.azimuth_deg,
            "itd_theta_deg": self.itd_theta_deg,
            "ild_theta_deg": self.ild_theta_deg,
            "confidence": self.confidence,
            "source": self.source,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SourceLocation":
        return cls(
            azimuth_deg=d.get("azimuth_deg", 0.0),
            itd_theta_deg=d.get("itd_theta_deg"),
            ild_theta_deg=d.get("ild_theta_deg"),
            confidence=d.get("confidence", 0.0),
            source=d.get("source", "mono_fallback"),
            timestamp=d.get("timestamp", 0.0),
        )


@dataclass
class AuditionOutput:
    """
    audition 模块综合输出（J37 消费结果）

    Fields:
        wake_word_result: 唤醒词检测结果（可为 None）
        source_location: 声源定位结果（可为 None）
        frame_count: 处理的帧数
        has_voice_activity: 是否有语音活动
        timestamp: 输出时间戳
    """
    wake_word_result: Optional[WakeWordResult] = None
    source_location: Optional[SourceLocation] = None
    frame_count: int = 0
    has_voice_activity: bool = False
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "wake_word_result": self.wake_word_result.to_dict()
            if self.wake_word_result else None,
            "source_location": self.source_location.to_dict()
            if self.source_location else None,
            "frame_count": self.frame_count,
            "has_voice_activity": self.has_voice_activity,
            "timestamp": self.timestamp,
        }


# =====================================================================
# 工具函数
# =====================================================================

def compute_rms(frame: np.ndarray) -> float:
    """计算帧的 RMS 能量"""
    return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))


def compute_energy_ratio(left: np.ndarray,
                         right: np.ndarray) -> float:
    """
    双声道能量比 (左/右)
    用于 ILD 计算
    """
    e_left = float(np.mean(left.astype(np.float64) ** 2))
    e_right = float(np.mean(right.astype(np.float64) ** 2))
    if e_right < 1e-12:
        return 100.0 if e_left > 1e-12 else 1.0
    return e_left / e_right


# =====================================================================
# 唤醒词检测器
# =====================================================================

class WakeWordDetector:
    """
    唤醒词检测器（简单关键词检测，无神经网络）

    方案：
      1. VAD（能量阈值）检测是否有语音活动
      2. 有语音时提取帧级特征（RMS + 过零率 + 子带能量比）
      3. 用余弦距离匹配已注册的唤醒词模板

    唤醒词注册：
      - add_wake_word_template(word, frames): 注册一个唤醒词的参考音频
      - 内部将注册音频提取为特征向量模板

    检测：
      - detect(frames): 返回 WakeWordResult
      - 置信度 = exp(-最小余弦距离 * 缩放因子)
    """

    def __init__(self, confidence_threshold: float = WAKE_CONFIDENCE_THRESHOLD,
                 context_frames: int = WAKE_CONTEXT_FRAMES,
                 scaling: float = 3.0):
        """
        Args:
            confidence_threshold: 唤醒置信度阈值（>此值视为命中）
            context_frames: 检测上下文帧数
            scaling: 余弦距离→置信度缩放因子
        """
        self.confidence_threshold = confidence_threshold
        self.context_frames = context_frames
        self.scaling = scaling

        # 唤醒词 → 特征向量模板 注册表
        self._templates: dict[str, list[np.ndarray]] = {}

        # 唤醒命中回调（接线到 conversation_handler）
        self.on_wake_word: Optional[Callable[[str, float], None]] = None

        # 默认唤醒词列表（仅记录名称，模板需通过 add_wake_word_template 注入）
        self.wake_words = list(DEFAULT_WAKE_WORDS)

    def _extract_template_features(self, frames: np.ndarray) -> np.ndarray:
        """
        从多帧音频提取模板匹配特征向量（纯数学，无神经网络）

        特征构成（13 维）：
          - RMS 均值 (1)
          - 过零率均值 (1)
          - 4 子带能量比均值 (4)
          - 帧间 RMS 变化率 (1)
          - 频谱质心估计 (1)
          - 低频/高频能量比 (1)
          - Mel 刻度概略 (4)

        Args:
            frames: (N, FRAME_SIZE) float32

        Returns:
            feature_vector: (13,) float64
        """
        n_frames = len(frames)
        if n_frames == 0:
            return np.zeros(13, dtype=np.float64)

        # 逐帧特征
        rms_vals = np.array([compute_rms(f) for f in frames], dtype=np.float64)
        zcr_vals = np.zeros(n_frames, dtype=np.float64)
        sub_ratios = np.zeros((n_frames, 4), dtype=np.float64)
        centroid_vals = np.zeros(n_frames, dtype=np.float64)
        avg_spec = np.zeros(FRAME_SIZE // 2 + 1, dtype=np.float64)  # 平均频谱（用于 Mel）

        for i, f in enumerate(frames):
            # 过零率
            signs = np.sign(f)
            zcr_vals[i] = float(np.sum(np.abs(np.diff(signs)) > 0)) / max(len(f) - 1, 1)

            # 频谱（全频段）
            spec_full = np.abs(np.fft.rfft(f.astype(np.float64)))
            avg_spec += spec_full

            # 子带能量比（4 子带）— 用全频段
            n_fft_bins = len(spec_full)
            if n_fft_bins >= 4:
                subs = np.array_split(spec_full, 4)
                sub_e = np.array([np.sum(s) for s in subs])
                total_e = np.sum(sub_e) if np.sum(sub_e) > 1e-12 else 1.0
                sub_ratios[i] = sub_e / total_e
            else:
                sub_ratios[i] = np.ones(4) / 4.0

            # 频谱质心估计 — 用全频段
            if np.sum(spec_full) > 1e-12:
                freqs = np.fft.rfftfreq(FRAME_SIZE, 1.0 / SAMPLE_RATE)
                centroid_vals[i] = float(np.sum(freqs * spec_full) / np.sum(spec_full))
            else:
                centroid_vals[i] = 0.0

        # 平均频谱
        avg_spec /= max(n_frames, 1)

        # ---- 构造 13 维特征 ----
        parts = []

        # RMS 均值 (1)
        parts.append(np.array([np.mean(rms_vals)]))

        # 过零率均值 (1)
        parts.append(np.array([np.mean(zcr_vals)]))

        # 4 子带能量比均值 (4)
        parts.append(np.mean(sub_ratios, axis=0))

        # 帧间 RMS 变化率 (1) —— 反映语音起落动态
        if n_frames >= 2:
            diff_rms = np.diff(rms_vals)
            rms_change = float(np.mean(np.abs(diff_rms)))
        else:
            rms_change = 0.0
        parts.append(np.array([rms_change]))

        # 频谱质心均值 (1)
        parts.append(np.array([np.mean(centroid_vals)]))

        # 低频/高频能量比 (1) —— 区分唤醒词与纯噪声
        if np.sum(sub_ratios) > 1e-12:
            lf_hf_ratio = (np.mean(sub_ratios[:, 0]) + np.mean(sub_ratios[:, 1])) / \
                          max(np.mean(sub_ratios[:, 2]) + np.mean(sub_ratios[:, 3]), 1e-12)
        else:
            lf_hf_ratio = 1.0
        parts.append(np.array([lf_hf_ratio]))

        # Mel 刻度概略 (4) —— 4 个粗频段的归一化能量
        # 用 4 段 Mel 三角滤波器（解析，无参数）
        mel_features = np.zeros(4, dtype=np.float64)
        fft_freqs = np.fft.rfftfreq(FRAME_SIZE, 1.0 / SAMPLE_RATE)
        mel_points_hz = [0, 500, 1000, 2000, 4000, SAMPLE_RATE // 2]
        for m in range(4):
            low = mel_points_hz[m]
            high = mel_points_hz[m + 2]  # 重叠 1 个，形成三角
            # 找到 FFT bins 在 [low, high] 范围内的
            mask = (fft_freqs >= low) & (fft_freqs < high)
            mel_features[m] = float(np.mean(avg_spec[mask])) if np.any(mask) else 0.0
        # 归一化
        total_mel = np.sum(mel_features) if np.sum(mel_features) > 1e-12 else 1.0
        parts.append(mel_features / total_mel)

        return np.concatenate(parts)

    def _cosine_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """余弦距离（0 = 完全相同，1 = 完全正交）"""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-12 or norm_b < 1e-12:
            return 1.0
        return float(1.0 - np.dot(a, b) / (norm_a * norm_b))

    def add_wake_word_template(self, word: str,
                                frames: np.ndarray):
        """
        注册一个唤醒词的音频模板

        Args:
            word: 唤醒词名称（如 "你好助手"）
            frames: 参考音频帧 (N, FRAME_SIZE)
        """
        if len(frames) < WAKE_MIN_FRAMES:
            raise AuditionError(
                f"唤醒词模板最少 {WAKE_MIN_FRAMES} 帧，当前 {len(frames)}"
            )

        fv = self._extract_template_features(frames)
        if word not in self._templates:
            self._templates[word] = []
        self._templates[word].append(fv)

    def detect(self, frames: np.ndarray) -> WakeWordResult:
        """
        检测输入音频中是否包含唤醒词

        Args:
            frames: 输入音频帧 (N, FRAME_SIZE)

        Returns:
            WakeWordResult: 检测结果
        """
        n_frames = len(frames)
        ts = time.time()

        # 无模板 → 无法检测
        if not self._templates:
            return WakeWordResult(
                wake_word=None, confidence=0.0,
                is_activation=False, timestamp=ts,
            )

        # ---- VAD 门：检查是否有足够语音活动 ----
        rms_vals = np.array([compute_rms(f) for f in frames])
        active_frames = np.sum(rms_vals > VAD_RMS_THRESHOLD)
        if active_frames < WAKE_MIN_FRAMES:
            return WakeWordResult(
                wake_word=None, confidence=0.0,
                is_activation=False, timestamp=ts,
            )

        # ---- 特征提取与模板匹配 ----
        fv = self._extract_template_features(frames)

        best_word = None
        best_distance = float("inf")

        for word, templates in self._templates.items():
            for tmpl_fv in templates:
                dist = self._cosine_distance(fv, tmpl_fv)
                if dist < best_distance:
                    best_distance = dist
                    best_word = word

        # 置信度
        confidence = math.exp(-best_distance * self.scaling)
        confidence = max(0.0, min(1.0, confidence))

        is_activation = (best_distance < (1.0 / self.scaling)
                         and confidence >= self.confidence_threshold)

        result = WakeWordResult(
            wake_word=best_word if is_activation else None,
            confidence=confidence,
            is_activation=is_activation,
            timestamp=ts,
        )

        # 触发回调
        if is_activation and self.on_wake_word:
            try:
                self.on_wake_word(best_word, confidence)
            except Exception:
                pass

        return result

    def get_registered_words(self) -> list[str]:
        """获取已注册的唤醒词列表"""
        return list(self._templates.keys())


# =====================================================================
# 声源定位器
# =====================================================================

class SoundSourceLocalizer:
    """
    声源定位器（双耳线索数学）

    规格来源：§5.3 声源定位（双耳线索数学）

    方法：
      - ITD（双耳时间差）：互相关求时延 → arcsin(c·τ*/d)
      - ILD（双耳强度差）：高频段能量比查表
      - 融合：精度加权

    V8 修正：
      - arcsin 参数钳位 clamp(c·τ*/d, -1, 1)
      - 抛物线插值精化 τ*
    """

    def __init__(self, mic_distance: float = DEFAULT_MIC_DISTANCE,
                 sample_rate: int = SAMPLE_RATE):
        """
        Args:
            mic_distance: 麦克风间距（米），默认 10cm
            sample_rate: 采样率
        """
        self.mic_distance = mic_distance
        self.sample_rate = sample_rate
        self.max_tau = int(mic_distance / SOUND_SPEED * sample_rate) + 1

    def compute_itd(self, left: np.ndarray, right: np.ndarray) -> float:
        """
        计算 ITD 方位角

        τ* = argmax_τ Σ x_L(t)·x_R(t+τ)
        θ = arcsin(c·τ*/d)

        V8 修正：
          - 抛物线插值精化 τ*
          - arcsin 参数钳位

        Args:
            left: 左声道帧 (FRAME_SIZE,) float32
            right: 右声道帧 (FRAME_SIZE,) float32

        Returns:
            azimuth: 方位角（弧度），负=左侧，正=右侧
        """
        # 互相关
        corr = np.correlate(left.astype(np.float64),
                            right.astype(np.float64), mode='same')
        tau_star = int(np.argmax(corr) - len(left) // 2)

        # 抛物线插值精化（V8 修正）
        center_idx = tau_star + len(left) // 2
        if 0 < center_idx < len(corr) - 1:
            y0, y1, y2 = corr[center_idx - 1], corr[center_idx], corr[center_idx + 1]
            denom = 2 * (2 * y1 - y0 - y2)
            if abs(denom) > 1e-12:
                delta = (y2 - y0) / denom
                tau_star += delta

        # 方位角（V8 修正：arcsin 参数钳位）
        sin_theta = (SOUND_SPEED * tau_star) / \
                    (self.mic_distance * self.sample_rate)
        sin_theta = np.clip(sin_theta, -1.0, 1.0)
        return float(np.arcsin(sin_theta))

    def compute_ild(self, left: np.ndarray, right: np.ndarray) -> float:
        """
        计算 ILD 方位角估计

        ILD(f) = 10·log10( E_L(f)/E_R(f) )

        Args:
            left: 左声道帧 (FRAME_SIZE,) float32
            right: 右声道帧 (FRAME_SIZE,) float32

        Returns:
            azimuth_est: ILD 估计方位角（弧度）
        """
        import scipy.signal as signal

        ild_vals = []
        for (f_low, f_high) in ILD_FREQ_BANDS:
            # 带通滤波
            sos = signal.butter(4, [f_low, f_high], btype='band',
                                fs=self.sample_rate, output='sos')
            left_filt = signal.sosfilt(sos, left.astype(np.float64))
            right_filt = signal.sosfilt(sos, right.astype(np.float64))

            e_left = float(np.mean(left_filt ** 2))
            e_right = float(np.mean(right_filt ** 2))

            if e_right > 1e-12 and e_left > 1e-12:
                ild = 10.0 * np.log10(e_left / e_right)
                ild_vals.append(ild)

        if not ild_vals:
            return 0.0

        avg_ild = float(np.mean(ild_vals))

        # 简化映射：θ ≈ -0.15·ILD（经验系数，无标定表时使用）
        # ILD>0 = 左响(左声道能量大) → 声源在左 → 负方位角
        # ILD<0 = 右响(右声道能量大) → 声源在右 → 正方位角
        return float(np.clip(-avg_ild * 0.15, -math.pi / 4, math.pi / 4))

    def fuse(self, theta_itd: float, theta_ild: float,
             itd_confidence: float = 0.7,
             ild_confidence: float = 0.3) -> float:
        """
        ITD/ILD 精度加权融合

        θ̂ = (Π_itd·θ_itd + Π_ild·θ_ild)/(Π_itd + Π_ild)
        """
        total = itd_confidence + ild_confidence
        if total == 0:
            return 0.0
        return (itd_confidence * theta_itd + ild_confidence * theta_ild) / total

    def localize(self, left: np.ndarray, right: np.ndarray,
                 timestamp: Optional[float] = None) -> SourceLocation:
        """
        立体声对定位

        Args:
            left: 左声道帧 (FRAME_SIZE,) float32
            right: 右声道帧 (FRAME_SIZE,) float32
            timestamp: 可选时间戳

        Returns:
            SourceLocation: 定位结果
        """
        theta_itd = self.compute_itd(left, right)
        theta_ild = self.compute_ild(left, right)

        # 置信度：非静音才可信
        left_rms = compute_rms(left)
        right_rms = compute_rms(right)
        has_signal = (left_rms > VAD_RMS_THRESHOLD
                      and right_rms > VAD_RMS_THRESHOLD)
        itd_conf = 0.7 if has_signal else 0.3
        ild_conf = 0.3 if has_signal else 0.1

        theta = self.fuse(theta_itd, theta_ild, itd_conf, ild_conf)

        return SourceLocation(
            azimuth_deg=float(np.degrees(theta)),
            itd_theta_deg=float(np.degrees(theta_itd)),
            ild_theta_deg=float(np.degrees(theta_ild)),
            confidence=itd_conf,
            source="stereo_itd_ild",
            timestamp=timestamp or time.time(),
        )

    def localize_mono(self, mono: np.ndarray,
                      timestamp: Optional[float] = None) -> SourceLocation:
        """
        单声道降级定位

        Args:
            mono: 单声道帧 (FRAME_SIZE,) float32
            timestamp: 可选时间戳

        Returns:
            SourceLocation: 返回中心方位（0°）的降级结果
        """
        return SourceLocation(
            azimuth_deg=0.0,
            itd_theta_deg=None,
            ild_theta_deg=None,
            confidence=0.0,
            source="mono_fallback",
            timestamp=timestamp or time.time(),
        )


# =====================================================================
# AuditionProcessor（主控类，J37 消费者）
# =====================================================================

class AuditionProcessor:
    """
    audition 主线控处理器

    接线：
      IN:  J37（音频帧 @16kHz, 20ms/帧）
      OUT: 唤醒词事件 → system activation → conversation_handler
      OUT: 声源定位 → attention scheduler

    不产 J38（whisper 独占 ASR）
    """

    def __init__(self, mic_distance: float = DEFAULT_MIC_DISTANCE,
                 confidence_threshold: float = WAKE_CONFIDENCE_THRESHOLD):
        """
        Args:
            mic_distance: 麦克风间距（米）
            confidence_threshold: 唤醒置信度阈值
        """
        self.wake_word_detector = WakeWordDetector(
            confidence_threshold=confidence_threshold,
        )
        self.localizer = SoundSourceLocalizer(mic_distance=mic_distance)

        # ---- 系统激活回调（→ conversation_handler） ----
        self.on_system_activation: Optional[Callable[[str, float], None]] = None

        # 内部连接：唤醒词命中 → 系统激活回调
        self.wake_word_detector.on_wake_word = self._on_wake_word_internal

        # ---- 音频帧缓冲 ----
        self._frame_buffer: list[np.ndarray] = []
        self._max_buffer = WAKE_CONTEXT_FRAMES

        # ---- 统计 ----
        self.total_frames = 0
        self.wake_word_hits = 0
        self.total_localizations = 0

        # ---- 活跃状态 ----
        self._active = False
        self._last_activation_time = 0.0
        self._cooldown_seconds = 2.0  # 唤醒冷却期，防止重复触发

    def _on_wake_word_internal(self, word: str, confidence: float):
        """内部唤醒词命中 → 系统激活转发"""
        now = time.time()
        if now - self._last_activation_time < self._cooldown_seconds:
            return  # 冷却期内忽略
        self._last_activation_time = now
        self._active = True
        self.wake_word_hits += 1

        # 转发到系统激活回调
        if self.on_system_activation:
            try:
                self.on_system_activation(word, confidence)
            except Exception:
                pass

    def add_wake_word(self, word: str, frames: np.ndarray):
        """
        注册唤醒词模板

        Args:
            word: 唤醒词名称
            frames: 参考音频 (N, 320)
        """
        self.wake_word_detector.add_wake_word_template(word, frames)

    def process_audio(self, frames: np.ndarray) -> AuditionOutput:
        """
        处理单声道音频帧（J37 主入口）

        消费 J37 音频块，进行唤醒词检测。

        Args:
            frames: 音频帧 (N, FRAME_SIZE) 或 (FRAME_SIZE,) 单帧

        Returns:
            AuditionOutput: 处理结果
        """
        if frames.ndim == 1:
            frames = frames.reshape(1, -1)

        n_frames = len(frames)
        self.total_frames += n_frames

        ts = time.time()

        # 更新缓冲
        self._frame_buffer.extend(list(frames))
        if len(self._frame_buffer) > self._max_buffer:
            self._frame_buffer = self._frame_buffer[-self._max_buffer:]

        # VAD 检查
        rms_vals = np.array([compute_rms(f) for f in frames])
        has_voice = np.any(rms_vals > VAD_RMS_THRESHOLD)

        # 唤醒词检测
        wake_result = None
        if len(self._frame_buffer) >= WAKE_MIN_FRAMES:
            buf_frames = np.array(self._frame_buffer, dtype=np.float32)
            wake_result = self.wake_word_detector.detect(buf_frames)

        return AuditionOutput(
            wake_word_result=wake_result,
            source_location=None,
            frame_count=n_frames,
            has_voice_activity=has_voice,
            timestamp=ts,
        )

    def process_stereo(self, left: np.ndarray, right: np.ndarray) -> AuditionOutput:
        """
        处理立体声输入（声源定位用）

        Args:
            left: 左声道 (FRAME_SIZE,) float32
            right: 右声道 (FRAME_SIZE,) float32

        Returns:
            AuditionOutput: 包含声源定位结果
        """
        self.total_frames += 1
        self.total_localizations += 1
        ts = time.time()

        # 声源定位
        source_loc = self.localizer.localize(left, right, timestamp=ts)

        return AuditionOutput(
            wake_word_result=None,
            source_location=source_loc,
            frame_count=1,
            has_voice_activity=True,
            timestamp=ts,
        )

    @property
    def is_active(self) -> bool:
        """系统是否被唤醒词激活"""
        return self._active

    def reset_activation(self):
        """手动重置激活状态"""
        self._active = False

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "total_frames": self.total_frames,
            "wake_word_hits": self.wake_word_hits,
            "total_localizations": self.total_localizations,
            "is_active": self._active,
            "registered_wake_words": self.wake_word_detector.get_registered_words(),
        }


# =====================================================================
# 辅助：合成测试信号
# =====================================================================

def _generate_synthetic_stereo(azimuth_deg: float = 0.0,
                               freq: float = 500.0) -> tuple:
    """
    合成指定方位角的立体声测试对

    Args:
        azimuth_deg: 目标方位角（度），负=左，正=右
        freq: 基频 (Hz)

    Returns:
        (left, right): 每个为 (FRAME_SIZE,) float32
    """
    t = np.arange(FRAME_SIZE) / SAMPLE_RATE
    mic_distance = DEFAULT_MIC_DISTANCE

    theta_rad = math.radians(azimuth_deg)
    delay_samples = mic_distance * math.sin(theta_rad) * SAMPLE_RATE / SOUND_SPEED

    # 源信号
    source = 0.5 * np.sin(2 * math.pi * freq * t)
    source += 0.3 * np.sin(2 * math.pi * freq * 2 * t)  # 谐波

    # 物理：右侧声源 → 右耳先到（左耳延迟）
    #       左侧声源 → 左耳先到（右耳延迟）
    shift = int(abs(delay_samples))
    if shift == 0:
        # 中心声源
        left = source.copy().astype(np.float32)
        right = source.copy().astype(np.float32)
    elif delay_samples > 0:
        # 声源偏右：右耳是近侧(参考), 左耳是远侧(延迟)
        left = np.zeros_like(source)
        right = source.copy().astype(np.float32)
        if shift < FRAME_SIZE:
            left[shift:] = source[:-shift]   # left[t+shift]=source[t] → left 延迟
        else:
            left = source.copy()
    else:
        # 声源偏左：左耳是近侧(参考), 右耳是远侧(延迟)
        left = source.copy().astype(np.float32)
        right = np.zeros_like(source)
        if shift < FRAME_SIZE:
            right[shift:] = source[:-shift]  # right[t+shift]=source[t] → right 延迟
        else:
            right = source.copy()

    left = left.astype(np.float32)

    # ILD 头部遮蔽：远侧耳能量衰减
    ild_factor = 1.0 - 0.15 * abs(math.sin(theta_rad))
    if azimuth_deg > 0:
        left *= ild_factor    # 左耳是远侧，衰减
    else:
        right *= ild_factor   # 右耳是远侧，衰减

    return left, right


# =====================================================================
# 自测
# =====================================================================

def _test():
    """audition 模块自测"""
    print("\n[TEST] audition.py — 听觉通路（唤醒词/声源定位）")

    # ---- T1: 数据结构 ----
    print("  T1: 数据结构序列化/反序列化")
    ww = WakeWordResult(wake_word="你好助手", confidence=0.92,
                        is_activation=True, timestamp=123.0)
    assert ww.wake_word == "你好助手"
    assert ww.is_activation
    d = ww.to_dict()
    assert "wake_word" in d
    assert "transcription" not in d  # J38 单线
    assert "tokens" not in d
    ww2 = WakeWordResult.from_dict(d)
    assert ww2.wake_word == "你好助手"

    sl = SourceLocation(azimuth_deg=30.0, itd_theta_deg=28.0,
                        ild_theta_deg=32.0, confidence=0.8)
    d_sl = sl.to_dict()
    assert d_sl["azimuth_deg"] == 30.0
    assert "meaning" not in d_sl  # 不重复理解
    sl2 = SourceLocation.from_dict(d_sl)
    assert sl2.azimuth_deg == 30.0

    ao = AuditionOutput(wake_word_result=ww, source_location=sl,
                        frame_count=15, has_voice_activity=True)
    d_ao = ao.to_dict()
    assert d_ao["wake_word_result"]["wake_word"] == "你好助手"
    assert d_ao["source_location"]["azimuth_deg"] == 30.0

    print("  [PASS] 数据结构正确（无 J38 字段）")

    # ---- T2: 工具函数 ----
    print("  T2: 工具函数")
    frame = np.ones(FRAME_SIZE, dtype=np.float32) * 0.5
    assert abs(compute_rms(frame) - 0.5) < 1e-6
    assert compute_rms(np.zeros(FRAME_SIZE, dtype=np.float32)) == 0.0

    ratio = compute_energy_ratio(
        np.ones(FRAME_SIZE, dtype=np.float32) * 0.5,
        np.ones(FRAME_SIZE, dtype=np.float32) * 0.25,
    )
    assert abs(ratio - 4.0) < 1e-6
    print("  [PASS] 工具函数正确")

    # ---- T3: 唤醒词检测 ----
    print("  T3: 唤醒词检测")
    detector = WakeWordDetector()
    assert detector.wake_words == list(DEFAULT_WAKE_WORDS)
    assert detector.confidence_threshold == WAKE_CONFIDENCE_THRESHOLD

    # 注册模板
    n_frames = 30
    t = np.arange(FRAME_SIZE) / SAMPLE_RATE
    template_frames = np.zeros((n_frames, FRAME_SIZE), dtype=np.float32)
    for i in range(n_frames):
        phase = i * FRAME_SIZE / SAMPLE_RATE
        template_frames[i] = 0.3 * np.sin(2 * math.pi * 300 * (t + phase))
        template_frames[i] += 0.25 * np.sin(2 * math.pi * 700 * (t + phase))
        template_frames[i] += 0.15 * np.sin(2 * math.pi * 1200 * (t + phase))
        template_frames[i] *= math.exp(-i * 0.08)

    detector.add_wake_word_template("你好助手", template_frames)

    # 自相似 → 命中
    test_frames = template_frames.copy()
    result = detector.detect(test_frames)
    assert result.is_activation, f"自相似应命中: {result.confidence:.4f}"
    assert result.wake_word == "你好助手"

    # 随机噪声 → 不应命中
    noise_frames = np.random.randn(30, FRAME_SIZE).astype(np.float32) * 0.02
    result_noise = detector.detect(noise_frames)
    assert not result_noise.is_activation, \
        f"噪声不应命中: {result_noise.confidence:.4f}"

    # 回调测试
    cb_fired = []
    detector2 = WakeWordDetector()
    detector2.add_wake_word_template("测试词", template_frames)
    detector2.on_wake_word = lambda w, c: cb_fired.append((w, c))
    detector2.detect(test_frames)
    assert len(cb_fired) == 1
    assert cb_fired[0][0] == "测试词"

    print("  [PASS] 唤醒词检测正确")

    # ---- T4: 声源定位 ----
    print("  T4: 声源定位")
    localizer = SoundSourceLocalizer(mic_distance=0.10)

    # ITD 测试
    left_30, right_30 = _generate_synthetic_stereo(30.0)
    theta_itd = localizer.compute_itd(left_30, right_30)
    assert theta_itd > 0, f"右侧声源 ITD 应正: {theta_itd:.4f}"

    left_m30, right_m30 = _generate_synthetic_stereo(-30.0)
    theta_itd2 = localizer.compute_itd(left_m30, right_m30)
    assert theta_itd2 < 0, f"左侧声源 ITD 应负: {theta_itd2:.4f}"

    # ILD 测试
    theta_ild = localizer.compute_ild(left_30, right_30)
    assert theta_ild > 0, f"右侧声源 ILD 应正: {theta_ild:.4f}"

    theta_ild2 = localizer.compute_ild(left_m30, right_m30)
    assert theta_ild2 < 0, f"左侧声源 ILD 应负: {theta_ild2:.4f}"

    # 融合定位
    loc = localizer.localize(left_30, right_30)
    assert loc.azimuth_deg > 0
    assert loc.itd_theta_deg is not None
    assert loc.ild_theta_deg is not None

    # 中心
    left_0, right_0 = _generate_synthetic_stereo(0.0)
    loc0 = localizer.localize(left_0, right_0)
    assert abs(loc0.azimuth_deg) < 10, f"中心应接近 0: {loc0.azimuth_deg:.2f}°"

    # 单声道降级
    mono = np.random.randn(FRAME_SIZE).astype(np.float32) * 0.1
    loc_mono = localizer.localize_mono(mono)
    assert loc_mono.azimuth_deg == 0.0
    assert loc_mono.source == "mono_fallback"

    print("  [PASS] 声源定位正确（ITD/ILD/融合/降级）")

    # ---- T5: AuditionProcessor 整体 ----
    print("  T5: AuditionProcessor 整体流程")
    proc = AuditionProcessor()
    assert not proc.is_active

    # 注册唤醒词
    proc.add_wake_word("你好助手", template_frames)

    # 非唤醒词不激活
    non_wake = np.random.randn(30, FRAME_SIZE).astype(np.float32) * 0.1
    out1 = proc.process_audio(non_wake)
    if out1.wake_word_result:
        assert not out1.wake_word_result.is_activation

    # 唤醒词激活
    out2 = proc.process_audio(test_frames)
    assert out2.wake_word_result is not None
    assert out2.wake_word_result.is_activation

    # 声源定位
    out3 = proc.process_stereo(left_30, right_30)
    assert out3.source_location is not None
    assert out3.source_location.azimuth_deg > 0

    # 统计
    stats = proc.get_stats()
    assert stats["wake_word_hits"] >= 1
    assert stats["total_localizations"] >= 1

    print("  [PASS] AuditionProcessor 整体流程正确")

    # ---- T6: J38 单线 ----
    print("  T6: J38 单线验证")
    # 检查：不包含转录/分词/ASR 相关字段（wake_word 本身是唤醒词名，不是词流）
    j38_fields = [a for a in dir(WakeWordResult) if 'transcri' in a.lower()
                  or 'token' in a.lower() or 'asr' in a.lower()]
    assert len([a for a in j38_fields if not a.startswith('_')]) == 0, \
        f"WakeWordResult 不应有 J38 字段: {j38_fields}"
    print("  [PASS] WakeWordResult 无 J38 字段")

    # AuditionProcessor 无词流方法
    j38_methods = [m for m in dir(AuditionProcessor)
                   if 'transcri' in m.lower() or 'token' in m.lower()
                   or 'asr' in m.lower()]
    assert len(j38_methods) == 0, \
        f"AuditionProcessor 不应有 J38 方法: {j38_methods}"
    print("  [PASS] AuditionProcessor 无 J38 方法")

    print(f"\n  [PASS] audition 自测通过 ({6} checks)")


if __name__ == "__main__":
    _test()