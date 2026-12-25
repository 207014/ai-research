"""
speaker_separator — 声纹分离（ITD/ILD + 嵌入级分离）

Step 7 语音栈：识别说话人身份，支持多说话人场景。
规格来源：设计文档 §5.3（声源定位）、§26.2/26.3（语音交互）

接线点:
  J47: 声纹标签 → action_gate/审计/面板

方法:
  - ITD/ILD 声源定位（分离不同方位声源）
  - 说话人嵌入（d-vector）相似度匹配
  - 在线说话人注册与识别

Dependencies:
  - numpy
  - torch（可选，用于说话人嵌入）
  - scipy（信号处理）
"""

import threading
import time
import numpy as np
from typing import Optional, Callable, List, Dict
from collections import deque
from enum import Enum

# ── 常量 ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
FRAME_SIZE = 320               # 20ms @16kHz
MAX_SPEAKERS = 8               # 最大跟踪说话人数
SPEAKER_EMBEDDING_DIM = 256    # d-vector 维度

# 声源定位参数
SOUND_SPEED = 343.0            # 声速 m/s
MAX_MIC_DISTANCE = 0.15        # 最大麦克风间距 (m)
MAX_TIME_DELAY = int(MAX_MIC_DISTANCE / SOUND_SPEED * SAMPLE_RATE)

# ILD 频段划分
ILD_FREQ_BANDS = [(1500, 3500), (3500, 7500)]  # Hz


class SpeakerLabel(str, Enum):
    UNKNOWN = "unknown"
    USER_1 = "user_1"
    USER_2 = "user_2"
    SYSTEM = "system"          # 系统自身声音
    ENVIRONMENT = "environment"


class SeparatorError(Exception):
    """声纹分离异常基类"""
    pass


# ── ITDILDProcessor（双耳声源定位） ───────────────────────────────
class ITDILDProcessor:
    """
    双耳声源定位（ITD + ILD 融合）。

    规格来源: §5.3 声源定位（双耳线索数学）

    ITD: 互相关求时延 → arcsin(c·τ/d) 方位角
    ILD: 高频段能量比查表
    融合: 精度加权 Π_itd·θ_itd + Π_ild·θ_ild / (Π_itd + Π_ild)
    """

    def __init__(self, mic_distance: float = 0.10,
                 sample_rate: int = SAMPLE_RATE):
        """
        Args:
            mic_distance: 麦克风间距（米），默认 10cm
            sample_rate: 采样率
        """
        self.mic_distance = mic_distance
        self.sample_rate = sample_rate
        self.max_tau = int(mic_distance / SOUND_SPEED * sample_rate) + 1

        # ILD 查找表（需标定）
        self.ild_table: Dict[float, float] = {}  # θ → ILD

    def compute_itd(self, left: np.ndarray, right: np.ndarray) -> float:
        """
        计算 ITD 方位角。

        τ* = argmax_τ Σ x_L(t)·x_R(t+τ)
        θ = arcsin(c·τ*/d)

        Returns:
            azimuth: 方位角（弧度），负=左侧，正=右侧
        """
        # 互相关
        corr = np.correlate(left, right, mode='same')
        tau_star = np.argmax(corr) - len(left) // 2

        # 抛物线插值精化
        if 0 < tau_star < len(corr) - 1:
            y0, y1, y2 = corr[tau_star - 1], corr[tau_star], corr[tau_star + 1]
            delta = (y2 - y0) / (2 * (2 * y1 - y0 - y2))
            tau_star += delta

        # 方位角
        sin_theta = (SOUND_SPEED * tau_star) / (self.mic_distance * self.sample_rate)
        sin_theta = np.clip(sin_theta, -1.0, 1.0)
        return float(np.arcsin(sin_theta))

    def compute_ild(self, left: np.ndarray, right: np.ndarray) -> float:
        """
        计算 ILD 方位角估计。

        ILD(f) = 10·log10( E_L(f)/E_R(f) )

        Returns:
            azimuth_est: ILD 估计方位角（弧度）
        """
        from scipy import signal

        # 对每个频段计算能量比
        ild_vals = []
        for (f_low, f_high) in ILD_FREQ_BANDS:
            # 带通滤波
            sos = signal.butter(4, [f_low, f_high], btype='band', fs=self.sample_rate, output='sos')
            left_filt = signal.sosfilt(sos, left)
            right_filt = signal.sosfilt(sos, right)

            e_left = np.mean(left_filt ** 2)
            e_right = np.mean(right_filt ** 2)

            if e_right > 0 and e_left > 0:
                ild = 10.0 * np.log10(e_left / max(e_right, 1e-10))
                ild_vals.append(ild)

        if not ild_vals:
            return 0.0

        avg_ild = np.mean(ild_vals)

        # 查表 → 方位角（若无标定表，用简化映射）
        if self.ild_table:
            # 最近邻查表
            keys = np.array(list(self.ild_table.keys()))
            idx = np.argmin(np.abs(keys - avg_ild))
            return self.ild_table[keys[idx]]
        else:
            # 简化映射: ILD ≈ 0.15·θ（经验系数）
            return float(np.clip(avg_ild * 0.15, -np.pi / 4, np.pi / 4))

    def fuse(self, theta_itd: float, theta_ild: float,
             itd_confidence: float = 0.7,
             ild_confidence: float = 0.3) -> float:
        """
        精度加权融合。

        θ̂ = (Π_itd·θ_itd + Π_ild·θ_ild)/(Π_itd + Π_ild)
        """
        total = itd_confidence + ild_confidence
        if total == 0:
            return 0.0
        return (itd_confidence * theta_itd + ild_confidence * theta_ild) / total

    def localize(self, left: np.ndarray, right: np.ndarray) -> dict:
        """
        完整定位流程。

        Returns:
            {'azimuth_rad': float, 'itd_theta': float, 'ild_theta': float,
             'itd_conf': float, 'ild_conf': float}
        """
        theta_itd = self.compute_itd(left, right)
        theta_ild = self.compute_ild(left, right)

        # 置信度：低频能量 → ITD 可信，高频能量 → ILD 可信
        left_rms = np.sqrt(np.mean(left ** 2))
        right_rms = np.sqrt(np.mean(right ** 2))

        itd_conf = 0.7 if (left_rms > 0.01 and right_rms > 0.01) else 0.3
        ild_conf = 0.3 if (left_rms > 0.01 and right_rms > 0.01) else 0.1

        theta = self.fuse(theta_itd, theta_ild, itd_conf, ild_conf)

        return {
            'azimuth_rad': theta,
            'azimuth_deg': float(np.degrees(theta)),
            'itd_theta': theta_itd,
            'ild_theta': theta_ild,
            'itd_conf': itd_conf,
            'ild_conf': ild_conf,
        }


# ── SpeakerEmbedder（说话人嵌入） ─────────────────────────────────
class SpeakerEmbedder:
    """
    说话人嵌入提取器。

    使用预训练的说话人嵌入模型提取 d-vector。
    支持在线注册和识别。

    规格: 说话人嵌入余弦相似度 >0.85（§26.3 验收）
    """

    def __init__(self, embedding_dim: int = SPEAKER_EMBEDDING_DIM,
                 device: str = 'cpu'):
        self.embedding_dim = embedding_dim
        self.device = device
        self._model = None

        # 注册表: name → embedding
        self._registry: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _load_model(self):
        """加载说话人嵌入模型"""
        if self._model is not None:
            return
        try:
            # 尝试加载 torch 模型
            import torch
            # 这里使用一个简化的嵌入模型
            # 实际应使用 ECAPA-TDNN 或 ResNetSE 等预训练模型
            self._model = "placeholder"  # 需真实模型文件
        except ImportError:
            self._model = "cpu_fallback"

    def extract_embedding(self, audio: np.ndarray) -> np.ndarray:
        """
        从音频段提取 d-vector。

        Args:
            audio: 形状 (N,) float32

        Returns:
            embedding: 形状 (embedding_dim,) float32
        """
        self._load_model()

        if self._model == "cpu_fallback":
            # CPU 降级: MFCC 统计量作为简易嵌入
            return self._extract_mfcc_embedding(audio)

        # 使用 PyTorch 模型提取
        try:
            import torch
            # TODO: 加载真实 ECAPA-TDNN / ResNetSE 模型
            # 临时返回随机嵌入（示意）
            return np.random.randn(self.embedding_dim).astype(np.float32)
        except Exception:
            return self._extract_mfcc_embedding(audio)

    def _extract_mfcc_embedding(self, audio: np.ndarray) -> np.ndarray:
        """使用 MFCC 统计量作为简易嵌入（CPU 降级路径）"""
        from scipy import signal

        if len(audio) < 512:
            return np.zeros(self.embedding_dim, dtype=np.float32)

        # STFT
        _, _, Sxx = signal.spectrogram(audio, fs=SAMPLE_RATE,
                                       nperseg=512, noverlap=256)

        # Mel 滤波（简化版）
        Sxx = np.abs(Sxx) + 1e-10
        log_mel = 10 * np.log10(Sxx[:32])  # 取前 32 个频带

        # 统计量
        stats = []
        for band in log_mel:
            stats.extend([np.mean(band), np.std(band), np.max(band)])

        stats = np.array(stats, dtype=np.float32)

        # 填充/截断到目标维度
        if len(stats) < self.embedding_dim:
            result = np.zeros(self.embedding_dim, dtype=np.float32)
            result[:len(stats)] = stats
        else:
            result = stats[:self.embedding_dim]

        # 归一化
        norm = np.linalg.norm(result)
        if norm > 0:
            result /= norm

        return result

    def register(self, name: str, audio: np.ndarray):
        """注册说话人（从参考音频提取嵌入）"""
        embedding = self.extract_embedding(audio)
        with self._lock:
            self._registry[name] = embedding

    def recognize(self, audio: np.ndarray) -> tuple:
        """
        识别说话人。

        Returns:
            (name: str, similarity: float)
        """
        if not self._registry:
            return ('unknown', 0.0)

        embedding = self.extract_embedding(audio)
        best_name = 'unknown'
        best_sim = -1.0

        with self._lock:
            for name, ref_emb in self._registry.items():
                sim = float(np.dot(embedding, ref_emb))
                if sim > best_sim:
                    best_sim = sim
                    best_name = name

        return (best_name, best_sim)

    def remove(self, name: str):
        """移除说话人注册"""
        with self._lock:
            self._registry.pop(name, None)

    def list_speakers(self) -> List[str]:
        return list(self._registry.keys())


# ── SpeakerSeparator（声纹分离器） ────────────────────────────────
class SpeakerSeparator:
    """
    声纹分离器，整合 ITD/ILD 定位 + 说话人嵌入识别。

    J47: 输出声纹标签 → action_gate/审计/面板。

    Usage:
        sep = SpeakerSeparator()
        sep.register_user("myself", ref_audio)
        result = sep.process_frame(left, right)
    """

    def __init__(self, mic_distance: float = 0.10):
        self.localizer = ITDILDProcessor(mic_distance=mic_distance)
        self.embedder = SpeakerEmbedder()

        # 声道缓冲区
        self._left_buf = deque(maxlen=64)
        self._right_buf = deque(maxlen=64)

        # 输出回调
        self.on_speaker_change: Optional[Callable[[str], None]] = None

        # 当前说话人
        self._current_speaker = 'unknown'
        self._speaker_lock = threading.Lock()

        # 统计
        self.total_frames = 0
        self.identified_frames = 0

    def register_user(self, name: str, ref_audio: np.ndarray):
        """注册用户声纹"""
        self.embedder.register(name, ref_audio)

    def process_frame(self, left: np.ndarray, right: np.ndarray) -> dict:
        """
        处理一对立体声帧。

        Args:
            left: 左声道帧 (320,)
            right: 右声道帧 (320,)

        Returns:
            {'speaker': str, 'azimuth': float, 'similarity': float}
        """
        self._left_buf.append(left)
        self._right_buf.append(right)
        self.total_frames += 1

        # 声源定位
        location = self.localizer.localize(left, right)

        # 说话人识别（每 10 帧做一次以节省算力）
        speaker = 'unknown'
        similarity = 0.0
        if self.total_frames % 10 == 0:
            audio = np.concatenate([
                np.concatenate(list(self._left_buf)),
                np.concatenate(list(self._right_buf))
            ])
            speaker, similarity = self.embedder.recognize(audio)

            if similarity > 0.85:  # §26.3 验收阈值
                self.identified_frames += 1

            with self._speaker_lock:
                if speaker != self._current_speaker:
                    self._current_speaker = speaker
                    if self.on_speaker_change:
                        self.on_speaker_change(speaker)

        result = {
            'speaker': speaker if similarity > 0.4 else 'unknown',
            'azimuth_deg': location['azimuth_deg'],
            'similarity': similarity,
            'location': location,
        }
        return result

    @property
    def current_speaker(self) -> str:
        return self._current_speaker

    @property
    def identification_rate(self) -> float:
        return self.identified_frames / max(self.total_frames, 1)

    def reset(self):
        self._left_buf.clear()
        self._right_buf.clear()
        self._current_speaker = 'unknown'
        self.total_frames = 0
        self.identified_frames = 0