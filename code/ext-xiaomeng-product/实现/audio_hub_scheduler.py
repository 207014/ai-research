"""
audio_hub_scheduler — 音频中枢调度器（Audio Hub Scheduler）

AEC（频域 FDAF-NLMS）→ NS（Wiener 谱减）→ VAD 接线 → 状态机调度 → 声纹打断。

设计依据：设计文档/音频中枢调度器_设计.md

红线：
  - 纯信号处理（AEC/NS），无 ML 参数
  - 不修改 memory/memory_persist/schema_lib/知识包
  - 不修改 learning/cognition/metacognition 模块
  - 不修改任何 .yaml 契约文件
  - voice_register/speaker_separator 只调接口不改实现

Dependencies:
  - numpy（傅里叶变换 / 信号处理）
  - speaker_separator（SpeakerEmbedder，只调接口）
"""

import time
import threading
import numpy as np
from typing import Optional, Callable
from collections import deque
from enum import Enum

# ── 常量 ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
FRAME_SIZE = 320               # 20ms @16kHz
FFT_LENGTH = 512               # 2xN, 50% overlap-save

# AEC
AEC_MU = 0.3                   # 归一化步长
AEC_EPSILON = 1e-6             # 防零除
DTD_THETA = 2.0                # 双端检测门限
DTD_EPSILON = 0.001            # 双端检测最低能量

# NS
NS_ALPHA_DECAY = 0.1           # 噪声下降跟踪速度
NS_ALPHA_RISE = 0.01           # 噪声上升跟踪速度
NS_DT = 0.020                  # 帧周期（20ms）
NS_G_MIN = 0.05                # 最大衰减 -26dB

# 状态机
SILENCE_ENDPOINT_MS = 300      # 静音超时
MIN_SPEECH_MS = 50             # 最小语音段

# 声纹打断
BARGE_EMBEDDING_MS = 400       # 嵌入段时长
BARGE_EMBEDDING_CACHE_MS = 500 # 嵌入缓存有效期
CONFIRM_WINDOW_SIM = 0.85      # 声纹确认阈值
AI_SELF_SIM = 0.90             # AI 自身音色阈值


# ══════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════

def compute_rms(frame: np.ndarray) -> float:
    """计算帧的 RMS 能量"""
    return float(np.sqrt(np.mean(frame ** 2)))


# ══════════════════════════════════════════════════════════════════
# 1. AEC — 频域自适应滤波回声消除（FDAF-NLMS）
# ══════════════════════════════════════════════════════════════════

class AcousticEchoCanceler:
    """
    频域自适应回声消除器（FDAF-NLMS）。

    使用 512 点 FFT（overlap-save）的频域分块自适应滤波，
    纯信号处理，无 ML 参数。

    Reference:
      - 设计文档 §2
      - FDAF: Frequency-Domain Adaptive Filter with overlap-save
    """

    def __init__(self, frame_size: int = FRAME_SIZE,
                 fft_length: int = FFT_LENGTH,
                 mu: float = AEC_MU):
        """
        Args:
            frame_size: 帧大小（采样点数）
            fft_length: FFT 长度（FDAF 状态缓冲长度）
            mu: 归一化步长
        """
        self.frame_size = frame_size
        self.fft_length = fft_length
        self.mu = mu

        # 频域自适应滤波器 W(k) in C^(L/2+1) — 匹配 rfft 输出维度
        self._filter = np.zeros(fft_length // 2 + 1, dtype=complex)

        # overlap-save 状态缓冲（长度 L，每次移入 N 个新样点）
        self._mic_buf = np.zeros(fft_length, dtype=np.float32)
        self._ref_buf = np.zeros(fft_length, dtype=np.float32)

        # 双端检测状态
        self._dtd_active = False
        self._dtd_frozen_frames = 0
        self._dtd_recovery_frames = 0

        # 统计
        self.total_frames = 0
        self.dtd_frames = 0

    def _update_overlap_buffer(self, buf: np.ndarray,
                                new_frame: np.ndarray) -> np.ndarray:
        """
        更新 overlap-save 状态缓冲：
          丢弃前 N 个老样点，移入 N 个新样点 -> 返回 FFT-ready 向量。
        """
        n = self.frame_size
        buf[:-n] = buf[n:]        # 左移：丢弃前 N，保留后 L-N
        buf[-n:] = new_frame      # 末尾写入新 N 样点
        return buf

    def process(self, mic_frame: np.ndarray,
                ref_frame: np.ndarray) -> np.ndarray:
        """
        处理一帧麦克风音频，返回去回声后的帧。

        Args:
            mic_frame: 麦克风帧 (320,) float32
            ref_frame: 参考信号帧 (320,) float32（来自 AudioPlayer）

        Returns:
            clean_frame: 去回声后帧 (320,) float32
        """
        self.total_frames += 1

        # 防错
        if len(mic_frame) != self.frame_size:
            if len(mic_frame) < self.frame_size:
                mic_frame = np.pad(mic_frame, (0, self.frame_size - len(mic_frame)))
            else:
                mic_frame = mic_frame[:self.frame_size]
        if len(ref_frame) != self.frame_size:
            if len(ref_frame) < self.frame_size:
                ref_frame = np.pad(ref_frame, (0, self.frame_size - len(ref_frame)))
            else:
                ref_frame = ref_frame[:self.frame_size]

        # ── 双端检测（DTD） ──
        mic_rms = compute_rms(mic_frame)
        ref_rms = compute_rms(ref_frame)

        if (mic_rms > DTD_THETA * ref_rms) and (mic_rms > DTD_EPSILON):
            self._dtd_active = True
            self._dtd_frozen_frames += 1
            self.dtd_frames += 1
        else:
            self._dtd_active = False
            self._dtd_frozen_frames = 0

        # ── FDAF 处理（overlap-save） ──
        # 更新状态缓冲 -> 取全 L 点 FFT
        mic_ol = self._update_overlap_buffer(self._mic_buf, mic_frame)
        ref_ol = self._update_overlap_buffer(self._ref_buf, ref_frame)

        # FFT（L 点 -> L/2+1 点复数）
        X = np.fft.rfft(mic_ol, n=self.fft_length)
        D = np.fft.rfft(ref_ol, n=self.fft_length)

        # 频域滤波：估计回声
        E_hat = self._filter * D

        # 误差频域
        E = X - E_hat

        # IFFT -> overlap-save 取后 N 点输出
        e_full = np.fft.irfft(E, n=self.fft_length)
        output = e_full[self.fft_length - self.frame_size:].copy().astype(np.float32)

        # ── NLMS 频域更新（无 DTD 时） ──
        if not self._dtd_active:
            # 归一化步长：|D(k)|^2 + epsilon
            D_power = np.abs(D) ** 2
            norm_factor = D_power + AEC_EPSILON

            # 更新: W(k) += mu * E(k) * conj(D(k)) / (|D(k)|^2 + epsilon)
            update = self.mu * E * np.conj(D) / norm_factor
            self._filter += update

            # 梯度约束：时域置后 N 点为零（严格 overlap-save）
            w_full = np.fft.irfft(self._filter, n=self.fft_length)
            w_full[self.fft_length - self.frame_size:] = 0.0
            self._filter = np.fft.rfft(w_full, n=self.fft_length)

        return output

    def soft_reset(self):
        """软重置：衰减滤波器系数（用于状态机 IDLE->LISTEN）"""
        self._filter *= 0.5

    def hard_reset(self):
        """硬重置：清零滤波器系数"""
        self._filter.fill(0.0 + 0.0j)
        self._dtd_active = False
        self._dtd_frozen_frames = 0
        self._dtd_recovery_frames = 0
        self._mic_buf.fill(0.0)
        self._ref_buf.fill(0.0)

    @property
    def is_dtd_active(self) -> bool:
        return self._dtd_active

    @property
    def dtd_frozen_frames(self) -> int:
        return self._dtd_frozen_frames

    def get_stats(self) -> dict:
        return {
            'total_frames': self.total_frames,
            'dtd_frames': self.dtd_frames,
            'dtd_active': self._dtd_active,
        }


# ══════════════════════════════════════════════════════════════════
# 2. NS — 谱减法降噪（Wiener 滤波 + 最小值跟踪噪声估计）
# ══════════════════════════════════════════════════════════════════

class NoiseSuppressor:
    """
    频域谱减法降噪。

    使用最小值跟踪（minimum statistics）估计噪声功率谱，
    Wiener 增益抑制平稳噪声。

    Reference:
      - 设计文档 §3
      - Martin, "Noise Power Spectral Density Estimation ...", 2001
    """

    def __init__(self, fft_length: int = FFT_LENGTH,
                 alpha_decay: float = NS_ALPHA_DECAY,
                 alpha_rise: float = NS_ALPHA_RISE,
                 g_min: float = NS_G_MIN):
        """
        Args:
            fft_length: FFT 长度（应与 AEC 一致）
            alpha_decay: 噪声下降跟踪速度
            alpha_rise: 噪声上升跟踪速度
            g_min: 最小增益（最大衰减）
        """
        self.fft_length = fft_length
        self.alpha_decay = alpha_decay
        self.alpha_rise = alpha_rise
        self.g_min = g_min

        n_bins = fft_length // 2 + 1
        # 噪声功率谱估计（每个频点独立跟踪）
        self._noise_psd = np.ones(n_bins, dtype=np.float64) * 1e-6

        # 统计
        self.total_frames = 0
        self.avg_gain = 1.0
        self._frame_dt = NS_DT

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        处理一帧音频（已去回声），返回降噪后帧。

        Args:
            frame: 输入帧 (320,) float32（已去回声）

        Returns:
            output: 降噪后帧 (320,) float32
        """
        self.total_frames += 1

        # FFT（使用与 AEC 相同的 FFT 长度）
        X = np.fft.rfft(frame, n=self.fft_length)
        mag_spec = np.abs(X)
        power_spec = mag_spec ** 2

        # ── 最小值跟踪噪声估计 ──
        for k in range(len(power_spec)):
            if power_spec[k] < self._noise_psd[k]:
                self._noise_psd[k] += self.alpha_decay * (power_spec[k] - self._noise_psd[k])
            else:
                self._noise_psd[k] += self.alpha_rise * self._frame_dt

        # ── Wiener 增益 ──
        signal_psd = np.maximum(power_spec - self._noise_psd, 0.0)
        gain = signal_psd / (power_spec + 1e-10)
        gain = np.clip(gain, self.g_min, 1.0)

        self.avg_gain = float(np.mean(gain))

        # 应用增益 -> IFFT
        Y = X * gain
        output = np.fft.irfft(Y, n=self.fft_length)[:len(frame)].copy().astype(np.float32)

        return output

    def reset(self):
        """重置噪声估计"""
        n_bins = self.fft_length // 2 + 1
        self._noise_psd = np.ones(n_bins, dtype=np.float64) * 1e-6
        self.avg_gain = 1.0

    def get_noise_floor(self) -> float:
        """获取整体噪声底噪估计（dB）"""
        return float(10 * np.log10(np.mean(self._noise_psd) + 1e-10))

    def get_stats(self) -> dict:
        return {
            'avg_gain': self.avg_gain,
            'total_frames': self.total_frames,
            'noise_floor_db': self.get_noise_floor(),
        }


# ══════════════════════════════════════════════════════════════════
# 3. 状态机 — AudioStateMachine
# ══════════════════════════════════════════════════════════════════

class AudioState(Enum):
    """音频中枢状态枚举"""
    IDLE = "idle"
    LISTEN = "listen"
    PROCESS = "process"
    SPEAK = "speak"
    BARGE_IN = "barge_in"


class AudioStateMachine:
    """
    流式状态机调度器。

    状态: IDLE -> LISTEN -> PROCESS -> SPEAK -> (IDLE 或 BARGE_IN)

    每态明确定义四路开关（麦克风/扬声器/ASR/声纹）。

    Reference:
      - 设计文档 §4
    """

    # 四路开关定义
    _SWITCHES = {
        AudioState.IDLE:     {'mic': False, 'speaker': False, 'asr': False, 'voiceprint': False},
        AudioState.LISTEN:   {'mic': True,  'speaker': False, 'asr': True,  'voiceprint': True},
        AudioState.PROCESS:  {'mic': False, 'speaker': False, 'asr': False, 'voiceprint': False},
        AudioState.SPEAK:    {'mic': True,  'speaker': True,  'asr': False, 'voiceprint': True},
        AudioState.BARGE_IN: {'mic': True,  'speaker': False, 'asr': True,  'voiceprint': True},
    }

    # 合法转换表
    _TRANSITIONS = {
        AudioState.IDLE:     {AudioState.LISTEN},
        AudioState.LISTEN:   {AudioState.PROCESS, AudioState.IDLE},
        AudioState.PROCESS:  {AudioState.SPEAK, AudioState.IDLE},
        AudioState.SPEAK:    {AudioState.IDLE, AudioState.BARGE_IN},
        AudioState.BARGE_IN: {AudioState.LISTEN, AudioState.IDLE},
    }

    def __init__(self):
        self.state = AudioState.IDLE

        # 事件回调
        self.on_enter_idle: Optional[Callable] = None
        self.on_enter_listen: Optional[Callable] = None
        self.on_enter_process: Optional[Callable] = None
        self.on_enter_speak: Optional[Callable] = None
        self.on_enter_barge_in: Optional[Callable] = None
        self.on_transition: Optional[Callable[[AudioState, AudioState], None]] = None

        # VAD 状态跟踪
        self._vad_speech_start_time = 0.0
        self._vad_active = False
        self._silence_frame_count = 0
        self._min_speech_frames = int(MIN_SPEECH_MS / 20)          # 50ms
        self._silence_endpoint_frames = int(SILENCE_ENDPOINT_MS / 20)  # 300ms

        # 打断预检测
        self._pending_barge = False

        # 统计
        self.transition_count = 0
        self._last_transition_time = 0.0

    # ── 状态查询 ──

    @property
    def mic_enabled(self) -> bool:
        return self._SWITCHES[self.state]['mic']

    @property
    def speaker_enabled(self) -> bool:
        return self._SWITCHES[self.state]['speaker']

    @property
    def asr_enabled(self) -> bool:
        return self._SWITCHES[self.state]['asr']

    @property
    def voiceprint_enabled(self) -> bool:
        return self._SWITCHES[self.state]['voiceprint']

    @property
    def is_vad_active(self) -> bool:
        return self._vad_active

    @property
    def silence_frame_count(self) -> int:
        return self._silence_frame_count

    # ── VAD 事件 ──

    def on_vad_speech(self, timestamp: float):
        """VAD 检测到语音开始"""
        self._vad_active = True
        self._silence_frame_count = 0

        if self.state == AudioState.IDLE:
            self._transition(AudioState.LISTEN)
        elif self.state == AudioState.SPEAK:
            # SPEAK 中检测到语音 -> 启动打断预检测
            self._pending_barge = True

    def on_vad_silence(self):
        """VAD 检测到静音（持续 300ms）"""
        self._vad_active = False

        if self.state == AudioState.LISTEN:
            self._transition(AudioState.PROCESS)
        elif self.state == AudioState.BARGE_IN:
            self._transition(AudioState.LISTEN)

    def on_asr_complete(self):
        """ASR 转录完成"""
        if self.state == AudioState.LISTEN:
            self._transition(AudioState.PROCESS)

    def on_response_ready(self):
        """回应生成完毕"""
        if self.state == AudioState.PROCESS:
            self._transition(AudioState.SPEAK)

    def on_tts_complete(self):
        """TTS 播放完成"""
        if self.state == AudioState.SPEAK:
            self._transition(AudioState.IDLE)

    def on_voiceprint_confirm(self, is_registered_user: bool):
        """声纹确认结果"""
        if self.state == AudioState.SPEAK and self._pending_barge:
            if is_registered_user:
                self._transition(AudioState.BARGE_IN)
            # 非登记人 -> 不清除 _pending_barge，继续 VAD+ASR 降级
        elif self.state == AudioState.IDLE and is_registered_user:
            self._transition(AudioState.LISTEN)

    def on_manual_cancel(self):
        """手动取消（UI 按钮）：从任何状态回到 IDLE"""
        self._transition(AudioState.IDLE)

    # ── 帧级 VAD 更新 ──

    def update_vad_frame(self, is_speech: bool, timestamp: float):
        """
        用一帧 VAD 判定更新内部计数。

        Args:
            is_speech: 本帧是否判定为语音
            timestamp: 当前时间戳
        """
        if is_speech:
            self._silence_frame_count = 0
            if not self._vad_active:
                self._vad_active = True
                self._vad_speech_start_time = timestamp
                self.on_vad_speech(timestamp)
        else:
            self._silence_frame_count += 1
            if self._vad_active:
                if self._silence_frame_count >= self._silence_endpoint_frames:
                    self._vad_active = False
                    self.on_vad_silence()

    # ── 状态转换 ──

    def _transition(self, target: AudioState):
        """执行状态转换（原子操作）"""
        if target not in self._TRANSITIONS.get(self.state, set()):
            # 非法转换：静默拒绝
            return

        old_state = self.state
        self.state = target
        self.transition_count += 1
        self._last_transition_time = time.time()

        # 状态进入时的清理
        if target == AudioState.IDLE:
            self._pending_barge = False
            if self.on_enter_idle:
                self.on_enter_idle()
        elif target == AudioState.LISTEN:
            self._silence_frame_count = 0
            if self.on_enter_listen:
                self.on_enter_listen()
        elif target == AudioState.PROCESS:
            self._pending_barge = False
            if self.on_enter_process:
                self.on_enter_process()
        elif target == AudioState.SPEAK:
            if self.on_enter_speak:
                self.on_enter_speak()
        elif target == AudioState.BARGE_IN:
            self._pending_barge = False
            if self.on_enter_barge_in:
                self.on_enter_barge_in()

        if self.on_transition:
            self.on_transition(old_state, target)

    def can_transition(self, target: AudioState) -> bool:
        """检查是否可转换到 target"""
        return target in self._TRANSITIONS.get(self.state, set())

    def reset(self):
        """重置到 IDLE"""
        self.state = AudioState.IDLE
        self._vad_active = False
        self._silence_frame_count = 0
        self._pending_barge = False

    def get_stats(self) -> dict:
        return {
            'state': self.state.value,
            'transition_count': self.transition_count,
            'vad_active': self._vad_active,
            'mic_enabled': self.mic_enabled,
            'speaker_enabled': self.speaker_enabled,
            'asr_enabled': self.asr_enabled,
            'voiceprint_enabled': self.voiceprint_enabled,
        }


# ══════════════════════════════════════════════════════════════════
# 4. 声纹感知打断 — SpeakerAwareBargeIn
# ══════════════════════════════════════════════════════════════════

class SpeakerAwareBargeIn:
    """
    声纹感知打断检测器。

    在 VAD 通后，通过 SpeakerEmbedder 提取说话人嵌入，
    由 identify 确认是否已登记人类，只有登记人才允许打断。

    降级路径：
      - 无声纹模块 -> 回退纯 VAD（返回 'fallback'）
      - 声纹不可用（模型加载失败）-> 同上
      - 未知说话人 -> 回退 ASR 首词确认

    Reference:
      - 设计文档 §5
    """

    def __init__(self, speaker_embedder=None, voice_register=None):
        """
        Args:
            speaker_embedder: SpeakerEmbedder 实例（可选）
            voice_register: VoiceRegister 实例（可选，不存在时用 embedder.recognize）
        """
        self._embedder = speaker_embedder
        self._voice_register = voice_register
        self._enabled = (speaker_embedder is not None)

        # 嵌入缓存
        self._cached_result = None
        self._cache_time = 0.0
        self._cache_valid_ms = BARGE_EMBEDDING_CACHE_MS

        # 音频累积段（400ms = 20 帧）
        self._segment_buffer = deque(maxlen=int(BARGE_EMBEDDING_MS / 20))

        # 记录
        self.total_attempts = 0
        self.voiceprint_allowed = 0
        self.voiceprint_blocked = 0
        self.fallback_allowed = 0

    def feed_frame(self, frame: np.ndarray):
        """向段缓冲推入一帧"""
        self._segment_buffer.append(frame)

    def clear_segment(self):
        """清空段缓冲"""
        self._segment_buffer.clear()

    def check(self) -> str:
        """
        执行声纹检查。

        Returns:
            'allow'    -> 已登记说话人，允许打断
            'block'    -> AI 自声/环境声，阻止打断
            'fallback' -> 无法确认，回退 ASR 首词确认
        """
        self.total_attempts += 1

        if not self._enabled:
            self.fallback_allowed += 1
            return 'fallback'

        # 累积 400ms 段
        if len(self._segment_buffer) < int(BARGE_EMBEDDING_MS / 20):
            return 'fallback'

        # 缓存检查
        now = time.time()
        if self._cached_result is not None and \
           (now - self._cache_time) * 1000 < self._cache_valid_ms:
            return self._cached_result

        # 构建 400ms 音频段
        segments = list(self._segment_buffer)
        audio_segment = np.concatenate(segments).astype(np.float32)

        # 提取嵌入（只调接口，不改实现）
        try:
            emb = self._embedder.extract_embedding(audio_segment)
        except Exception:
            self.fallback_allowed += 1
            return 'fallback'

        # 识别说话人
        if self._voice_register is not None:
            try:
                speaker_id, similarity = self._voice_register.identify(audio_segment)
            except Exception:
                try:
                    speaker_id, similarity = self._embedder.recognize(audio_segment)
                except Exception:
                    self.fallback_allowed += 1
                    return 'fallback'
        else:
            try:
                speaker_id, similarity = self._embedder.recognize(audio_segment)
            except Exception:
                self.fallback_allowed += 1
                return 'fallback'

        # ── 决策逻辑 ──
        if speaker_id == 'system' and similarity > AI_SELF_SIM:
            # AI 自身声音 -> AEC 残留，不打断
            self.voiceprint_blocked += 1
            self._cached_result = 'block'
            self._cache_time = now
            return 'block'

        if similarity > CONFIRM_WINDOW_SIM:
            # 高相似度 -> 已登记说话人
            self.voiceprint_allowed += 1
            self._cached_result = 'allow'
            self._cache_time = now
            return 'allow'

        # 相似度过低 -> 环境声/未知
        self.voiceprint_blocked += 1
        self._cached_result = 'block'
        self._cache_time = now
        return 'block'

    def reset_cache(self):
        """清空缓存"""
        self._cached_result = None
        self._cache_time = 0.0
        self._segment_buffer.clear()

    def get_stats(self) -> dict:
        return {
            'enabled': self._enabled,
            'total_attempts': self.total_attempts,
            'voiceprint_allowed': self.voiceprint_allowed,
            'voiceprint_blocked': self.voiceprint_blocked,
            'fallback_allowed': self.fallback_allowed,
        }


# ══════════════════════════════════════════════════════════════════
# 5. 音频中枢整合类 — AudioHubScheduler（线程安全）
# ══════════════════════════════════════════════════════════════════

class AudioHubScheduler:
    """
    音频中枢调度器。

    整合 AEC -> NS -> VAD -> 状态机 -> 声纹打断 为一条完整管线。

    调用方式（由 ConversationHandler._audio_callback 每 20ms 调用一次）:
        hub = AudioHubScheduler(vad_model, speaker_embedder=...)
        cleaned_frame, event = hub.process_frame(mic_frame)

    线程安全：内部使用锁保护状态机切换。
    """

    def __init__(self, vad_model=None,
                 speaker_embedder=None,
                 voice_register=None,
                 frame_size: int = FRAME_SIZE):
        """
        Args:
            vad_model: SileroVAD 实例（单帧 predict 接口）
            speaker_embedder: SpeakerEmbedder 实例（可选）
            voice_register: VoiceRegister 实例（可选）
            frame_size: 帧大小
        """
        self.frame_size = frame_size
        self._vad_model = vad_model

        # 管线组件
        self.aec = AcousticEchoCanceler(frame_size=frame_size)
        self.ns = NoiseSuppressor()
        self.state_machine = AudioStateMachine()
        self.barge_in = SpeakerAwareBargeIn(
            speaker_embedder=speaker_embedder,
            voice_register=voice_register,
        )

        # 参考信号获取（由外部注入）
        self._get_reference: Optional[Callable[[], Optional[np.ndarray]]] = None

        # 线程安全
        self._lock = threading.Lock()

        # 是否启用 NS（可被 perf_governor 动态关闭）
        self.ns_enabled = True

        # VAD 阈值（可被自适应补偿）
        self.vad_threshold = 0.50

        # 事件回调（由 ConversationHandler 设置）
        self.on_speech_detected: Optional[Callable] = None
        self.on_barge_in: Optional[Callable] = None
        self.on_state_change: Optional[Callable[[AudioState, AudioState], None]] = None

        # 设置状态机回调转发
        self.state_machine.on_enter_idle = self._on_enter_idle
        self.state_machine.on_enter_listen = self._on_enter_listen
        self.state_machine.on_enter_speak = self._on_enter_speak
        self.state_machine.on_enter_barge_in = self._on_enter_barge_in
        self.state_machine.on_enter_process = self._on_enter_process
        self.state_machine.on_transition = self._on_transition

        # 统计
        self.total_frames = 0

    # ── 公开控制 ──

    def set_reference_source(self, get_ref: Callable[[], Optional[np.ndarray]]):
        """设置参考信号获取函数（AudioPlayer.get_reference_buffer）"""
        self._get_reference = get_ref

    def set_vad_threshold(self, threshold: float):
        """动态调整 VAD 阈值"""
        self.vad_threshold = threshold

    def set_ns_enabled(self, enabled: bool):
        """动态开关降噪（perf_governor 调用）"""
        self.ns_enabled = enabled

    def set_speaker_embedder(self, embedder):
        """动态设置说话人嵌入器"""
        self.barge_in._embedder = embedder
        self.barge_in._enabled = embedder is not None
        self.barge_in.reset_cache()

    def bypass_aec(self) -> bool:
        """AEC 是否处于旁路状态（无有效参考信号）"""
        ref = self._get_reference() if self._get_reference else None
        return ref is None or len(ref) == 0

    # ── 核心处理 ──

    def process_frame(self, mic_frame: np.ndarray):
        """
        处理一帧麦克风音频。

        Args:
            mic_frame: 麦克风 PCM (320,) float32

        Returns:
            (cleaned_frame, event)
              cleaned_frame: 处理后音频帧 (320,) float32
              event: 事件字符串
                     '' (无事件) | 'barge_in' | 'silence_timeout'
        """
        with self._lock:
            self.total_frames += 1
            event = ''

            # ── 步骤 1：AEC（回声消除） ──
            ref_frame = np.zeros(self.frame_size, dtype=np.float32)
            if self._get_reference is not None:
                ref_buf = self._get_reference()
                if ref_buf is not None and len(ref_buf) > 0:
                    if len(ref_buf) >= self.frame_size:
                        ref_frame = np.frombuffer(ref_buf, dtype=np.float32)[-self.frame_size:]
                    else:
                        ref_arr = np.frombuffer(ref_buf, dtype=np.float32)
                        ref_frame = np.pad(ref_arr, (0, self.frame_size - len(ref_arr)))

            aec_output = self.aec.process(mic_frame, ref_frame)

            # ── 步骤 2：NS（降噪，可选关闭） ──
            ns_output = aec_output
            if self.ns_enabled:
                ns_output = self.ns.process(aec_output)

            # ── 步骤 3：VAD（语音活动检测） ──
            vad_prob = 0.0
            is_speech = False
            if self._vad_model is not None:
                vad_prob = self._vad_model.predict(ns_output)
                is_speech = vad_prob > self.vad_threshold

            # ── 步骤 4：状态机 ──
            self.state_machine.update_vad_frame(is_speech, time.time())

            # ── 步骤 5：声纹打断检测 ──
            if self.state_machine.state == AudioState.SPEAK and self.state_machine.is_vad_active:
                self.barge_in.feed_frame(ns_output)

                if self.state_machine._pending_barge:
                    result = self.barge_in.check()
                    if result == 'allow':
                        self.state_machine.on_voiceprint_confirm(True)
                        event = 'barge_in'
                    # 'block' -> 不打断
                    # 'fallback' -> 由外部 BargeInDetector 处理

            # ── 确定返回事件 ──
            if self.state_machine.state == AudioState.BARGE_IN:
                event = 'barge_in'
            elif self.state_machine.state == AudioState.PROCESS and \
                 not self.state_machine.is_vad_active and \
                 self.state_machine.silence_frame_count >= \
                 int(SILENCE_ENDPOINT_MS / 20):
                event = 'silence_timeout'

            return (ns_output, event)

    # ── 状态机事件转发 ──

    def _on_enter_idle(self):
        """进入 IDLE 状态"""
        self.barge_in.reset_cache()

    def _on_enter_listen(self):
        """进入 LISTEN 状态"""
        self.aec.soft_reset()
        self.barge_in.reset_cache()
        if self.on_speech_detected:
            self.on_speech_detected()

    def _on_enter_process(self):
        """进入 PROCESS 状态"""
        pass

    def _on_enter_speak(self):
        """进入 SPEAK 状态"""
        self.barge_in.reset_cache()

    def _on_enter_barge_in(self):
        """进入 BARGE_IN 状态"""
        self.barge_in.reset_cache()
        if self.on_barge_in:
            self.on_barge_in()

    def _on_transition(self, old_state: AudioState, new_state: AudioState):
        """状态转换通知"""
        if self.on_state_change:
            self.on_state_change(old_state, new_state)

    # ── 重置 / 统计 ──

    def reset(self):
        """重置所有组件"""
        with self._lock:
            self.aec.hard_reset()
            self.ns.reset()
            self.state_machine.reset()
            self.barge_in.reset_cache()
            self.total_frames = 0

    def get_stats(self) -> dict:
        """获取完整统计"""
        with self._lock:
            return {
                'total_frames': self.total_frames,
                'state': self.state_machine.state.value,
                'aec': self.aec.get_stats(),
                'ns': self.ns.get_stats(),
                'state_machine': self.state_machine.get_stats(),
                'barge_in': self.barge_in.get_stats(),
                'ns_enabled': self.ns_enabled,
                'vad_threshold': self.vad_threshold,
            }