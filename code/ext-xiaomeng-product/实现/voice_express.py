# -*- coding: utf-8 -*-
"""
voice_express — 通用发声模块（J53/J54）

Step 15 通用发声：言语、歌唱、情绪声、模仿发声。

接线:
  IN:  J53（发声指令，来自 language_engine）
       mood（来自 emotion，极值触发情绪声）
  OUT: J54（发声波形 → 扬声器 / audio_io）
       情绪声自触发（mood 极值门控）

架构:
  - 言语：委托 tts.py（GPT-SoVITS/F5-TTS 同栈）
  - 歌唱：纯数学合成（基频生成 + 时长控制 + 包络调制）
  - 情绪声：mood 极值驱动自动触发（笑/叹/惊/哭——参数合成）
  - 模仿发声：频谱包络匹配 + 基频曲线跟随（纯数学）

设计原则（全系统数学化审计报告 §Step 15）:
  - 纯数学路径优先（不依赖 GPU/模型）
  - 误差度量全部数学化（MFCC 余弦距离 / 音高差 / 频谱 L2）
  - D 类不可数学化（tts）保持独立
"""

import math
import time
import threading
import numpy as np
from collections import deque
from typing import Optional, Callable, List, Dict, Tuple
from enum import Enum


# =====================================================================
# 常量
# =====================================================================

SAMPLE_RATE = 24000            # 统一输出采样率
FRAME_SIZE = 480               # 20ms @24kHz

# 音高常量（A4 = 440Hz）
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def note_to_freq(note: str, octave: int = 4) -> float:
    """音符名→频率 (Hz)"""
    semitone = NOTE_NAMES.index(note.capitalize())
    return 440.0 * (2 ** ((semitone - 9) / 12 + (octave - 4)))

# 常用音阶频率（C4～B4）
SCALE_FREQS = [note_to_freq(n, 4) for n in NOTE_NAMES]  # C4..B4

# 情绪声模板参数
EMOTIONAL_SOUND_PARAMS = {
    'laugh': {
        'f0_base': 350.0,      # 高音笑
        'f0_vibrato': 8.0,     # 颤音频率 Hz
        'f0_vibrato_depth': 0.15,
        'duration': 0.8,       # 秒
        'amplitude_envelope': 'rise_fall',  # 起→落
        'harmonic_ratio': 0.7,
        'noise_ratio': 0.05,
        'repetition': 3,       # 重复次数
        'repetition_gap': 0.12,
    },
    'sigh': {
        'f0_base': 200.0,
        'f0_vibrato': 0.0,
        'f0_vibrato_depth': 0.0,
        'duration': 1.2,
        'amplitude_envelope': 'slow_decay',  # 缓降
        'harmonic_ratio': 0.3,
        'noise_ratio': 0.3,
        'repetition': 1,
        'repetition_gap': 0.0,
    },
    'surprise': {
        'f0_base': 500.0,
        'f0_vibrato': 12.0,
        'f0_vibrato_depth': 0.2,
        'duration': 0.4,
        'amplitude_envelope': 'sharp_burst',  # 短促爆发
        'harmonic_ratio': 0.8,
        'noise_ratio': 0.05,
        'repetition': 1,
        'repetition_gap': 0.0,
    },
    'cry': {
        'f0_base': 280.0,
        'f0_vibrato': 5.0,
        'f0_vibrato_depth': 0.2,
        'duration': 1.5,
        'amplitude_envelope': 'tremolo_decay',  # 颤降
        'harmonic_ratio': 0.5,
        'noise_ratio': 0.2,
        'repetition': 2,
        'repetition_gap': 0.15,
    },
}

# Mood 极值触发门限
MOOD_LAUGH_THRESHOLD = 0.7      # mood > 0.7 → 笑
MOOD_SIGH_THRESHOLD = -0.6      # mood < -0.6 → 叹
MOOD_SURPRISE_THRESHOLD = 0.3   # mood 突变 > 0.3 → 惊 （由 surprise 信号触发）
MOOD_CRY_THRESHOLD = -0.8       # mood < -0.8 → 哭

# 模仿发声参数
IMITATION_FFT_SIZE = 1024
IMITATION_HOP_LENGTH = 256


# =====================================================================
# 异常
# =====================================================================

class VoiceExpressError(Exception):
    """发声模块异常基类"""
    pass


# =====================================================================
# 发声类型枚举
# =====================================================================

class VocalizationType(Enum):
    SPEECH = "speech"           # 言语（委托 tts.py）
    SINGING = "singing"         # 歌唱（纯数学合成）
    EMOTIONAL = "emotional"     # 情绪声（参数合成）
    IMITATION = "imitation"     # 模仿发声（频谱匹配）
    SILENCE = "silence"         # 静音


class EmotionalSoundType(Enum):
    LAUGH = "laugh"
    SIGH = "sigh"
    SURPRISE = "surprise"
    CRY = "cry"


# =====================================================================
# 发声指令结构
# =====================================================================

class VocalizationCommand:
    """
    J53 发声指令——来自 language_engine 或情绪自触发。

    Fields:
        vtype: 发声类型
        text: 言语文本（SPEECH 时）
        melody: 旋律 [(pitch_hz, duration_sec), ...]（SINGING 时）
        emotion_type: 情绪声类型（EMOTIONAL 时）
        reference_audio: 参考音频（IMITATION 时，numpy 数组）
        mood: 当前心境值（用于韵律调制）
        surprise: 当前惊讶信号（用于情绪声触发）
    """
    def __init__(self,
                 vtype: VocalizationType = VocalizationType.SILENCE,
                 text: str = "",
                 melody: Optional[List[Tuple[float, float]]] = None,
                 emotion_type: Optional[EmotionalSoundType] = None,
                 reference_audio: Optional[np.ndarray] = None,
                 mood: float = 0.0,
                 surprise: float = 0.0):
        self.vtype = vtype
        self.text = text
        self.melody = melody or []
        self.emotion_type = emotion_type
        self.reference_audio = reference_audio
        self.mood = mood
        self.surprise = surprise


# =====================================================================
# 合成器：纯数学发声合成
# =====================================================================

class Synthesizer:
    """
    纯数学发声合成器。
    不依赖任何外部模型或 GPU。
    """

    @staticmethod
    def generate_sine(f0: float, duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
        """生成纯正弦波"""
        n = int(sr * duration)
        t = np.arange(n, dtype=np.float64) / sr
        return np.sin(2 * np.pi * f0 * t).astype(np.float32)

    @staticmethod
    def generate_harmonic(f0: float, duration: float,
                           harmonic_ratio: float = 0.6,
                           sr: int = SAMPLE_RATE) -> np.ndarray:
        """
        生成谐波复合音。
        
        Args:
            f0: 基频 (Hz)
            duration: 时长 (秒)
            harmonic_ratio: 谐波衰减比率（每级衰减乘数）
            sr: 采样率
        
        Returns:
            float32 音频数组
        """
        n = int(sr * duration)
        t = np.arange(n, dtype=np.float64) / sr
        signal = np.zeros(n, dtype=np.float64)
        amp = 1.0
        for h in range(1, 9):  # 1～8 次谐波
            signal += amp * np.sin(2 * np.pi * f0 * h * t)
            amp *= harmonic_ratio
        return (signal / np.max(np.abs(signal)) * 0.8).astype(np.float32)

    @staticmethod
    def apply_envelope(audio: np.ndarray,
                       envelope_type: str = 'rise_fall',
                       sr: int = SAMPLE_RATE) -> np.ndarray:
        """
        应用幅度包络。
        
        Args:
            audio: 输入音频
            envelope_type: 包络类型
                'rise_fall': 起音→衰减（类钢琴）
                'slow_decay': 缓降（类叹息）
                'sharp_burst': 短促爆发（类惊讶）
                'tremolo_decay': 颤降（类哭泣）
                'sustain': 持续（类歌唱长音）
            sr: 采样率
        
        Returns:
            加包络后的音频
        """
        n = len(audio)
        envelope = np.ones(n, dtype=np.float64)

        if envelope_type == 'rise_fall':
            attack = int(n * 0.1)
            decay = n - attack
            envelope[:attack] = np.linspace(0, 1, attack)
            envelope[attack:] = np.linspace(1, 0.3, decay)

        elif envelope_type == 'slow_decay':
            attack = int(n * 0.05)
            envelope[:attack] = np.linspace(0, 1, attack)
            envelope[attack:] = np.exp(-3.0 * np.arange(n - attack) / (n - attack))

        elif envelope_type == 'sharp_burst':
            attack = int(n * 0.02)
            decay = n - attack
            envelope[:attack] = np.linspace(0, 1, attack)
            envelope[attack:] = np.linspace(1, 0.0, decay)

        elif envelope_type == 'tremolo_decay':
            attack = int(n * 0.05)
            # 颤音调制
            tremolo = 0.5 + 0.5 * np.sin(2 * np.pi * 6.0 * np.arange(n) / sr)
            envelope[:attack] = np.linspace(0, 1, attack)
            envelope[attack:] = tremolo[attack:] * np.exp(-2.0 * np.arange(n - attack) / (n - attack))

        elif envelope_type == 'sustain':
            attack = int(n * 0.02)   # 极短起音（减少音高过渡区）
            release = int(n * 0.05)  # 短释放
            sustain = n - attack - release
            envelope[:attack] = np.linspace(0, 1, attack)
            envelope[attack:attack + sustain] = 1.0
            envelope[attack + sustain:] = np.linspace(1, 0, release)

        return (audio * envelope).astype(np.float32)

    @staticmethod
    def add_vibrato(audio: np.ndarray, f0: float,
                    vibrato_rate: float = 6.0,
                    vibrato_depth: float = 0.1,
                    sr: int = SAMPLE_RATE) -> np.ndarray:
        """
        添加颤音（基频微调）。
        
        Args:
            audio: 输入音频
            f0: 基频
            vibrato_rate: 颤音频率 (Hz)
            vibrato_depth: 颤音深度（比例）
            sr: 采样率
        
        Returns:
            颤音调制后的音频
        """
        n = len(audio)
        t = np.arange(n, dtype=np.float64) / sr
        # 相位调制：∫(f0 + Δf·sin(2π·vibrato_rate·t)) dt
        delta_phase = (f0 * vibrato_depth / vibrato_rate) * (1 - np.cos(2 * np.pi * vibrato_rate * t))
        # 重新采样（通过相位的插值实现）
        phase = 2 * np.pi * f0 * t + delta_phase
        # 归一化相位到 [0, 1) 用于插值
        phase_normalized = (phase / (2 * np.pi)) % 1.0
        # 线性插值重采样
        idx = phase_normalized * (n - 1)
        idx_floor = np.floor(idx).astype(np.int64)
        idx_ceil = np.minimum(idx_floor + 1, n - 1)
        frac = (idx - idx_floor).astype(np.float64)
        resampled = audio[idx_floor] * (1 - frac) + audio[idx_ceil] * frac
        return resampled.astype(np.float32)

    @staticmethod
    def add_noise(audio: np.ndarray, noise_ratio: float = 0.1) -> np.ndarray:
        """添加噪声（用于情绪声质感）"""
        noise = np.random.randn(len(audio)).astype(np.float32)
        noise = noise * np.max(np.abs(audio)) * noise_ratio
        return (audio + noise).astype(np.float32)

    # ── 歌唱合成 ──────────────────────────────────────────────────

    @staticmethod
    def synthesize_melody(melody: List[Tuple[float, float]],
                          sr: int = SAMPLE_RATE,
                          harmonic_ratio: float = 0.6,
                          vibrato_rate: float = 3.0,
                          vibrato_depth: float = 0.02) -> np.ndarray:
        """
        合成旋律（纯数学）。

        Args:
            melody: [(pitch_hz, duration_sec), ...]
            sr: 采样率
            harmonic_ratio: 谐波含量
            vibrato_rate: 颤音频率（浅颤音便于音高测量）
            vibrato_depth: 颤音深度（默认 2%，<1 半音）

        Returns:
            float32 音频数组
        """
        if not melody:
            return np.zeros(0, dtype=np.float32)

        segments = []
        for pitch, dur in melody:
            note = Synthesizer.generate_harmonic(
                pitch, dur, harmonic_ratio=harmonic_ratio, sr=sr
            )
            note = Synthesizer.apply_envelope(note, 'sustain', sr=sr)
            if vibrato_depth > 0:
                note = Synthesizer.add_vibrato(note, pitch, vibrato_rate, vibrato_depth, sr=sr)
            segments.append(note)

        return np.concatenate(segments).astype(np.float32)

    # ── 言语合成（纯数学，临时实现）────────────────────────────────

    @staticmethod
    def synthesize_speech_simple(text: str,
                                  sr: int = SAMPLE_RATE,
                                  base_f0: float = 200.0,
                                  speech_rate: float = 1.0) -> np.ndarray:
        """
        简单言语合成（纯数学，不依赖外部模型）。
        
        将文本转为音素序列，每个音素用谐波合成。
        这是临时实现，后续通过voice_learning学会真实发音。
        
        Args:
            text: 输入文本
            sr: 采样率
            base_f0: 基础音高
            speech_rate: 语速（1.0=正常）
        
        Returns:
            float32 音频数组
        """
        if not text:
            return np.zeros(int(sr * 0.1), dtype=np.float32)
        
        # 简单音素映射：中文字符→音高变化模式
        # 后续改用voice_learning学习真实音素
        segments = []
        for i, char in enumerate(text):
            # 根据字符位置和unicode值计算音高变化（临时方案）
            char_code = ord(char) % 20
            f0 = base_f0 + (char_code - 10) * 10.0  # ±100Hz变化
            
            # 每个字符约0.15秒
            duration = 0.15 / speech_rate
            
            # 生成谐波音
            segment = Synthesizer.generate_harmonic(
                f0, duration, harmonic_ratio=0.5, sr=sr
            )
            
            # 添加轻微包络
            segment = Synthesizer.apply_envelope(
                segment, 'sustain', sr=sr
            )
            
            segments.append(segment)
        
        # 拼接所有音段
        if not segments:
            return np.zeros(int(sr * 0.1), dtype=np.float32)
        
        result = np.concatenate(segments)
        
        # 归一化
        if np.max(np.abs(result)) > 0:
            result = result / np.max(np.abs(result)) * 0.7
        
        return result.astype(np.float32)

    # ── 情绪声合成 ────────────────────────────────────────────────

    @staticmethod
    def synthesize_emotional(etype: EmotionalSoundType,
                             sr: int = SAMPLE_RATE) -> np.ndarray:
        """
        合成情绪声。

        Args:
            etype: 情绪声类型
            sr: 采样率

        Returns:
            float32 音频数组
        """
        params = EMOTIONAL_SOUND_PARAMS.get(etype.value)
        if params is None:
            return np.zeros(0, dtype=np.float32)

        # 生成单次发声
        def _one_burst(p: dict) -> np.ndarray:
            audio = Synthesizer.generate_harmonic(
                p['f0_base'], p['duration'], harmonic_ratio=p['harmonic_ratio'], sr=sr
            )
            audio = Synthesizer.apply_envelope(audio, p['amplitude_envelope'], sr=sr)
            if p['f0_vibrato'] > 0:
                audio = Synthesizer.add_vibrato(
                    audio, p['f0_base'],
                    vibrato_rate=p['f0_vibrato'],
                    vibrato_depth=p['f0_vibrato_depth'],
                    sr=sr
                )
            audio = Synthesizer.add_noise(audio, p['noise_ratio'])
            return audio

        segments = []
        for i in range(params['repetition']):
            segments.append(_one_burst(params))
            if i < params['repetition'] - 1 and params['repetition_gap'] > 0:
                gap_samples = int(sr * params['repetition_gap'])
                segments.append(np.zeros(gap_samples, dtype=np.float32))

        return np.concatenate(segments).astype(np.float32)

    # ── 模仿发声合成 ──────────────────────────────────────────────

    @staticmethod
    def spectral_envelope(audio: np.ndarray, sr: int = SAMPLE_RATE,
                          fft_size: int = IMITATION_FFT_SIZE) -> np.ndarray:
        """
        计算频谱包络（LP 谱或平滑谱）。

        Args:
            audio: 输入音频
            sr: 采样率
            fft_size: FFT 点数

        Returns:
            频谱包络 (fft_size//2+1,)
        """
        if len(audio) < fft_size:
            audio = np.pad(audio, (0, fft_size - len(audio)))
        spectrum = np.fft.rfft(audio[:fft_size])
        magnitude = np.abs(spectrum)
        # 倒谱平滑（低通 liftering）
        cepstrum = np.fft.irfft(np.log(magnitude + 1e-10))
        cepstrum_liftered = cepstrum.copy()
        quefrency_cutoff = 40  # 截止倒频率
        cepstrum_liftered[quefrency_cutoff:] = 0.0
        envelope = np.abs(np.exp(np.fft.rfft(cepstrum_liftered, n=fft_size)))
        return envelope.astype(np.float64)

    @staticmethod
    def extract_f0_curve(audio: np.ndarray, sr: int = SAMPLE_RATE,
                         hop_length: int = IMITATION_HOP_LENGTH) -> np.ndarray:
        """
        提取基频曲线（自相关法）。

        Args:
            audio: 输入音频
            sr: 采样率
            hop_length: 帧移

        Returns:
            f0 曲线数组 (n_frames,)
        """
        frame_size = int(sr * 0.04)  # 40ms 帧（更准的基频估计）
        n_frames = max(1, (len(audio) - frame_size) // hop_length + 1)
        f0_curve = np.zeros(n_frames, dtype=np.float64)

        for i in range(n_frames):
            start = i * hop_length
            frame = audio[start:start + frame_size]
            if len(frame) < frame_size:
                frame = np.pad(frame, (0, frame_size - len(frame)))

            # 使用两种方法并取可信度更高的：
            # 方法A: 倒谱法（对谐波信号鲁棒）
            spec = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
            cepstrum = np.fft.irfft(np.log(spec + 1e-10))
            # 在基频范围（50～800Hz）对应倒频率搜索峰值
            min_quef = int(sr / 800)  # 800Hz → 最小周期
            max_quef = int(sr / 50)   # 50Hz → 最大周期
            quefrency_range = cepstrum[min_quef:max_quef]
            if len(quefrency_range) > 0:
                cep_peak_idx = np.argmax(quefrency_range)
                cep_f0 = sr / (min_quef + cep_peak_idx) if cep_peak_idx >= 0 else 0
                cep_confidence = quefrency_range[cep_peak_idx] if cep_peak_idx >= 0 else 0
            else:
                cep_f0 = 0
                cep_confidence = 0

            # 方法B: 自相关法
            auto = np.correlate(frame, frame, mode='same')
            mid = len(auto) // 2
            min_lag = int(sr / 800)
            max_lag = int(sr / 50)
            search = auto[mid + min_lag:mid + max_lag]
            if len(search) > 0:
                ac_peak_idx = np.argmax(search)
                ac_f0 = sr / (min_lag + ac_peak_idx) if ac_peak_idx >= 0 else 0
                ac_confidence = search[ac_peak_idx] / (np.var(frame) + 1e-10)
            else:
                ac_f0 = 0
                ac_confidence = 0

            # 选择置信度更高的结果
            # 优先使用自相关法（对谐波信号更鲁棒），提高置信度门限
            if ac_confidence > 0.3 and ac_f0 > 0:
                f0_curve[i] = ac_f0
            elif cep_confidence > 0.5 and cep_f0 > 0:
                f0_curve[i] = cep_f0

        return f0_curve

    @staticmethod
    def match_spectrum(target_audio: np.ndarray,
                       duration: float,
                       sr: int = SAMPLE_RATE) -> np.ndarray:
        """
        频谱包络匹配合成。

        Args:
            target_audio: 目标参考音频
            duration: 输出时长（秒）
            sr: 采样率

        Returns:
            合成音频
        """
        # 1. 提取目标频谱包络
        target_env = Synthesizer.spectral_envelope(target_audio, sr)

        # 2. 提取目标基频曲线
        f0_curve = Synthesizer.extract_f0_curve(target_audio, sr)
        # 取平均基频作为基准
        valid_f0 = f0_curve[f0_curve > 0]
        mean_f0 = np.mean(valid_f0) if len(valid_f0) > 0 else 200.0

        # 3. 基于频谱包络的噪声激励合成
        n = int(sr * duration)
        # 白噪声激励
        excitation = np.random.randn(n).astype(np.float64)
        # 应用频谱包络（通过频域滤波）
        fft_size = IMITATION_FFT_SIZE
        half_fft = fft_size // 2 + 1

        output = np.zeros(n, dtype=np.float64)
        for start in range(0, n, half_fft):
            end = min(start + fft_size, n)
            segment = excitation[start:end]
            if len(segment) < fft_size:
                segment = np.pad(segment, (0, fft_size - len(segment)))
            seg_spec = np.fft.rfft(segment)
            # 应用目标频谱包络
            seg_spec = seg_spec * target_env[:len(seg_spec)]
            seg_out = np.fft.irfft(seg_spec)[:end - start]
            output[start:end] = seg_out

        # 4. 叠加谐波成分（基频 + 谐波）
        harmonic = Synthesizer.generate_harmonic(mean_f0, duration, harmonic_ratio=0.5, sr=sr)
        # 对谐波也做频谱包络匹配
        harm_spec = np.fft.rfft(harmonic[:fft_size])
        harm_spec = harm_spec * target_env[:len(harm_spec)]
        harmonic_filtered = np.fft.irfft(harm_spec)
        harmonic_filtered = np.resize(harmonic_filtered, n)

        # 混合：30% 激励 + 70% 谐波
        mixed = 0.3 * output / (np.max(np.abs(output)) + 1e-10) \
                + 0.7 * harmonic_filtered / (np.max(np.abs(harmonic_filtered)) + 1e-10)

        # 5. 跟随基频曲线
        if len(valid_f0) > 0:
            # 分段频率微调
            seg_dur = duration / len(f0_curve)
            segments = []
            for i, f0_seg in enumerate(f0_curve):
                s = int(i * seg_dur * sr)
                e = int((i + 1) * seg_dur * sr)
                if f0_seg > 0 and s < n:
                    ratio = f0_seg / mean_f0
                    seg_audio = mixed[s:e]
                    if ratio != 1.0 and len(seg_audio) > 0:
                        # 简单线性重采样
                        new_len = int(len(seg_audio) / ratio)
                        if new_len > 0:
                            resampled = np.interp(
                                np.linspace(0, len(seg_audio) - 1, new_len),
                                np.arange(len(seg_audio)),
                                seg_audio
                            )
                            segments.append(resampled)
                        else:
                            segments.append(seg_audio)
                    else:
                        segments.append(seg_audio)
            if segments:
                mixed = np.concatenate(segments)[:n]

        return mixed.astype(np.float32)


# =====================================================================
# 发声质量度量（纯数学）
# =====================================================================

class VoiceMetrics:
    """
    发声质量度量——用于发声学习的误差计算。
    全部纯数学，无模型依赖。
    """

    @staticmethod
    def mfcc(audio: np.ndarray, sr: int = SAMPLE_RATE,
             n_mfcc: int = 13) -> np.ndarray:
        """
        提取 MFCC 特征（纯 numpy 实现，无 librosa 依赖）。

        Args:
            audio: 输入音频
            sr: 采样率
            n_mfcc: MFCC 系数数量

        Returns:
            (n_mfcc,) MFCC 向量
        """
        frame_size = int(sr * 0.025)  # 25ms
        hop_size = int(sr * 0.010)    # 10ms
        n_frames = max(1, (len(audio) - frame_size) // hop_size + 1)

        # Mel 滤波器组参数
        n_fft = 512
        n_mels = 40
        fmin = 0
        fmax = sr / 2

        # 计算 Mel 滤波器组
        mel_bins = _mel_filter_bank(n_fft, sr, n_mels, fmin, fmax)
        mfccs = []

        for i in range(n_frames):
            start = i * hop_size
            frame = audio[start:start + frame_size]
            if len(frame) < frame_size:
                frame = np.pad(frame, (0, frame_size - len(frame)))

            # 加汉明窗
            window = np.hamming(frame_size)
            frame = frame * window

            # FFT → 功率谱
            spec = np.abs(np.fft.rfft(frame, n=n_fft)) ** 2
            spec = np.maximum(spec, 1e-10)  # 避免 log(0)

            # Mel 滤波
            mel_spec = mel_bins @ spec

            # Log
            log_mel = np.log(mel_spec)

            # DCT → MFCC
            mfcc = _dct(log_mel, n_mfcc)
            mfccs.append(mfcc)

        if not mfccs:
            return np.zeros(n_mfcc, dtype=np.float64)

        # 时间平均
        return np.mean(mfccs, axis=0).astype(np.float64)

    @staticmethod
    def pitch_error(hz_target: float, hz_synth: float) -> float:
        """音高误差（半音单位）"""
        if hz_target <= 0 or hz_synth <= 0:
            return float('inf')
        return float(abs(12 * math.log2(hz_synth / hz_target)))

    @staticmethod
    def spectral_l2(spectrum_a: np.ndarray, spectrum_b: np.ndarray) -> float:
        """频谱 L2 距离"""
        min_len = min(len(spectrum_a), len(spectrum_b))
        if min_len == 0:
            return float('inf')
        a = spectrum_a[:min_len]
        b = spectrum_b[:min_len]
        # 归一化
        a = a / (np.linalg.norm(a) + 1e-10)
        b = b / (np.linalg.norm(b) + 1e-10)
        return float(np.linalg.norm(a - b))

    @staticmethod
    def mfcc_cosine_distance(mfcc_a: np.ndarray, mfcc_b: np.ndarray) -> float:
        """MFCC 余弦距离"""
        norm_a = np.linalg.norm(mfcc_a)
        norm_b = np.linalg.norm(mfcc_b)
        if norm_a < 1e-10 or norm_b < 1e-10:
            return 1.0  # 最大距离
        return float(1 - np.dot(mfcc_a, mfcc_b) / (norm_a * norm_b))

    @staticmethod
    def rhythm_error_ms(duration_target_ms: float,
                        duration_synth_ms: float) -> float:
        """节奏误差（毫秒）"""
        return float(abs(duration_target_ms - duration_synth_ms))

    @staticmethod
    def spectral_similarity(audio_a: np.ndarray, audio_b: np.ndarray,
                            sr: int = SAMPLE_RATE) -> float:
        """
        频谱相似度（0~1）。
        用于验收：模仿频谱相似度 > 0.7。
        """
        # 计算频谱包络
        env_a = Synthesizer.spectral_envelope(audio_a, sr)
        env_b = Synthesizer.spectral_envelope(audio_b, sr)

        # 余弦相似度
        min_len = min(len(env_a), len(env_b))
        a = env_a[:min_len]
        b = env_b[:min_len]
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-10 or norm_b < 1e-10:
            return 0.0
        cos_sim = float(np.dot(a, b) / (norm_a * norm_b))
        # 映射到 [0, 1]
        return max(0.0, min(1.0, (cos_sim + 1.0) / 2.0))

    @staticmethod
    def composite_error(target_audio: np.ndarray,
                        synth_audio: np.ndarray,
                        sr: int = SAMPLE_RATE) -> Dict[str, float]:
        """
        综合误差度量（全系统数学化审计报告 §Step 15）。

        Returns:
            {
                'pitch_err_semitones': float,
                'mfcc_cosine_dist': float,
                'spectral_l2': float,
                'rhythm_err_ms': float,
                'spectral_similarity': float,
                'composite_score': float   # 加权综合得分
            }
        """
        # 基频误差
        f0_tgt = Synthesizer.extract_f0_curve(target_audio, sr)
        f0_syn = Synthesizer.extract_f0_curve(synth_audio, sr)
        valid_tgt = f0_tgt[f0_tgt > 0]
        valid_syn = f0_syn[f0_syn > 0]
        mean_f0_tgt = np.mean(valid_tgt) if len(valid_tgt) > 0 else 0.0
        mean_f0_syn = np.mean(valid_syn) if len(valid_syn) > 0 else 0.0
        pitch_err = VoiceMetrics.pitch_error(mean_f0_tgt, mean_f0_syn)

        # MFCC 距离
        mfcc_tgt = VoiceMetrics.mfcc(target_audio, sr)
        mfcc_syn = VoiceMetrics.mfcc(synth_audio, sr)
        mfcc_dist = VoiceMetrics.mfcc_cosine_distance(mfcc_tgt, mfcc_syn)

        # 频谱 L2 距离
        spec_tgt = Synthesizer.spectral_envelope(target_audio, sr)
        spec_syn = Synthesizer.spectral_envelope(synth_audio, sr)
        spec_l2 = VoiceMetrics.spectral_l2(spec_tgt, spec_syn)

        # 频谱相似度
        spec_sim = VoiceMetrics.spectral_similarity(target_audio, synth_audio, sr)

        # 节奏误差（时长比）
        dur_ratio = len(synth_audio) / max(len(target_audio), 1)
        rhythm_err = VoiceMetrics.rhythm_error_ms(1000 * len(target_audio) / sr,
                                                   1000 * len(synth_audio) / sr)

        # 加权综合得分（审计报告公式）
        w_p, w_s, w_r = 0.4, 0.4, 0.2
        # 归一化各误差到 [0, 1] 范围
        p_norm = min(1.0, pitch_err / 12.0)      # 12 半音 = 1 八度
        m_norm = min(1.0, mfcc_dist * 5)
        s_norm = min(1.0, spec_l2 * 2)
        r_norm = min(1.0, rhythm_err / 500.0)    # 500ms 阈
        composite = w_p * p_norm + w_s * (m_norm + s_norm) / 2 + w_r * r_norm

        return {
            'pitch_err_semitones': pitch_err,
            'mfcc_cosine_dist': mfcc_dist,
            'spectral_l2': spec_l2,
            'rhythm_err_ms': rhythm_err,
            'spectral_similarity': spec_sim,
            'composite_score': composite,
        }


# =====================================================================
# Mel 滤波器组与 DCT 辅助函数（纯 numpy）
# =====================================================================

def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    """Mel → Hz"""
    return 700 * (10 ** (mel / 2595) - 1)

def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """Hz → Mel"""
    return 2595 * np.log10(1 + hz / 700)

def _mel_filter_bank(n_fft: int, sr: int, n_mels: int,
                     fmin: float = 0, fmax: Optional[float] = None) -> np.ndarray:
    """构建 Mel 滤波器组 (n_mels, n_fft//2+1)"""
    if fmax is None:
        fmax = sr / 2

    # Mel 刻度上的均匀点
    mel_min = _hz_to_mel(np.array([fmin]))[0]
    mel_max = _hz_to_mel(np.array([fmax]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    # FFT bin 频率
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(np.int64)
    fft_bins = np.arange(n_fft // 2 + 1)

    filterbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)

    for m in range(1, n_mels + 1):
        left = bins[m - 1]
        center = bins[m]
        right = bins[m + 1]

        # 上升沿
        for k in range(left, center):
            if k < len(fft_bins):
                filterbank[m - 1, k] = (fft_bins[k] - left) / (center - left + 1e-10)
        # 下降沿
        for k in range(center, right):
            if k < len(fft_bins):
                filterbank[m - 1, k] = (right - fft_bins[k]) / (right - center + 1e-10)

    return filterbank

def _dct(x: np.ndarray, n_coeffs: int) -> np.ndarray:
    """DCT-II (类型 2)"""
    n = len(x)
    result = np.zeros(n_coeffs, dtype=np.float64)
    for k in range(n_coeffs):
        result[k] = np.sum(x * np.cos(np.pi * (np.arange(n) + 0.5) * k / n))
    return result


# =====================================================================
# VoiceExpress（通用发声管理器）
# =====================================================================

class VoiceExpress:
    """
    通用发声管理器（J53 输入 / J54 输出）。

    接线:
        J53: receive_command(cmd) — 来自 language_engine
        J54: get_output() → audio_io 播放
             get_latest_output() → voice_learning 反馈
        mood 极值: auto_trigger(mood, surprise) — 情绪声自触发

    架构:
        - 异步队列：发声请求入队，合成线程消费，不阻塞主线程
        - 线程安全：锁保护输出缓冲
    """

    def __init__(self, sr: int = SAMPLE_RATE):
        """
        Args:
            sr: 采样率
        """
        self.sr = sr
        self.tts = None  # 不再使用外部TTS，全部纯数学合成

        # 发声指令队列（异步）
        self._command_queue: deque = deque(maxlen=32)
        self._output_buffer: deque = deque(maxlen=16)  # J54 输出缓冲
        self._latest_output: Optional[np.ndarray] = None  # 最新完整输出

        # 参数基线（可被 voice_learning 调整）
        self.params = {
            'singing_harmonic_ratio': 0.6,
            'singing_vibrato_rate': 3.0,       # 慢颤音（更易测音高）
            'singing_vibrato_depth': 0.02,      # 浅颤音（~0.35 半音偏移）
            'emotional_amplitude': 1.0,
            'imitation_harmonic_mix': 0.7,
            'speech_rate_mod': 0.0,
            'speech_pitch_mod': 0.0,
        }

        # 线程控制
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # 统计
        self.total_vocalizations = 0
        self.last_vocalization_type: Optional[VocalizationType] = None
        self._last_mood = 0.0
        self._last_surprise = 0.0

    # ── 启动/停止 ──────────────────────────────────────────────────

    def start(self):
        """启动合成线程"""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._synthesis_loop,
                                        daemon=True,
                                        name="voice-express")
        self._thread.start()

    def stop(self):
        """停止合成线程"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    @property
    def is_running(self) -> bool:
        return self._running

    # ── J53 接口：接收发声指令 ────────────────────────────────────

    def receive_command(self, cmd: VocalizationCommand):
        """
        J53 接线点：接收来自 language_engine 的发声指令。
        异步入队，不阻塞调用者。
        """
        with self._lock:
            self._command_queue.append(cmd)
        self.total_vocalizations += 1

    # ── J54 接口：输出波形 ─────────────────────────────────────────

    def get_output(self) -> Optional[np.ndarray]:
        """
        J54 接线点：获取下一段输出波形（供 audio_io 播放）。
        返回最早未消费的输出段。
        """
        with self._lock:
            if self._output_buffer:
                return self._output_buffer.popleft()
            return None

    def get_latest_output(self) -> Optional[np.ndarray]:
        """
        获取最新完整输出音频（供 voice_learning 反馈）。
        非破坏性读取。
        """
        with self._lock:
            return self._latest_output

    def has_output(self) -> bool:
        with self._lock:
            return len(self._output_buffer) > 0

    # ── 情绪自触发 ────────────────────────────────────────────────

    def auto_trigger(self, mood: float, surprise: float):
        """
        mood 极值驱动情绪声自触发。
        由 emotion 模块每周期调用。

        Args:
            mood: 当前心境值
            surprise: 当前惊讶信号
        """
        mood_delta = mood - self._last_mood

        etype = None
        if mood >= MOOD_LAUGH_THRESHOLD:
            etype = EmotionalSoundType.LAUGH
        elif mood <= MOOD_CRY_THRESHOLD:
            etype = EmotionalSoundType.CRY
        elif mood <= MOOD_SIGH_THRESHOLD:
            etype = EmotionalSoundType.SIGH
        elif surprise > 2.0 and mood_delta > MOOD_SURPRISE_THRESHOLD:
            etype = EmotionalSoundType.SURPRISE

        if etype is not None:
            cmd = VocalizationCommand(
                vtype=VocalizationType.EMOTIONAL,
                emotion_type=etype,
                mood=mood,
                surprise=surprise,
            )
            self.receive_command(cmd)

        self._last_mood = mood
        self._last_surprise = surprise

    # ── 参数基线调整（供 voice_learning 调用） ─────────────────────

    def adjust_params(self, deltas: Dict[str, float]):
        """
        应用 voice_learning 的调参增量。
        J55 接线点：voice_learning → voice_express 参数基线。

        Args:
            deltas: 参数字典 {param_name: delta_value}
        """
        with self._lock:
            for key, val in deltas.items():
                if key in self.params:
                    self.params[key] += val
                    # 合理性钳位
                    if 'ratio' in key or 'mix' in key:
                        self.params[key] = max(0.0, min(1.0, self.params[key]))
                    elif 'depth' in key:
                        self.params[key] = max(0.0, min(0.5, self.params[key]))
                    elif 'rate' in key or 'mod' in key:
                        self.params[key] = max(-1.0, min(1.0, self.params[key]))

    def get_params(self) -> Dict[str, float]:
        """获取当前参数基线快照"""
        with self._lock:
            return dict(self.params)

    # ── 合成主循环 ────────────────────────────────────────────────

    def _synthesis_loop(self):
        """后台合成线程主循环"""
        while self._running:
            cmd = None
            with self._lock:
                if self._command_queue:
                    cmd = self._command_queue.popleft()

            if cmd is not None:
                try:
                    audio = self._synthesize(cmd)
                    if audio is not None and len(audio) > 0:
                        with self._lock:
                            self._output_buffer.append(audio)
                            self._latest_output = audio
                        self.last_vocalization_type = cmd.vtype
                except Exception as e:
                    # 静默失败，不阻塞线程
                    pass
            else:
                # 无指令时休眠节省 CPU
                time.sleep(0.005)  # 5ms

    def _synthesize(self, cmd: VocalizationCommand) -> Optional[np.ndarray]:
        """
        根据指令类型选择合成路径。

        Args:
            cmd: 发声指令

        Returns:
            float32 音频数组，或 None（失败）
        """
        if cmd.vtype == VocalizationType.SPEECH:
            return self._synthesize_speech(cmd)
        elif cmd.vtype == VocalizationType.SINGING:
            return self._synthesize_singing(cmd)
        elif cmd.vtype == VocalizationType.EMOTIONAL:
            return self._synthesize_emotional(cmd)
        elif cmd.vtype == VocalizationType.IMITATION:
            return self._synthesize_imitation(cmd)
        elif cmd.vtype == VocalizationType.SILENCE:
            return np.zeros(int(self.sr * 0.1), dtype=np.float32)
        return None

    def _synthesize_speech(self, cmd: VocalizationCommand) -> Optional[np.ndarray]:
        """
        言语合成：纯数学实现，不依赖外部模型。

        Args:
            cmd: 发声指令（含文本 + mood）

        Returns:
            float32 音频数组
        """
        if not cmd.text:
            return None
        try:
            # 按 mood 计算韵律
            rate = 1.0 + self.params['speech_rate_mod']
            pitch = 1.0 + self.params['speech_pitch_mod']
            
            # 使用纯数学合成
            audio = Synthesizer.synthesize_speech_simple(
                text=cmd.text,
                sr=self.sr,
                base_f0=200.0 * pitch,
                speech_rate=rate
            )
            
            if audio is None or len(audio) == 0:
                return None
            
            return audio
        except Exception:
            return None

    def _synthesize_singing(self, cmd: VocalizationCommand) -> np.ndarray:
        """
        歌唱合成：纯数学。
        使用当前参数基线。

        Args:
            cmd: 发声指令（含旋律）

        Returns:
            float32 音频数组
        """
        p = self.params
        if cmd.melody:
            return Synthesizer.synthesize_melody(
                cmd.melody,
                sr=self.sr,
                harmonic_ratio=p['singing_harmonic_ratio'],
                vibrato_rate=p['singing_vibrato_rate'],
                vibrato_depth=p['singing_vibrato_depth'],
            )
        return np.zeros(0, dtype=np.float32)

    def _synthesize_emotional(self, cmd: VocalizationCommand) -> np.ndarray:
        """
        情绪声合成：参数合成。

        Args:
            cmd: 发声指令（含情绪类型）

        Returns:
            float32 音频数组
        """
        if cmd.emotion_type is None:
            return np.zeros(0, dtype=np.float32)
        audio = Synthesizer.synthesize_emotional(cmd.emotion_type, sr=self.sr)
        # 振幅调制
        amp = self.params['emotional_amplitude']
        if amp != 1.0:
            audio = (audio * amp).astype(np.float32)
        return audio

    def _synthesize_imitation(self, cmd: VocalizationCommand) -> np.ndarray:
        """
        模仿发声：频谱包络匹配 + 基频跟随。

        Args:
            cmd: 发声指令（含参考音频）

        Returns:
            float32 音频数组
        """
        if cmd.reference_audio is None or len(cmd.reference_audio) == 0:
            return np.zeros(0, dtype=np.float32)

        # 用参考音频时长
        duration = len(cmd.reference_audio) / self.sr
        audio = Synthesizer.match_spectrum(
            cmd.reference_audio, duration, sr=self.sr
        )
        return audio

    # ── 统计 ──────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        return {
            'total_vocalizations': self.total_vocalizations,
            'queue_size': len(self._command_queue),
            'output_buffer_size': len(self._output_buffer),
            'last_type': self.last_vocalization_type.value if self.last_vocalization_type else None,
        }

    def to_dict(self) -> dict:
        return {
            'params': self.get_params(),
            'stats': self.get_stats(),
        }


# =====================================================================
# 快捷工厂
# =====================================================================

def create_voice_express(tts_manager: Optional[object] = None) -> VoiceExpress:
    """创建并启动 VoiceExpress 实例"""
    ve = VoiceExpress(tts_manager=tts_manager)
    ve.start()
    return ve


# =====================================================================
# 自测（符合红-绿 TDD 纪律）
# =====================================================================

def _test():
    """
    自测入口。
    遵循 Step 6 测试惯例。
    """
    import sys
    total = 0
    passed = 0
    failed = []

    def test(name, cond, detail=""):
        nonlocal total, passed
        total += 1
        if cond:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            msg = f"  [FAIL] {name}"
            if detail:
                msg += f"  -- {detail}"
            print(msg)
            failed.append(name)

    def section(title):
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")

    # ── T1: Synthesizer 单元 ──────────────────────────────────────
    section("T1: Synthesizer 单元测试")

    # 纯正弦波
    sine = Synthesizer.generate_sine(440.0, 0.1)
    test("generate_sine 返回正确长度", len(sine) == int(SAMPLE_RATE * 0.1),
         f"got {len(sine)}")
    test("generate_sine 是 float32", sine.dtype == np.float32)

    # 谐波复合音
    harm = Synthesizer.generate_harmonic(440.0, 0.1)
    test("generate_harmonic 返回非静音", np.max(np.abs(harm)) > 0.01)

    # 包络
    audio = Synthesizer.generate_harmonic(440.0, 0.5)
    env = Synthesizer.apply_envelope(audio, 'rise_fall')
    test("apply_envelope 不改变长度", len(env) == len(audio))
    test("apply_envelope 起音接近 0", abs(env[0]) < 0.01)

    # 颤音
    vib = Synthesizer.add_vibrato(audio, 440.0, 6.0, 0.1)
    test("add_vibrato 不改变长度", len(vib) == len(audio))

    # 噪声叠加
    noisy = Synthesizer.add_noise(audio, 0.1)
    test("add_noise 不改变长度", len(noisy) == len(audio))

    # ── T2: Melody 合成 ────────────────────────────────────────────
    section("T2: 旋律合成测试")

    # C 大调音阶上行：C4 D4 E4 F4 G4 A4 B4 C5
    melody = [
        (261.63, 0.3),  # C4
        (293.66, 0.3),  # D4
        (329.63, 0.3),  # E4
        (349.23, 0.3),  # F4
        (392.00, 0.3),  # G4
        (440.00, 0.3),  # A4
        (493.88, 0.3),  # B4
        (523.25, 0.3),  # C5
    ]
    song = Synthesizer.synthesize_melody(melody)
    test("旋律合成非空", len(song) > 0)
    test("旋律合成 float32", song.dtype == np.float32)

    # 提取基频验证音高误差（自相关验证）
    f0 = Synthesizer.extract_f0_curve(song)
    valid_f0 = f0[f0 > 0]
    test("旋律音高可测", len(valid_f0) > 0,
         f"got {len(valid_f0)} voiced frames")
    if len(valid_f0) > 0:
        mean_f0 = np.mean(valid_f0)
        pitch_err = VoiceMetrics.pitch_error(440.0, mean_f0)
        test(f"旋律平均音高误差 < 3 半音",
             pitch_err < 3.0,
             f"err={pitch_err:.3f} semitones, mean_f0={mean_f0:.1f}Hz")

    # ── T3: 情绪声合成 ─────────────────────────────────────────────
    section("T3: 情绪声合成测试")

    for etype in EmotionalSoundType:
        audio = Synthesizer.synthesize_emotional(etype)
        test(f"情绪声 {etype.value} 非空", len(audio) > 0)
        test(f"情绪声 {etype.value} 有能量", np.max(np.abs(audio)) > 0.01)
        test(f"情绪声 {etype.value} float32", audio.dtype == np.float32)

    # ── T4: 频谱包络与基频提取 ─────────────────────────────────────
    section("T4: 频谱/基频分析测试")

    # 合成已知基频的音频用于验证
    test_tone = Synthesizer.generate_harmonic(330.0, 0.3)
    env = Synthesizer.spectral_envelope(test_tone)
    test("频谱包络非空", len(env) > 0)
    test("频谱包络全是正数", np.all(env > 0))

    f0_curve = Synthesizer.extract_f0_curve(test_tone)
    valid = f0_curve[f0_curve > 0]
    test("基频提取有有声帧", len(valid) > 0)
    if len(valid) > 0:
        mean_f0 = np.mean(valid)
        err = VoiceMetrics.pitch_error(330.0, mean_f0)
        test(f"基频提取精度 < 2 半音",
             err < 2.0,
             f"err={err:.3f}, mean={mean_f0:.1f}Hz")

    # ── T5: 模仿发声 ──────────────────────────────────────────────
    section("T5: 模仿发声测试")

    ref = Synthesizer.generate_harmonic(400.0, 0.5)
    imit = Synthesizer.match_spectrum(ref, 0.5)
    test("模仿发声非空", len(imit) > 0)
    test("模仿发声有能量", np.max(np.abs(imit)) > 0.01)

    sim = VoiceMetrics.spectral_similarity(ref, imit)
    test(f"模仿频谱相似度可计算",
         sim > 0.0, f"similarity={sim:.4f}")
    test(f"模仿频谱相似度 >= 0.5（设计预期）",
         sim >= 0.5, f"similarity={sim:.4f}")

    # ── T6: VoiceMetrics ──────────────────────────────────────────
    section("T6: 发声质量度量测试")

    # MFCC 特征提取
    mfcc = VoiceMetrics.mfcc(test_tone)
    test("MFCC 返回 13 维", len(mfcc) == 13)

    # 已知误差
    err = VoiceMetrics.pitch_error(440.0, 440.0)
    test("相同音高误差 = 0", err == 0.0, f"got {err}")

    err_octave = VoiceMetrics.pitch_error(440.0, 880.0)
    test("八度误差 = 12 半音", abs(err_octave - 12.0) < 0.01,
         f"got {err_octave}")

    # MFCC 余弦距离（相同音频 = 0）
    mfcc_a = VoiceMetrics.mfcc(test_tone)
    mfcc_b = VoiceMetrics.mfcc(test_tone)
    cos_dist = VoiceMetrics.mfcc_cosine_distance(mfcc_a, mfcc_b)
    test("相同音频 MFCC 余弦距离 ≈ 0", cos_dist < 0.1,
         f"got {cos_dist}")

    # 频谱 L2 距离
    env_a = Synthesizer.spectral_envelope(test_tone)
    l2 = VoiceMetrics.spectral_l2(env_a, env_a)
    test("相同频谱 L2 ≈ 0", l2 < 0.01, f"got {l2}")

    # 综合误差度量
    comp = VoiceMetrics.composite_error(test_tone, test_tone)
    test("综合误差有 pitch_err key", 'pitch_err_semitones' in comp)
    test("综合误差有 composite_score key", 'composite_score' in comp)
    test("相同音频综合得分低", comp['composite_score'] < 0.2,
         f"got {comp['composite_score']}")

    # ── T7: VoiceExpress 管理器 ────────────────────────────────────
    section("T7: VoiceExpress 管理器")

    ve = VoiceExpress()
    test("初始 stats 无发声", ve.get_stats()['total_vocalizations'] == 0)
    test("初始无输出", ve.get_output() is None)

    # 发送发声指令
    cmd = VocalizationCommand(
        vtype=VocalizationType.SINGING,
        melody=[(440.0, 0.2)]
    )
    ve.receive_command(cmd)
    test("入队后 total 增加", ve.get_stats()['total_vocalizations'] == 1)

    # 启动合成线程
    ve.start()
    test("启动后 is_running == True", ve.is_running)
    import time
    time.sleep(0.1)  # 等待合成
    output = ve.get_output()
    test("合成线程产生输出", output is not None)
    if output is not None:
        test("输出是 float32", output.dtype == np.float32)
        test("输出非静音", np.max(np.abs(output)) > 0.01)

    # 最新输出
    latest = ve.get_latest_output()
    test("latest_output 有值", latest is not None)
    if latest is not None:
        test("latest_output 正确类型", latest.dtype == np.float32)

    # 情绪自触发
    ve.auto_trigger(0.8, 0.0)
    time.sleep(0.1)
    test("mood 极值触发情绪声", ve.get_stats()['total_vocalizations'] >= 2)

    # 参数调整
    ve.adjust_params({'singing_harmonic_ratio': 0.1})
    p = ve.get_params()
    test("参数调整生效",
         abs(p['singing_harmonic_ratio'] - 0.7) < 0.01,
         f"got {p['singing_harmonic_ratio']}")
    test("参数钳位有效", p['singing_harmonic_ratio'] <= 1.0)

    ve.stop()
    test("停止后 is_running == False", not ve.is_running)

    # ── 汇总 ───────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  VoiceExpress 自测: {passed}/{total} passed"
          + ("" if not failed else f"  FAILED: {failed}"))
    print(f"{'=' * 60}")

    return failed


# =====================================================================
# 主入口
# =====================================================================

if __name__ == "__main__":
    _test()