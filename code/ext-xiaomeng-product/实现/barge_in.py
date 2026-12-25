"""
barge_in — 全双工打断（barge-in 双确认）

Step 7 语音栈：实现系统与用户之间的双向打断能力。
规格来源：设计文档 §26.2（全双工可打断）

打断判定数学（双门限防误触发）:
  interrupt = (vad_conf > θ_vad) ∧ (speech_duration > t_min_speech)
  初始参数: θ_vad = 0.75, t_min_speech = 50ms, silence_endpoint = 300ms

双向打断流程:
  系统说话中: VAD持续监听 → interrupt成立 →
    ① 立即停TTS输出(已播保留, 未播丢弃)
    ② 记录打断点到对话状态
    ③ 切换"听"模式
  用户说话中: 一般不打断（安全警告/即时结果例外）

回声消除: TTS输出信号作为参考送入AEC

验收: 双向打断成功率 ≥95%

Dependencies:
  - vad（VADStream）
  - whisper_asr（ASRPipeline）
  - audio_io（AudioRingBuffer）
"""

import time
import threading
import numpy as np
from typing import Optional, Callable
from collections import deque

# ── 常量 ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
FRAME_SIZE = 320               # 20ms @16kHz
FRAME_DURATION_S = 0.020       # 20ms

# 打断参数
DEFAULT_VAD_THRESHOLD = 0.75
DEFAULT_MIN_SPEECH_MS = 50
DEFAULT_SILENCE_ENDPOINT_MS = 300
DEFAULT_CONFIRM_WINDOW_MS = 120  # ASR 双确认窗

# 延迟预算（ms）
LATENCY_BUDGET = {
    'frame': 20,
    'vad': 5,
    'asr_first_word': 200,
}


class BargeInError(Exception):
    """全双工打断异常基类"""
    pass


# ── BargeInDetector（打断检测器） ────────────────────────────────
class BargeInDetector:
    """
    打断检测器，使用 VAD + ASR 双确认机制。
    
    interrupt = (vad_conf > θ_vad) ∧ (speech_duration > t_min_speech)
    
    双确认: VAD 判定后再经 ASR 首词确认（~120ms 窗），
    确保非环境噪音误触发。
    
    Usage:
        detector = BargeInDetector(vad_model)
        detector.on_interrupt = lambda: stop_tts()
        detector.process_frame(frame)
    """

    def __init__(self, vad_model, asr_pipeline=None,
                 vad_threshold: float = DEFAULT_VAD_THRESHOLD,
                 min_speech_ms: int = DEFAULT_MIN_SPEECH_MS,
                 confirm_window_ms: int = DEFAULT_CONFIRM_WINDOW_MS):
        """
        Args:
            vad_model: SileroVAD 实例
            asr_pipeline: ASRPipeline 实例（用于双确认，可选）
            vad_threshold: VAD 阈值
            min_speech_ms: 最小语音段时长
            confirm_window_ms: ASR 确认窗（ms）
        """
        self.vad = vad_model
        self.asr = asr_pipeline

        self.vad_threshold = vad_threshold
        self.min_speech_ms = min_speech_ms
        self.confirm_window_samples = int(SAMPLE_RATE * confirm_window_ms / 1000)

        # 状态
        self._speech_frames = 0
        self._silence_frames = 0
        self._min_speech_frames = int(min_speech_ms / FRAME_DURATION_S / 1000)
        self._silence_endpoint_frames = int(
            DEFAULT_SILENCE_ENDPOINT_MS / FRAME_DURATION_S / 1000
        )

        self._is_speaking = False
        self._interrupt_pending = False
        self._confirm_buffer = deque(maxlen=32)  # ~640ms

        # 双确认状态
        self._double_confirm_enabled = asr_pipeline is not None

        # 系统状态
        self._system_is_talking = False  # 系统正在说话
        self._last_interrupt_time = 0.0

        # 统计
        self.total_interrupts = 0
        self.successful_interrupts = 0
        self.false_interrupts = 0
        self.missed_interrupts = 0

        # 回调
        self.on_interrupt: Optional[Callable] = None
        self.on_speech_start: Optional[Callable] = None
        self.on_speech_end: Optional[Callable] = None

        # 线程安全
        self._lock = threading.Lock()

    def set_system_talking(self, talking: bool):
        """设置系统是否正在说话"""
        self._system_is_talking = talking

    def process_frame(self, frame: np.ndarray) -> bool:
        """
        处理一帧音频，返回是否触发打断。
        
        Args:
            frame: 形状 (320,) float32
        
        Returns:
            interrupt: True 表示触发打断
        """
        prob = self.vad.predict(frame)
        self._confirm_buffer.append(frame)

        with self._lock:
            is_speech = prob > self.vad_threshold

            if is_speech:
                self._speech_frames += 1
                self._silence_frames = 0

                if not self._is_speaking:
                    if self._speech_frames >= self._min_speech_frames:
                        self._is_speaking = True
                        self._speech_frames = 0  # 重置计数器
                        if self.on_speech_start:
                            self.on_speech_start()
            else:
                self._silence_frames += 1
                self._speech_frames = max(0, self._speech_frames - 1)  # 衰减

                if self._is_speaking:
                    if self._silence_frames >= self._silence_endpoint_frames:
                        self._is_speaking = False
                        self._silence_frames = 0  # 重置
                        if self.on_speech_end:
                            self.on_speech_end()

            # 打断检测（仅在系统说话时）
            interrupt = False
            if (self._is_speaking and self._system_is_talking 
                and self._speech_frames >= self._min_speech_frames):

                # 双确认
                if self._double_confirm_enabled:
                    if self._confirm():
                        interrupt = True
                    else:
                        self.false_interrupts += 1
                else:
                    interrupt = True

                if interrupt:
                    self._fire_interrupt()

            return interrupt

    def _confirm(self) -> bool:
        """
        双确认：用 ASR 确认是否真的有语音。
        
        检查 ~120ms 窗内是否有 ASR 首词输出。
        """
        if self.asr is None:
            return True

        # 处理确认缓冲中的音频
        confirm_audio = np.array(list(self._confirm_buffer), dtype=np.float32).reshape(-1)
        if len(confirm_audio) < self.confirm_window_samples:
            return False

        try:
            text = self.asr.transcribe(confirm_audio)
            return len(text.strip()) > 0
        except Exception:
            return False

    def _fire_interrupt(self):
        """触发打断事件"""
        now = time.time()
        if now - self._last_interrupt_time < 0.3:  # 300ms 防抖
            return

        self._last_interrupt_time = now
        self.total_interrupts += 1
        self.successful_interrupts += 1

        if self.on_interrupt:
            self.on_interrupt()

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def system_is_talking(self) -> bool:
        return self._system_is_talking

    def reset(self):
        """重置状态"""
        with self._lock:
            self._speech_frames = 0
            self._silence_frames = 0
            self._is_speaking = False
            self._interrupt_pending = False
            self._confirm_buffer.clear()


# ── EchoCanceller（回声消除） ────────────────────────────────────
class EchoCanceller:
    """
    简易回声消除器。
    
    规格: TTS输出信号作为参考送入AEC, 防止系统听到自己声音误判为用户说话。
    
    使用 LMS 自适应滤波估计回声路径，从捕获信号中减去估计回声。
    """

    def __init__(self, filter_length: int = 256, 
                 adaptation_rate: float = 0.01,
                 sample_rate: int = SAMPLE_RATE):
        self.filter_length = filter_length
        self.mu = adaptation_rate
        self.sample_rate = sample_rate
        self._filter = np.zeros(filter_length, dtype=np.float32)
        self._ref_buffer = deque(maxlen=filter_length)

    def process(self, mic_signal: np.ndarray, 
                ref_signal: np.ndarray) -> np.ndarray:
        """
        回声消除（逐样点 LMS 自适应滤波）。
        
        Args:
            mic_signal: 麦克风捕获信号
            ref_signal: TTS 参考信号（扬声器输出）
        
        Returns:
            clean_signal: 去除回声后的信号
        """
        output = np.zeros_like(mic_signal)
        
        for i in range(len(mic_signal)):
            # 更新参考缓冲
            ref_sample = ref_signal[i] if i < len(ref_signal) else 0.0
            self._ref_buffer.append(ref_sample)
            
            ref = np.array(self._ref_buffer, dtype=np.float32)
            if len(ref) < self.filter_length:
                output[i] = mic_signal[i]
                continue
            
            ref_window = ref[-self.filter_length:]
            
            # 估计回声
            echo_est = np.dot(self._filter, ref_window)
            
            # 误差 = 麦克风 - 估计回声
            error = mic_signal[i] - echo_est
            output[i] = error
            
            # LMS 更新
            power = np.dot(ref_window, ref_window) + 1e-10
            self._filter += 2 * self.mu * error * ref_window / power
        
        return output

    def reset(self):
        self._filter.fill(0.0)
        self._ref_buffer.clear()


# ── FullDuplexManager（全双工管理器） ────────────────────────────
class FullDuplexManager:
    """
    全双工语音交互管理器。
    
    整合 VAD + ASR + TTS + 打断 + 回声消除。
    管理"听"和"说"状态切换。
    
    验收: 双向打断成功率 ≥95%
    """

    class Mode:
        LISTENING = "listening"       # 听
        SPEAKING = "speaking"         # 说（系统正在说话）
        INTERRUPTED = "interrupted"   # 被打断
        IDLE = "idle"                 # 空闲

    def __init__(self, vad_model, asr_pipeline, tts_manager,
                 player=None):
        self.vad = vad_model
        self.asr = asr_pipeline
        self.tts = tts_manager
        self.player = player

        self.mode = self.Mode.IDLE
        self.detector = BargeInDetector(vad_model, asr_pipeline)
        self.canceller = EchoCanceller() if self.player else None

        # 对话状态
        self._interrupt_point: Optional[dict] = None  # {text: str, pos: int}

        # 回调
        self.on_mode_change: Optional[Callable[[str], None]] = None
        self.on_interrupt: Optional[Callable] = None
        self.on_transcript: Optional[Callable[[str], None]] = None

        # 设置打断回调
        self.detector.on_interrupt = self._handle_interrupt

        # 性能统计
        self.total_rounds = 0
        self.interrupt_count = 0
        self.success_rate = 1.0

    def start_listening(self):
        """切换到听模式"""
        self.mode = self.Mode.LISTENING
        self.detector.set_system_talking(False)
        if self.on_mode_change:
            self.on_mode_change(self.mode)

    def start_speaking(self, text: str):
        """开始说话"""
        self.mode = self.Mode.SPEAKING
        self.detector.set_system_talking(True)

        if self.on_mode_change:
            self.on_mode_change(self.mode)

        # 合成并播放
        if self.tts.is_available and self.player:
            audio = self.tts.synthesize(text)
            self.player.play(audio)

        self.total_rounds += 1

    def _handle_interrupt(self):
        """处理打断事件"""
        if self.mode != self.Mode.SPEAKING:
            return

        # ① 立即停 TTS
        if self.player:
            self.player.stop()

        # ② 记录打断点
        self._interrupt_point = {
            'time': time.time(),
            'text': None,  # 当前正在说的文本
        }

        # ③ 切换听模式
        self.mode = self.Mode.INTERRUPTED
        self.detector.set_system_talking(False)
        self.interrupt_count += 1

        if self.on_interrupt:
            self.on_interrupt()

        if self.on_mode_change:
            self.on_mode_change(self.mode)

        # 自动切回听
        self.mode = self.Mode.LISTENING

    def process_audio_frame(self, frame: np.ndarray,
                            tts_ref: Optional[np.ndarray] = None) -> Optional[str]:
        """
        处理一帧音频（全双工模式）。
        
        Args:
            frame: 麦克风捕获的音频帧
            tts_ref: TTS 参考信号（用于回声消除）
        
        Returns:
            transcript: 如果产生了新转录文本则返回
        """
        # 回声消除
        if tts_ref is not None and self.canceller:
            frame = self.canceller.process(frame, tts_ref)

        # 打断检测
        interrupt = self.detector.process_frame(frame)
        if interrupt:
            self._handle_interrupt()
            return None

        # ASR 转录（仅在听模式）
        if self.mode in (self.Mode.LISTENING, self.Mode.INTERRUPTED):
            if self.detector.is_speaking:
                text = self.asr.process_frame(frame)
                if text and self.on_transcript:
                    self.on_transcript(text)
                return text

        return None

    def reset(self):
        """重置全双工状态"""
        self.mode = self.Mode.IDLE
        self.detector.reset()
        self._interrupt_point = None
        if self.canceller:
            self.canceller.reset()

    def get_stats(self) -> dict:
        return {
            'total_rounds': self.total_rounds,
            'interrupts': self.interrupt_count,
            'interrupt_rate': self.interrupt_count / max(self.total_rounds, 1),
        }