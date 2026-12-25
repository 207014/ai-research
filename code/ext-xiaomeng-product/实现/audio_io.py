"""
audio_io — 音频 I/O 模块

Step 7 语音栈核心：20ms 帧捕获/播放，独立音频线程。
规格来源：设计文档 §5.1（听觉通路）、§26.1（语音管线）、§25.2（J37/J36a）

接线点:
  J37: 麦克风 → 听觉通路（音频块，100Hz）
  J36a: TTS → 扬声器播放（音频流）

Dependencies:
  - sounddevice（捕获/播放）
  - numpy（缓冲区操作）
  - torch（可选，用于 tensor 转换）
"""

import threading
import time
import numpy as np
from collections import deque
from typing import Optional, Callable

# ── 常量 ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000          # 16kHz 保底采样率
FRAME_SIZE = 320             # 20ms × 16kHz = 320 点
FRAME_DURATION = 0.020       # 20ms
BLOCK_SIZE = FRAME_SIZE      # sounddevice 块大小

# AEC 参考信号缓冲（Step 0-b 施工：供 AudioHubScheduler 消除自播回声）
REFERENCE_MAX_SECONDS = 4.0        # 参考信号最长保留 ~4s
REFERENCE_BUFFER_MAX_CHUNKS = 128  # 缓冲块上限（deque maxlen）

# ── 异常 ──────────────────────────────────────────────────────────
class AudioIOError(Exception):
    """音频 I/O 异常基类"""
    pass

class DeviceNotFoundError(AudioIOError):
    """找不到音频设备"""
    pass


# ── AudioCapture（音频捕获器） ──────────────────────────────────────
class AudioCapture:
    """
    麦克风音频捕获。后台线程持续录音，向回调投递 20ms 帧。
    
    J37: 每帧作为音频块输出到听觉通路。
    
    Usage:
        cap = AudioCapture()
        cap.start(callback=lambda frame: ...)
        ...
        cap.stop()
    """
    
    def __init__(self, sample_rate: int = SAMPLE_RATE, 
                 frame_size: int = FRAME_SIZE):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._callback: Optional[Callable] = None
        self._ring_buffer = deque(maxlen=64)  # ~1.3s 缓冲
        self._device_id: Optional[int] = None
    
    def list_devices(self):
        """列出可用音频输入设备"""
        try:
            import sounddevice as sd
            return sd.query_devices()
        except Exception as e:
            raise AudioIOError(f"无法枚举设备: {e}")
    
    def start(self, callback: Optional[Callable[[np.ndarray], None]] = None,
              device_id: Optional[int] = None):
        """
        启动捕获线程。
        
        Args:
            callback: 每帧回调，接收 (frame: np.ndarray[float32], shape=(320,))
            device_id: 输入设备 ID（None = 默认输入）
        """
        if self._running:
            return
        
        self._callback = callback
        self._device_id = device_id
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, 
                                        daemon=True, 
                                        name="audio-capture")
        self._thread.start()
    
    def stop(self):
        """停止捕获"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
    
    @property
    def is_running(self) -> bool:
        return self._running
    
    def read_latest(self, n_frames: int = 1) -> np.ndarray:
        """从环形缓冲区读取最近 n 帧"""
        frames = list(self._ring_buffer)[-n_frames:]
        if not frames:
            return np.zeros((n_frames, self.frame_size), dtype=np.float32)
        return np.array(frames, dtype=np.float32)
    
    def _capture_loop(self):
        """捕获主循环"""
        try:
            import sounddevice as sd
            
            def audio_callback(indata, frames, time_info, status):
                if status:
                    pass  # 静默忽略状态
                frame = indata[:, 0].copy().astype(np.float32)  # 单声道
                self._ring_buffer.append(frame)
                if self._callback:
                    try:
                        self._callback(frame)
                    except Exception:
                        pass  # 回调异常不打断捕获
            
            with sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=BLOCK_SIZE,
                device=self._device_id,
                channels=1,
                dtype='float32',
                callback=audio_callback
            ):
                while self._running:
                    sd.sleep(int(FRAME_DURATION * 500))  # 半帧周期轮询
                    
        except ImportError:
            raise AudioIOError("sounddevice 未安装，无法捕获音频")
        except Exception as e:
            raise AudioIOError(f"捕获失败: {e}")


# ── AudioPlayer（音频播放器） ──────────────────────────────────────
class AudioPlayer:
    """
    扬声器音频播放。支持流式播放音频块。
    
    J36a: 接收 TTS 输出音频流，播放到扬声器。
    
    Usage:
        player = AudioPlayer()
        player.start()
        player.play(audio_chunk)
        ...
        player.stop()
    """
    
    def __init__(self, sample_rate: Optional[int] = None):
        """
        Args:
            sample_rate: 目标采样率（Hz）。None = start() 时自动查询设备原生率。
                         传显式值（如 16000）保持向后兼容，行为不变。
        """
        self.sample_rate = sample_rate
        self._stream = None
        self._running = False
        self._lock = threading.Lock()
        self._open_rate: Optional[int] = None  # 流实际打开采样率
        # AEC 参考信号缓冲（Step 0-b）：记录最近播放的 PCM（16kHz 单声道）
        self._ref_chunks = deque(maxlen=REFERENCE_BUFFER_MAX_CHUNKS)
        self._ref_samples = 0
    
    def start(self, device_id: Optional[int] = None):
        """
        打开播放流——自动适配设备原生采样率，消除不必要重采样。
        
        策略:
          1. self.sample_rate 有显式值 → 请求该率，失败则降级到设备原生率
          2. self.sample_rate 为 None → 自动查询设备原生率，直接使用
          
        Args:
            device_id: 输出设备 ID（None = 系统默认输出）
        """
        if self._running:
            return
        try:
            import sounddevice as sd
        except ImportError:
            raise AudioIOError("sounddevice 未安装，无法播放音频")
        
        # 确定目标采样率
        if self.sample_rate is None:
            # 自动模式：使用设备原生率——单次转换路径
            try:
                dev_info = sd.query_devices(device_id)
                target_rate = int(dev_info.get('default_samplerate', 44100))
            except Exception:
                target_rate = 44100
        else:
            target_rate = self.sample_rate
        
        # 打开流：优先请求 target_rate，失败则降级到设备原生率
        try:
            self._stream = sd.OutputStream(
                samplerate=target_rate,
                channels=1,
                dtype='float32',
                device=device_id
            )
            self._open_rate = target_rate
        except Exception:
            # 降级：查询设备原生采样率（仅当 target_rate ≠ 原生率时触发）
            try:
                dev_info = sd.query_devices(device_id)
                native_rate = int(dev_info.get('default_samplerate', 44100))
            except Exception:
                native_rate = 44100
            try:
                self._stream = sd.OutputStream(
                    samplerate=native_rate,
                    channels=1,
                    dtype='float32',
                    device=device_id
                )
                self._open_rate = native_rate
            except Exception as e:
                raise AudioIOError(f"打开播放流失败(降级后): {e}")
        
        try:
            self._stream.start()
        except Exception as e:
            raise AudioIOError(f"启动播放流失败: {e}")
        self._running = True
    
    def play(self, audio_chunk: np.ndarray, src_rate: Optional[int] = None):
        """
        播放一个音频块。阻塞直到写入完成。
        若 src_rate 与实际打开采样率不同则自动重采样。
        
        Args:
            audio_chunk: 形状 (N,) 的 float32 数组
            src_rate: 源采样率（Hz）。自动模式（sample_rate=None）调用方**必须**传此值。
                      向后兼容模式（sample_rate=16000 等）缺省 = self.sample_rate。
        """
        if not self._running or self._stream is None:
            return
        if src_rate is None:
            src_rate = self.sample_rate
        if src_rate is None:
            raise AudioIOError(
                "src_rate is required when AudioPlayer is in auto-detect mode "
                "(sample_rate=None)")
        with self._lock:
            try:
                if src_rate != self._open_rate:
                    audio_chunk = resample_audio(audio_chunk, src_rate, self._open_rate)
                self._stream.write(audio_chunk)
                # AEC 参考：统一重采样到 16kHz（与音频中枢采样率一致；播放率
                # 不同也保持对齐），随后记入参考缓冲供 get_reference_buffer
                if self._open_rate != SAMPLE_RATE:
                    _ref = resample_audio(audio_chunk, self._open_rate, SAMPLE_RATE)
                else:
                    _ref = audio_chunk
                self._push_reference(_ref)
            except Exception as e:
                raise AudioIOError(f"播放失败: {e}")

    def _push_reference(self, pcm: np.ndarray):
        """
        记录最近播放的 PCM 到 AEC 参考缓冲（按最大秒数裁剪，防止无界增长）。

        由 play() 在成功写入流后调用；pcm 须为 16kHz float32（调用方已统一）。
        """
        if pcm is None or len(pcm) == 0:
            return
        self._ref_chunks.append(pcm)
        self._ref_samples += len(pcm)
        max_samples = int(REFERENCE_MAX_SECONDS * SAMPLE_RATE)
        while self._ref_samples > max_samples and len(self._ref_chunks) > 1:
            dropped = self._ref_chunks.popleft()
            self._ref_samples -= len(dropped)

    def get_reference_buffer(self,
                             max_seconds: float = REFERENCE_MAX_SECONDS) -> np.ndarray:
        """
        返回最近一段时间播放的 float32 PCM（AEC 参考信号）。

        供 AudioHubScheduler.set_reference_source 注入；返回 16kHz 单声道
        float32 数组（与音频中枢采样率一致）。无播放数据时返回空数组。

        Args:
            max_seconds: 返回最近多少秒（默认 4s；缓冲内不足则返回全部）

        Returns:
            pcm: (N,) float32，最近播放的音频（时间顺序）
        """
        with self._lock:
            if not self._ref_chunks:
                return np.array([], dtype=np.float32)
            pcm = np.concatenate([c for c in self._ref_chunks])
            cap = int(max_seconds * SAMPLE_RATE)
            if len(pcm) > cap:
                pcm = pcm[-cap:].copy()
            return pcm
    
    def clear_reference_buffer(self):
        """
        清空 AEC 参考缓冲（播放结束后调用）。

        防止残留参考在 AEC 中被持续相减（"幽灵回声"）而抑制后续用户语音；
        barge-in 打断路径经 player.stop() 自动清空。
        """
        with self._lock:
            self._ref_chunks.clear()
            self._ref_samples = 0

    def stop(self):
        """关闭播放流"""
        self._running = False
        with self._lock:
            if self._stream:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            # 停止播放 → 无参考信号，清空 AEC 参考缓冲
            self._ref_chunks.clear()
            self._ref_samples = 0
    
    @property
    def is_running(self) -> bool:
        return self._running


# ── AudioRingBuffer（环形缓冲） ──────────────────────────────────
class AudioRingBuffer:
    """
    可配置长度的环形音频缓冲区。
    用于保存最近一段时间的音频数据（如 barge-in 的 120ms 窗）。
    """
    
    def __init__(self, max_duration_ms: float = 500.0, 
                 sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_duration_ms / 1000)
        self._buffer = np.zeros(self.max_samples, dtype=np.float32)
        self._pos = 0
        self._full = False
    
    def push(self, frame: np.ndarray):
        """推入一帧音频"""
        n = len(frame)
        if n >= self.max_samples:
            self._buffer[:] = frame[-self.max_samples:]
            self._pos = 0
            self._full = True
            return
        
        end = self._pos + n
        if end <= self.max_samples:
            self._buffer[self._pos:end] = frame
        else:
            # 环绕写入
            first = self.max_samples - self._pos
            self._buffer[self._pos:] = frame[:first]
            self._buffer[:end - self.max_samples] = frame[first:]
        
        self._pos = (self._pos + n) % self.max_samples
        if self._pos < n:
            self._full = True
    
    def get_all(self) -> np.ndarray:
        """获取全部缓冲数据（时间顺序）"""
        if not self._full:
            return self._buffer[:self._pos].copy()
        return np.concatenate([self._buffer[self._pos:], 
                              self._buffer[:self._pos]])
    
    def get_last(self, duration_ms: float) -> np.ndarray:
        """获取最近 duration_ms 毫秒的数据"""
        n = int(self.sample_rate * duration_ms / 1000)
        if n >= self.max_samples:
            return self.get_all()
        all_data = self.get_all()
        return all_data[-n:] if len(all_data) >= n else all_data
    
    def clear(self):
        """清空缓冲区"""
        self._buffer.fill(0.0)
        self._pos = 0
        self._full = False


# ── AudioFrame（单帧运算辅助） ────────────────────────────────────
def frame_to_tensor(frame: np.ndarray) -> 'torch.Tensor':
    """将 numpy 帧转为 torch tensor（1, 1, T）"""
    import torch
    return torch.from_numpy(frame).unsqueeze(0).unsqueeze(0).float()


def frames_to_tensor(frames: np.ndarray) -> 'torch.Tensor':
    """将多帧 (N, T) 转为 torch tensor（1, 1, N*T）"""
    import torch
    return torch.from_numpy(frames.reshape(-1)).unsqueeze(0).unsqueeze(0).float()


def resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """
    重采样音频（线性插值）。
    
    用于 TTS (24kHz) → AudioPlayer (16kHz) 的采样率转换。
    
    Args:
        audio: 输入音频 (N,) float32
        src_rate: 源采样率 (Hz)
        dst_rate: 目标采样率 (Hz)
    
    Returns:
        resampled: 重采样后的音频 (M,) float32
    """
    if src_rate == dst_rate:
        return audio.copy()
    
    n_src = len(audio)
    n_dst = int(n_src * dst_rate / src_rate)
    
    if n_dst == 0:
        return np.array([], dtype=np.float32)
    
    # 线性插值
    src_indices = np.arange(n_dst) * src_rate / dst_rate
    src_indices = np.clip(src_indices, 0, n_src - 1)
    
    lo = np.floor(src_indices).astype(np.int64)
    hi = np.minimum(lo + 1, n_src - 1)
    frac = (src_indices - lo).astype(np.float32)
    
    resampled = audio[lo] * (1 - frac) + audio[hi] * frac
    return resampled.astype(np.float32)


def compute_rms(frame: np.ndarray) -> float:
    """计算帧的 RMS 能量"""
    return float(np.sqrt(np.mean(frame ** 2)))


def compute_amplitude_envelope(frame: np.ndarray) -> float:
    """计算帧的幅度包络（用于口型驱动）"""
    return float(np.max(np.abs(frame)))


# ── 便捷工厂 ──────────────────────────────────────────────────────
def create_audio_io(capture_callback: Optional[Callable] = None,
                    sample_rate: int = SAMPLE_RATE):
    """
    创建并启动完整的 AudioCapture + AudioPlayer 对。
    
    Returns:
        (capture, player) 元组
    """
    cap = AudioCapture(sample_rate=sample_rate)
    player = AudioPlayer(sample_rate=sample_rate)
    cap.start(callback=capture_callback)
    player.start()
    return cap, player