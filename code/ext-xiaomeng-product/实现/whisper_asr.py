"""
whisper_asr — ASR 流式转录（whisper.cpp 包装）

Step 7 语音栈：流式语音识别，将音频转为文字。
规格来源：设计文档 §26.1（语音管线）、§26.3（AMD 路线修正）

接线点:
  J38: 听觉通路 → 语言引擎（词/构式，事件驱动）

后端:
  - 首选: whisper.cpp Vulkan（AMD/NVIDIA/Intel 通用，~15x 加速实测）
  - 降级: pywhispercpp CPU（~0.2x 实时 large-v3）
  - large-v3 模型，显存 ~1.5GB

Dependencies:
  - pywhispercpp（whisper.cpp Python 绑定，CPU 降级用）
  - vulkan_backend（whisper-server 子进程包装，GPU 主力）
  - numpy
"""

import threading
import time
import logging
import queue
import numpy as np
from typing import Optional, Callable, List
from collections import deque

logger = logging.getLogger("whisper_asr")

# ── 常量 ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
FRAME_SIZE = 320               # 20ms @16kHz

# 流式参数
STREAM_WINDOW_MS = 2000        # 2s 滑动窗口（ASR 处理窗）
STREAM_HOP_MS = 500            # 500ms 步进
STREAM_WINDOW_SAMPLES = int(SAMPLE_RATE * STREAM_WINDOW_MS / 1000)
STREAM_HOP_SAMPLES = int(SAMPLE_RATE * STREAM_HOP_MS / 1000)

# 首词延迟估算
FIRST_WORD_DELAY_MS = 200      # 流式首词 150-250ms，取中值


class ASRError(Exception):
    """ASR 异常基类"""
    pass


class ModelLoadError(ASRError):
    """模型加载失败"""
    pass


# ── 后端枚举 ──────────────────────────────────────────────────────
class BackendType:
    VULKAN = "vulkan"           # whisper-server.exe Vulkan GPU
    CPU_PYWHISPERCPP = "cpu"    # pywhispercpp CPU
    NONE = "none"               # 未加载


# ── WhisperASR（whisper.cpp 包装器，双后端） ──────────────────────
class WhisperASR:
    """
    whisper.cpp 的 Python 包装，支持流式转录。

    自动选择后端:
      1. 若 use_gpu=True → 尝试 Vulkan 后端（whisper-server）
      2. 若 Vulkan 不可用 → 降级到 pywhispercpp CPU
      3. 若 use_gpu=False → 直接使用 pywhispercpp CPU

    Usage:
        asr = WhisperASR()
        text = asr.transcribe(audio_segment)
        # 或流式模式
        asr.start_streaming(callback=lambda text: ...)
        asr.feed_audio(frame)
        asr.stop_streaming()
    """

    def __init__(self, model_path: Optional[str] = None,
                 model_name: str = 'tiny',
                 use_gpu: bool = True,
                 n_threads: int = 4,
                 sample_rate: int = SAMPLE_RATE,
                 lazy_load: bool = False):
        """
        Args:
            model_path: 本地模型文件路径（None = 自动发现）
            model_name: 模型名（默认 'tiny'；Vulkan 后端始终用 large-v3）
            use_gpu: 是否优先启用 GPU（Vulkan 后端）
            n_threads: CPU 线程数
            sample_rate: 音频采样率
            lazy_load: 延迟加载模型（首次调用时加载，避免导入时阻塞）
        """
        self.sample_rate = sample_rate
        self.use_gpu = use_gpu
        self.n_threads = n_threads
        self.model_name = model_name
        self.model_path = model_path

        # 后端状态
        self._vulkan_backend = None
        self._pywhispercpp_model = None
        self._backend = BackendType.NONE
        self._lazy_load = lazy_load
        self._model_loaded = False

        # 立即加载或延迟加载
        if not lazy_load:
            self._load_model()

    def _ensure_loaded(self):
        """确保模型已加载（延迟加载支持）"""
        if not self._model_loaded:
            self._load_model()
            self._model_loaded = True

    def _load_model(self):
        """加载模型，优先 Vulkan GPU，自动降级 CPU"""
        if self.use_gpu:
            # ── 尝试 1: Vulkan 后端（whisper-server） ─────────
            if self._try_vulkan():
                logger.info("[whisper_asr] ✅ Vulkan 后端激活 (GPU)")
                self._model_loaded = True
                return

            logger.warning("[whisper_asr] Vulkan 后端不可用，尝试 CPU 降级")
            # fall through to CPU

        # ── 尝试 2: pywhispercpp CPU ────────────────────────
        if self._try_pywhispercpp_cpu():
            logger.info(f"[whisper_asr] ⚠️ CPU 后端激活 (pywhispercpp, {self.model_name})")
            self._model_loaded = True
            return

        # ── 全部失败 ──────────────────────────────────────────
        logger.error("[whisper_asr] ❌ 所有后端加载失败")
        self._model_loaded = False
        import warnings
        warnings.warn(
            "whisper.cpp 模型加载失败。"
            "请安装: pip install pywhispercpp 或检查 vulkan-bin 路径"
        )

    def _try_vulkan(self) -> bool:
        """尝试启动 whisper-server Vulkan 后端"""
        try:
            from vulkan_backend import VulkanBackend
        except ImportError:
            logger.warning("vulkan_backend 模块未找到（跳过 Vulkan）")
            return False

        try:
            backend = VulkanBackend(
                model_path=self.model_path,
                n_threads=self.n_threads,
            )
            if backend.start(timeout_ms=30000):
                self._vulkan_backend = backend
                self._backend = BackendType.VULKAN
                return True
            else:
                logger.warning("Vulkan 后端启动失败")
                return False
        except Exception as e:
            logger.warning(f"Vulkan 后端异常: {e}")
            return False

    def _try_pywhispercpp_cpu(self) -> bool:
        """尝试加载 pywhispercpp CPU 模型"""
        try:
            from pywhispercpp.model import Model
        except ImportError as e:
            raise ModelLoadError(
                f"缺少依赖: {e}。请安装: pip install pywhispercpp"
            )

        try:
            self._pywhispercpp_model = Model(
                model=self.model_path if self.model_path else self.model_name,
                n_threads=self.n_threads,
                context_params=None,  # CPU
            )
            self._backend = BackendType.CPU_PYWHISPERCPP
            return True
        except Exception as e:
            logger.warning(f"pywhispercpp 加载失败: {e}")
            return False

    def stop(self):
        """停止后端，释放资源"""
        if self._vulkan_backend:
            try:
                self._vulkan_backend.stop()
            except Exception:
                pass
            self._vulkan_backend = None
        self._pywhispercpp_model = None
        self._backend = BackendType.NONE

    def __del__(self):
        self.stop()

    def _get_models_dir(self) -> str:
        """获取模型存放目录（pywhispercpp 兼容方法）"""
        try:
            from pywhispercpp.utils import get_models_dir as _get
            return _get()
        except Exception:
            import os
            return os.path.join(os.path.expanduser("~"), ".cache", "whispercpp")

    def transcribe(self, audio: np.ndarray) -> str:
        """
        对整段音频做转录。

        Args:
            audio: 形状 (N,) float32，16kHz

        Returns:
            转录文本
        """
        self._ensure_loaded()
        
        if self._backend == BackendType.VULKAN:
            return self._vulkan_backend.transcribe_text(audio)

        if self._backend == BackendType.CPU_PYWHISPERCPP:
            if self._pywhispercpp_model is None:
                raise ASRError("pywhispercpp 模型未加载")
            try:
                segments = self._pywhispercpp_model.transcribe(
                    audio,
                    n_threads=self.n_threads,
                )
                texts = [seg.text for seg in segments]
                return " ".join(texts)
            except Exception as e:
                raise ASRError(f"转录失败: {e}")

        raise ASRError("ASR 模型未加载")

    def transcribe_segments(self, audio: np.ndarray) -> List[dict]:
        """
        分段转录，返回每段的时间戳和文本。

        Returns:
            [{'start': float_sec, 'end': float_sec, 'text': str}, ...]
        """
        self._ensure_loaded()
        if self._backend == BackendType.VULKAN:
            segments = self._vulkan_backend.transcribe(audio)
            return [{
                'start': seg.t0 / 100.0,
                'end': seg.t1 / 100.0,
                'text': seg.text,
            } for seg in segments]

        if self._backend == BackendType.CPU_PYWHISPERCPP:
            if self._pywhispercpp_model is None:
                return []
            try:
                segments = self._pywhispercpp_model.transcribe(
                    audio,
                    n_threads=self.n_threads,
                )
                return [{
                    'start': seg.t0 / 100.0,
                    'end': seg.t1 / 100.0,
                    'text': seg.text,
                } for seg in segments]
            except Exception as e:
                raise ASRError(f"分段转录失败: {e}")

        return []

    @property
    def is_loaded(self) -> bool:
        return self._backend != BackendType.NONE

    @property
    def backend_type(self) -> str:
        """当前后端类型：vulkan / cpu / none"""
        return self._backend


# ── StreamingASR（流式 ASR 处理器） ───────────────────────────────
class StreamingASR:
    """
    流式 ASR 处理器。

    维护一个滑动窗口音频缓冲区，周期性推送到 whisper.cpp 做增量转录。
    输出部分结果通过回调通知。

    Step 0-b（ASR 出回调线程）：满 2s 窗的转写不再在 feed() 内同步执行
    ——那会阻塞 20ms 帧回调线程（Vulkan ~230ms / CPU 数秒每窗）；改为投递
    后台队列由独立工作线程串行转写。feed()（帧回调线程）只做门控与缓存。

    规格参数:
      - 首词延迟: 150-250ms（流式）
      - 滑动窗口: ~2s
      - 步进: ~500ms

    Usage:
        asr_model = WhisperASR()
        stream = StreamingASR(asr_model)
        stream.on_partial_result = lambda text: print(f"部分: {text}")
        stream.on_final_result = lambda text: print(f"最终: {text}")
        stream.feed(frame)
        ...
        stream.stop()
    """

    # 后台转写队列上限：超出丢弃最老窗（部分结果尽力而为，最终文本走段级转写）
    _QUEUE_MAX = 48

    def __init__(self, asr: WhisperASR,
                 window_ms: int = STREAM_WINDOW_MS,
                 hop_ms: int = STREAM_HOP_MS):
        self.asr = asr
        self.window_samples = int(SAMPLE_RATE * window_ms / 1000)
        self.hop_samples = int(SAMPLE_RATE * hop_ms / 1000)

        # 音频缓冲区
        self._buffer = deque()
        self._buffer_samples = np.array([], dtype=np.float32)

        # 上次处理的位置
        self._last_processed = 0

        # 回调
        self.on_partial_result: Optional[Callable[[str], None]] = None
        self.on_final_result: Optional[Callable[[str], None]] = None

        # 流式状态
        self._is_streaming = False
        self._last_text = ""
        self._accumulated_text = ""

        # 线程安全
        self._lock = threading.Lock()

        # Step 0-b：后台转写队列 + 工作线程（转写移出帧回调线程）
        self._transcribe_queue = queue.Queue(maxsize=self._QUEUE_MAX)
        self._epoch = 0                # reset() 递增，使队列中作废窗口失效
        self._worker_stopped = False
        self._worker = threading.Thread(target=self._worker_loop,
                                        daemon=True,
                                        name="asr-stream-worker")
        self._worker.start()

    def feed(self, frame: np.ndarray):
        """送入一帧音频（帧回调线程；只做门控与缓存，转写在后台线程执行）"""
        with self._lock:
            self._buffer_samples = np.concatenate(
                [self._buffer_samples, frame]
            )

            # 当缓冲达到窗口大小：切片 + 步进，投递后台转写队列（不阻塞回调线程）
            if len(self._buffer_samples) >= self.window_samples:
                window = self._buffer_samples[:self.window_samples].copy()
                self._buffer_samples = self._buffer_samples[self.hop_samples:]
                epoch = self._epoch
                try:
                    self._transcribe_queue.put((epoch, window), block=False)
                except queue.Full:
                    pass  # 队列满：丢弃本窗（部分结果尽力而为，不阻塞帧回调）
                self._last_processed += 1

    def _worker_loop(self):
        """
        后台转写线程：串行消费窗口队列，执行 transcribe 与结果回调。

        回调在锁外调用（避免用户回调反入 feed 造成死锁）。
        """
        while True:
            job = self._transcribe_queue.get()
            if job is None:
                break
            epoch, window = job

            try:
                text = self.asr.transcribe(window)
            except Exception:
                continue  # 静默跳过失败窗（与原实现一致）

            with self._lock:
                if epoch != self._epoch:
                    continue  # reset() 后作废的窗口
                if not text or text == self._last_text:
                    continue
                self._accumulated_text += (" " + text
                                           if self._accumulated_text else text)
                self._last_text = text
                accumulated = self._accumulated_text
                is_final = any(text.rstrip().endswith(p) for p in '.!?。！？')
                if is_final:
                    self._accumulated_text = ""

            # 回调在锁外调用（避免用户回调反入 feed 造成死锁）
            if self.on_partial_result:
                try:
                    self.on_partial_result(text)
                except Exception:
                    pass
            if is_final and self.on_final_result:
                try:
                    self.on_final_result(accumulated)
                except Exception:
                    pass

    def reset(self):
        """重置缓冲区（epoch 递增，使队列中待转写窗作废）"""
        with self._lock:
            self._epoch += 1
            self._buffer_samples = np.array([], dtype=np.float32)
            self._last_text = ""
            self._accumulated_text = ""

    def stop(self):
        """停止后台转写线程（幂等；发送哨兵退出）"""
        if self._worker_stopped:
            return
        self._worker_stopped = True
        try:
            self._transcribe_queue.put(None, block=False)
        except Exception:
            pass

    def get_accumulated_text(self) -> str:
        """获取累积文本（后台线程写入，锁保护读取）"""
        with self._lock:
            return self._accumulated_text

    @property
    def is_streaming(self) -> bool:
        return self._is_streaming


# ── ASRPipeline（ASR 管线完整包装） ───────────────────────────────
class ASRPipeline:
    """
    ASR 管线（VAD → ASR → 文本输出）。
    仅在检测到语音时才送入 ASR，减少无效计算。

    J38: 输出词/构式到语言引擎。
    """

    def __init__(self, asr_model: WhisperASR,
                 streaming: bool = True,
                 window_ms: int = STREAM_WINDOW_MS):
        self.asr = asr_model
        self.streaming = StreamingASR(self.asr, window_ms=window_ms) if streaming else None

        # VAD 门控
        self.vad_enabled = False
        self._vad_state = None

        # 输出回调
        self.on_transcript: Optional[Callable[[str], None]] = None

        # 性能统计
        self.total_audio_ms = 0
        self.total_process_time_ms = 0

    def transcribe(self, audio: np.ndarray) -> str:
        """直接转录一段音频（委托给底层 WhisperASR）"""
        return self.asr.transcribe(audio)

    def set_vad_gate(self, vad_state):
        """
        关联 VADState，仅在语音活动时处理音频。
        """
        self.vad_enabled = True
        self._vad_state = vad_state

    def process_frame(self, frame: np.ndarray) -> Optional[str]:
        """
        处理一帧音频。

        Args:
            frame: 形状 (320,) float32

        Returns:
            如果产生了新文本则返回，否则 None
        """
        if self.vad_enabled and self._vad_state:
            if not self._vad_state.is_speech():
                return None

        if self.streaming:
            self.streaming.feed(frame)
            text = self.streaming.get_accumulated_text()
            return text if text else None
        else:
            # 非流式：累积到整窗再转
            text = self.asr.transcribe(frame)
            return text


# ── 便捷工厂 ──────────────────────────────────────────────────────
def create_asr(model_name: str = 'ggml-large-v3.bin',
               use_gpu: bool = True,
               streaming: bool = True) -> ASRPipeline:
    """创建并返回就绪的 ASR Pipeline"""
    model = WhisperASR(model_name=model_name, use_gpu=use_gpu)
    return ASRPipeline(model, streaming=streaming)