"""
vad — 语音活动检测（Silero VAD 包装）

Step 7 语音栈：实时检测用户是否在说话。
规格来源：设计文档 §26.2（barge-in 打断判定）

VAD 参数（来自规格）:
  θ_vad = 0.75（Silero 社区推荐中值）
  t_min_speech = 50ms（最小语音段时长）
  silence_endpoint = 300ms（静音判据）

自校准:
  误打断率 / 漏打断率 → 在线微调 θ_vad，每用户独立参数

接线:
  位于 麦克风 ─→ VAD ─→ 流式ASR 管线前端

Dependencies:
  - silero-vad
  - torch
"""

import os
import shutil
import tempfile
import threading
import time
import numpy as np
from typing import Optional, Callable, List
from collections import deque

# ── 常量 ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
FRAME_SIZE = 320               # 20ms @16kHz
# Silero VAD 模型要求最小帧长 ≥512 点（32ms@16k）；320 点帧须拼接到 512
VAD_MODEL_MIN_FRAME = 512
DEFAULT_VAD_THRESHOLD = 0.75   # θ_vad
DEFAULT_MIN_SPEECH_MS = 50     # t_min_speech
DEFAULT_SILENCE_ENDPOINT_MS = 300  # 静音端点

# ── 模型本地固化路径（检查D#6 / P1：silero_vad 免自动下载）────────
# 模型已预下载固化到 models/vad/silero_vad.jit；加载优先读本地，
# 本地缺失才兜底走 silero_vad.load_silero_vad()（自动下载），
# 且自动下载路径标注"建议预下载固化"（断网环境下自动下载会失败）。
_DEFAULT_MODEL_RELPATH = os.path.join("models", "vad", "silero_vad.jit")


def _local_model_path() -> Optional[str]:
    """返回本地固化模型路径（存在则返回绝对路径，否则 None）。
    位置 = 本文件所在目录/models/vad/silero_vad.jit。"""
    try:
        base = os.path.dirname(os.path.abspath(__file__))
        p = os.path.join(base, _DEFAULT_MODEL_RELPATH)
        return p if os.path.isfile(p) else None
    except Exception:
        return None


def _torch_ascii_temp_path(src: str) -> Optional[str]:
    """torch.jit.load 在 Windows 上对中文路径 fopen 失败（errno 2），
    把模型临时拷贝到 ASCII 路径（%TEMP%）再加载；返回临时路径或 None。
    调用方负责用完清理。"""
    try:
        if not src or not os.path.isfile(src):
            return None
        # 路径中全 ASCII 则直接用
        if all(ord(c) < 128 for c in src):
            return src
        tmpdir = tempfile.mkdtemp(prefix="dsh_vad_")
        dst = os.path.join(tmpdir, "silero_vad.jit")
        shutil.copy2(src, dst)
        return dst
    except Exception:
        return None


class VADError(Exception):
    """VAD 异常基类"""
    pass


class ModelLoadError(VADError):
    """模型加载失败"""
    pass


# ── SileroVAD（核心检测器） ──────────────────────────────────────
class SileroVAD:
    """
    Silero VAD 检测器包装。
    
    加载预训练的 Silero VAD 模型，对音频帧逐帧计算语音概率。
    
    Usage:
        vad = SileroVAD()
        prob = vad.predict(frame)  # 0~1 概率
    """
    
    def __init__(self, model_path: Optional[str] = None,
                 sample_rate: int = SAMPLE_RATE,
                 force_onnx: bool = False):
        """
        Args:
            model_path: 模型路径（None = 自动下载最新版）
            sample_rate: 采样率（必须与模型匹配）
            force_onnx: 强制使用 ONNX 运行时（若可用）
        """
        self.sample_rate = sample_rate
        self._model = None
        self._load_model(model_path, force_onnx)
    
    def _load_model(self, model_path: Optional[str] = None,
                    force_onnx: bool = False):
        """加载 Silero VAD 模型。

        加载优先级（检查D#6 / P1 本地固化）：
          1) 显式 model_path（调用方指定）
          2) 本地固化路径 models/vad/silero_vad.jit（免下载，推荐）
          3) 兜底 silero_vad.load_silero_vad() 自动下载（标注"建议预下载固化"，
             断网环境下会失败）

        2026-08-26 P0 修复（实机四坑）：
          a) 系统 python 的 torchaudio ABI 崩（WinError 127）→ 不再依赖
             silero_vad.load_silero_vad()（它 import torchaudio 即崩）；
             .jit 模型直接用 torch.jit.load 加载，绕开该链。
          b) silero_vad 6.2.1 已移除 model_path 参数（load_silero_vad 只收
             onnx/opset_version）→ 旧调用必 TypeError，改用 torch.jit.load。
          c) 模型要求帧长 ≥512 点（32ms@16k），320 点帧在 predict 内拼接；
             加载与帧长问题分离。
          d) Windows 中文路径崩 torch.jit.load（errno 2 fopen）→
             模型先拷到 ASCII 临时路径再加载。
        """
        import torch
        import silero_vad  # noqa: F401  # 仅用于探测可用性；不再走其加载链

        if model_path:
            # 1) 显式本地路径
            src = str(model_path)
        else:
            local = _local_model_path()
            if local is not None:
                # 2) 本地固化模型优先（models/vad/silero_vad.jit）
                src = local
            else:
                # 3) 兜底：自动下载（建议预下载固化；已注释不再改走旧链）
                print("  [WARN] vad: 本地固化模型缺失（models/vad/silero_vad.jit），"
                      "尝试 silero_vad 自动下载兜底")
                try:
                    self._model = silero_vad.load_silero_vad()
                    self._tmp_model_path = None
                    return
                except Exception as e:
                    raise ModelLoadError(
                        f"模型加载失败（本地固化缺失且自动下载失败）: {e}"
                    )

        ascii_path = _torch_ascii_temp_path(src)
        if ascii_path is None:
            raise ModelLoadError(f"模型文件不存在或无法访问: {src}")
        self._tmp_model_path = ascii_path
        try:
            model = torch.jit.load(ascii_path)
            model.eval()
        except Exception as e:
            raise ModelLoadError(f"torch.jit.load 失败: {e}")
        self._model = model

        # ONNX 请求：如果 onnxruntime 可用且用户显式要求，尝试加载 ONNX 版
        if force_onnx:
            try:
                import onnxruntime  # noqa: F401
                self._model = silero_vad.load_silero_vad(onnx=True)
            except Exception:
                pass  # ONNX 不可用，保持 PyTorch（不抛错，保底可用）

    def _pad_to_model_frame(self, frame: np.ndarray) -> np.ndarray:
        """把任意长度帧拼接到模型要求的最小帧长（512 点 @16k，32ms）。
        320 点帧（20ms）补零垫到 512；>512 直接截断。返回 float32 一维数组。"""
        f = np.asarray(frame, dtype=np.float32).ravel()
        n = len(f)
        if n == VAD_MODEL_MIN_FRAME:
            return f
        if n < VAD_MODEL_MIN_FRAME:
            pad = np.zeros(VAD_MODEL_MIN_FRAME - n, dtype=np.float32)
            return np.concatenate([f, pad])
        return f[:VAD_MODEL_MIN_FRAME]

    def _cleanup_temp(self):
        """清理 ASCII 临时拷贝（模型用完/对象销毁时调用）"""
        p = getattr(self, "_tmp_model_path", None)
        if p and p != self._model and p and os.path.dirname(p).startswith(
                tempfile.gettempdir()):
            try:
                shutil.rmtree(os.path.dirname(p), ignore_errors=True)
            except Exception:
                pass
        self._tmp_model_path = None

    def close(self):
        """显式释放：清理 ASCII 临时拷贝（模型用完可调；幂等，可重复调用）"""
        self._cleanup_temp()

    def __del__(self):
        # 兜底（收尾 T8）：对象销毁时自动清理临时拷贝，杜绝 %TEMP%\\dsh_vad_* 残留。
        # 异常安全：任何失败（含解释器退出期模块属性已被置 None）只静默，绝不外抛。
        try:
            self._cleanup_temp()
        except Exception:
            pass

    def predict(self, frame: np.ndarray) -> float:
        """
        对单帧做 VAD 检测。

        Args:
            frame: 形状 (320,) float32 音频帧（内部拼接至 512 点）
                   或形状 (512,)（满足模型最小帧长）

        Returns:
            speech_prob: 0~1 的语音概率
        """
        if self._model is None:
            return 0.0

        import torch
        padded = self._pad_to_model_frame(frame)
        tensor = torch.from_numpy(padded).unsqueeze(0).float()
        with torch.no_grad():
            prob = self._model(tensor, self.sample_rate).item()
        return prob

    def predict_batch(self, frames: np.ndarray) -> np.ndarray:
        """
        批处理多帧 VAD 检测。

        Args:
            frames: 形状 (N, 320) float32（每帧内部拼接至 512 点）
                   或形状 (N, 512)

        Returns:
            形状 (N,) 的语音概率数组
        """
        if self._model is None:
            return np.zeros(len(frames), dtype=np.float32)

        import torch
        results = []
        for frame in frames:
            padded = self._pad_to_model_frame(frame)
            tensor = torch.from_numpy(padded).unsqueeze(0).float()
            with torch.no_grad():
                prob = self._model(tensor, self.sample_rate).item()
            results.append(prob)
        return np.array(results, dtype=np.float32)


# ── VADState（语音活动状态机） ────────────────────────────────────
class VADState:
    """
    基于 VAD 概率流的语音活动状态机。
    
    状态转换:
      SILENCE → SPEECH (当 prob > θ_vad 持续 t_min_speech)
      SPEECH → SILENCE (当 prob < θ_vad 持续 silence_endpoint)
    
    Attributes:
        state: 'silence' | 'speech'
        speech_duration_ms: 当前语音段的持续时长（ms）
        last_speech_time: 最后检测到语音的时间戳
    """
    
    def __init__(self, threshold: float = DEFAULT_VAD_THRESHOLD,
                 min_speech_ms: int = DEFAULT_MIN_SPEECH_MS,
                 silence_endpoint_ms: int = DEFAULT_SILENCE_ENDPOINT_MS,
                 sample_rate: int = SAMPLE_RATE,
                 frame_size: int = FRAME_SIZE):
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.silence_endpoint_ms = silence_endpoint_ms
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        
        self.state = 'silence'
        self.speech_duration_ms = 0.0
        self.last_speech_time = 0.0
        self.silence_duration_ms = 0.0
        self._speech_start_time = 0.0
        self._pending_speech = False  # 是否在预语音积累阶段
        self._frame_duration_ms = (frame_size / sample_rate) * 1000
    
    def update(self, prob: float, timestamp: Optional[float] = None) -> str:
        """
        用一帧 VAD 概率更新状态。
        
        Args:
            prob: 本帧语音概率 (0~1)
            timestamp: 可选时间戳（秒）
        
        Returns:
            当前状态: 'silence' | 'speech'
        """
        now = timestamp if timestamp is not None else time.time()
        
        if prob > self.threshold:
            # 语音区：可能从静音切换或持续语音
            if self.state == 'silence' and not self._pending_speech:
                # 首次检测到语音，记录开始时间
                self._speech_start_time = now
                self._pending_speech = True
                self.silence_duration_ms = 0.0
            
            if self._pending_speech:
                self.speech_duration_ms = (now - self._speech_start_time) * 1000
                if self.speech_duration_ms >= self.min_speech_ms and self.state == 'silence':
                    self.state = 'speech'
                    self._pending_speech = False
            else:
                # 已经在 speech 状态
                self.speech_duration_ms = (now - self._speech_start_time) * 1000
            
            self.last_speech_time = now
        else:
            # 静音区
            self._pending_speech = False  # 取消预语音积累
            if self.state == 'speech':
                self.silence_duration_ms += self._frame_duration_ms
                if self.silence_duration_ms >= self.silence_endpoint_ms:
                    self.state = 'silence'
                    self.speech_duration_ms = 0.0
            else:
                self.silence_duration_ms += self._frame_duration_ms
        
        return self.state
    
    def reset(self):
        """重置状态为 silence"""
        self.state = 'silence'
        self.speech_duration_ms = 0.0
        self.silence_duration_ms = 0.0
        self.last_speech_time = 0.0
        self._pending_speech = False
    
    def is_speech(self) -> bool:
        return self.state == 'speech'


# ── VADStream（流式 VAD 处理器） ──────────────────────────────────
class VADStream:
    """
    流式 VAD 处理器，连接 AudioCapture → SileroVAD → VADState。
    
    从音频帧流中实时检测语音活动，通过回调通知状态变更。
    
    Usage:
        vad_model = SileroVAD()
        stream = VADStream(vad_model)
        stream.on_speech_start = lambda: print("开始说话")
        stream.on_speech_end = lambda: print("结束说话")
        stream.process_frame(frame)
    """
    
    def __init__(self, vad_model: SileroVAD,
                 threshold: float = DEFAULT_VAD_THRESHOLD,
                 min_speech_ms: int = DEFAULT_MIN_SPEECH_MS,
                 silence_endpoint_ms: int = DEFAULT_SILENCE_ENDPOINT_MS):
        self.vad = vad_model
        self.state = VADState(threshold, min_speech_ms, silence_endpoint_ms)
        
        # 回调（由外部设置）
        self.on_speech_start: Optional[Callable] = None
        self.on_speech_end: Optional[Callable] = None
        self.on_probability: Optional[Callable[[float], None]] = None
        
        # 自校准数据
        self._false_interrupts = 0
        self._missed_interrupts = 0
        self._total_checks = 0
        
        # 历史概率（用于自校准）
        self._prob_history = deque(maxlen=50)  # 最近 1s
    
    def process_frame(self, frame: np.ndarray) -> float:
        """
        处理一帧音频，返回语音概率。
        
        Args:
            frame: 形状 (320,) float32
        
        Returns:
            speech_prob: 0~1
        """
        prob = self.vad.predict(frame)
        self._prob_history.append(prob)
        
        prev_state = self.state.state
        new_state = self.state.update(prob)
        
        if self.on_probability:
            self.on_probability(prob)
        
        # 状态变更回调
        if prev_state == 'silence' and new_state == 'speech':
            if self.on_speech_start:
                self.on_speech_start()
        elif prev_state == 'speech' and new_state == 'silence':
            if self.on_speech_end:
                self.on_speech_end()
        
        return prob
    
    @property
    def speech_duration_ms(self) -> float:
        return self.state.speech_duration_ms
    
    @property
    def is_speaking(self) -> bool:
        return self.state.is_speech()
    
    # ── 自校准 ──────────────────────────────────────────────────
    def record_false_interrupt(self):
        """记录一次误打断（用户继续说原话时被打断）"""
        self._false_interrupts += 1
        self._total_checks += 1
        self._auto_calibrate()
    
    def record_missed_interrupt(self):
        """记录一次漏打断（用户已开口系统仍在说）"""
        self._missed_interrupts += 1
        self._total_checks += 1
        self._auto_calibrate()
    
    def _auto_calibrate(self):
        """根据误打断/漏打断率微调 θ_vad"""
        if self._total_checks < 5:
            return
        
        false_rate = self._false_interrupts / max(self._total_checks, 1)
        miss_rate = self._missed_interrupts / max(self._total_checks, 1)
        
        if false_rate > 0.3 and miss_rate < 0.1:
            # 误打断过多 → 提高阈值
            self.state.threshold = min(0.95, self.state.threshold + 0.02)
        elif miss_rate > 0.3 and false_rate < 0.1:
            # 漏打断过多 → 降低阈值
            self.state.threshold = max(0.5, self.state.threshold - 0.02)
    
    def get_calibration_stats(self) -> dict:
        return {
            'threshold': self.state.threshold,
            'false_interrupts': self._false_interrupts,
            'missed_interrupts': self._missed_interrupts,
            'total_checks': self._total_checks,
        }
    
    def reset(self):
        """重置状态机和统计数据"""
        self.state.reset()
        self._false_interrupts = 0
        self._missed_interrupts = 0
        self._total_checks = 0
        self._prob_history.clear()


# ── 便捷工厂 ──────────────────────────────────────────────────────
def create_vad(threshold: float = DEFAULT_VAD_THRESHOLD) -> VADStream:
    """创建并返回就绪的 VADStream 实例"""
    model = SileroVAD()
    return VADStream(model, threshold=threshold)