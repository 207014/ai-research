# -*- coding: utf-8 -*-
"""
vulkan_backend — whisper.cpp Vulkan 后端（whisper-server 子进程包装）

使用预编译的 whisper-server.exe（含 ggml-vulkan.dll）通过 HTTP API 提供
GPU 加速的 ASR 转录。自动回退到 CPU（pywhispercpp）。

接线点:
  J38: 替代 pywhispercpp 的 GPU 路径，保持 WhisperASR 接口兼容

后端:
  - 首选: whisper-server Vulkan（RX 6800 XT 实测 ~8.65x 实时, large-v3）
  - 降级: pywhispercpp CPU（~0.2x 实时）

Dependencies:
  - whisper-server.exe + ggml-vulkan.dll（预编译，位于 vulkan-bin 目录）
  - ggml-large-v3.bin（模型文件）
  - numpy（音频处理）
"""

import io
import os
import json
import time
import struct
import atexit
import logging
import subprocess
import threading
import urllib.request
import urllib.error
import numpy as np
from typing import Optional, List

logger = logging.getLogger("vulkan_backend")

# ── 路径常量 ──────────────────────────────────────────────────────
# 自动检测项目根目录（2026-08-20 增强：兼容成品内嵌 models/ 布局）
# 优先从本文件位置反推：
#   成品布局: <成品根>/实现/models/whisper-large-v3/vulkan-bin/  → _AI_ROOT = <成品根>/实现
#   运行时布局: <root>/models/whisper-large-v3/vulkan-bin/       → _AI_ROOT = <root>
_here = os.path.dirname(os.path.abspath(__file__))
_AI_ROOT = None
for _candidate_root in (
        _here,  # 成品: <root>/实现/vulkan_backend.py 同目录有 models/
        os.path.dirname(_here),  # 成品备选: <root>/实现/../models（若 models 在实现同级）
        os.path.dirname(os.path.dirname(_here))):  # 运行时: <root>/核心模块/vulkan_backend.py → <root>
    if _candidate_root and os.path.exists(
            os.path.join(_candidate_root, 'models', 'whisper-large-v3', 'vulkan-bin')):
        _AI_ROOT = _candidate_root
        break
if _AI_ROOT is None:
    for candidate in ['C:\\AI\\通用智能', r'C:\AI\通用智能']:
        if os.path.exists(os.path.join(candidate, '核心模块')):
            _AI_ROOT = candidate
            break
if _AI_ROOT is None:
    _AI_ROOT = os.path.dirname(os.path.dirname(_here))

VULKAN_BIN_DIR = os.path.join(
    _AI_ROOT, 'models', 'whisper-large-v3', 'vulkan-bin'
)

# large-v3 模型文件搜索路径
_MODEL_CANDIDATES = [
    os.path.join(os.environ.get('LOCALAPPDATA',
                 os.path.expanduser(r'~\\AppData\\Local')),
                 'pywhispercpp', 'pywhispercpp', 'models',
                 'ggml-large-v3.bin'),
    os.path.join(_AI_ROOT, 'models', 'whisper-large-v3',
                 'ggml-large-v3.bin'),
    os.path.join(os.path.expanduser('~'), '.cache', 'whisper',
                 'ggml-large-v3.bin'),
]


# ── 全局子进程注册表（用于 atexit 清理） ──────────────────────────
_running_backends: List['VulkanBackend'] = []
_lock_registry = threading.Lock()


def _cleanup_all():
    """终止所有运行中的 Vulkan 后端（atexit 回调）"""
    with _lock_registry:
        for bk in _running_backends:
            try:
                bk.stop()
            except Exception:
                pass
        _running_backends.clear()


atexit.register(_cleanup_all)


# ── 段对象（兼容 pywhispercpp 的 segment 接口） ──────────────────
class Segment:
    """与 pywhispercpp 段对象兼容的包装"""
    __slots__ = ('text', 't0', 't1')

    def __init__(self, text: str, t0: float = 0.0, t1: float = 0.0):
        self.text = text
        self.t0 = t0   # 10ms 单位（whisper.cpp 约定）
        self.t1 = t1


# ── VulkanBackend（whisper-server 子进程管理器 + HTTP 客户端） ──
class VulkanBackend:
    """
    管理 whisper-server.exe 子进程并通过 HTTP API 转录音频。

    Usage:
        backend = VulkanBackend()
        backend.start()
        segments = backend.transcribe(audio_np)
        text = backend.transcribe_text(audio_np)
        backend.stop()
    """

    def __init__(self, model_path: Optional[str] = None,
                 host: str = '127.0.0.1',
                 port: int = 0,          # 0 = 自动选择
                 n_threads: int = 4,
                 gpu_device: int = 0):
        self.model_path = model_path or self._find_model()
        self.host = host
        self.port = port if port != 0 else self._find_free_port()
        self.n_threads = n_threads
        self.gpu_device = gpu_device

        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._running = False

    # ── 模型文件发现 ────────────────────────────────────────────
    @staticmethod
    def _find_model() -> str:
        """依次检查已知位置的模型文件"""
        for p in _MODEL_CANDIDATES:
            if os.path.exists(p):
                logger.info(f"发现模型: {p}")
                return p
        logger.warning("未找到 large-v3 模型文件，使用默认路径")
        return _MODEL_CANDIDATES[0]

    @staticmethod
    def _find_free_port() -> int:
        """找一个空闲端口"""
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('127.0.0.1', 0))
            return s.getsockname()[1]

    # ── 子进程生命周期 ──────────────────────────────────────────
    def start(self, timeout_ms: int = 60000) -> bool:
        """
        启动 whisper-server 子进程。

        Args:
            timeout_ms: 等待服务器就绪的超时（毫秒）

        Returns:
            True 表示启动成功
        """
        with self._lock:
            if self._running:
                return True

            server_exe = os.path.join(VULKAN_BIN_DIR, 'whisper-server.exe')
            if not os.path.exists(server_exe):
                logger.error(f"whisper-server.exe 未找到: {server_exe}")
                return False

            if not os.path.exists(self.model_path):
                logger.error(f"模型文件未找到: {self.model_path}")
                return False

            cmd = [
                server_exe,
                '--model', self.model_path,
                '--host', self.host,
                '--port', str(self.port),
                '--threads', str(self.n_threads),
                '--device', str(self.gpu_device),
            ]

            logger.info(f"启动 whisper-server: {' '.join(cmd)}")
            logger.info(f"工作目录: {VULKAN_BIN_DIR}")

            try:
                self._process = subprocess.Popen(
                    cmd,
                    cwd=VULKAN_BIN_DIR,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except FileNotFoundError as e:
                logger.error(f"无法启动 whisper-server: {e}")
                return False

            self._running = True

        # 注册到全局清理列表
        with _lock_registry:
            if self not in _running_backends:
                _running_backends.append(self)

        # 等待服务器就绪
        deadline = time.time() + timeout_ms / 1000
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                    f'http://{self.host}:{self.port}/',
                    timeout=2
                ) as resp:
                    if resp.status == 200:
                        logger.info(f"whisper-server 就绪 (端口 {self.port})")
                        return True
            except Exception:
                pass
            time.sleep(0.5)

        # 超时
        logger.error("whisper-server 启动超时")
        if self._process:
            try:
                stdout, stderr = self._process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                stdout, stderr = self._process.communicate(timeout=3)
            if stdout:
                logger.info(f"子进程 stdout: {stdout.decode('utf-8', errors='replace')[:500]}")
            if stderr:
                logger.info(f"子进程 stderr: {stderr.decode('utf-8', errors='replace')[:500]}")
            self._process = None
        self._running = False
        return False

    def stop(self):
        """停止 whisper-server 子进程"""
        with self._lock:
            if self._process:
                logger.info("停止 whisper-server")
                self._process.terminate()
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    try:
                        self._process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass
                self._process = None
            self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    # ── 音频转 WAV ──────────────────────────────────────────────
    @staticmethod
    def _numpy_to_wav(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
        """
        将 numpy float32 音频（[-1, 1]）编码为 WAV 字节。

        Args:
            audio: 形状 (N,) float32，值范围 [-1, 1]
            sample_rate: 采样率

        Returns:
            WAV 文件字节（16-bit PCM）
        """
        audio = np.clip(audio, -1.0, 1.0)
        pcm = (audio * 32767).astype(np.int16)

        buf = io.BytesIO()
        n_samples = len(pcm)
        n_bytes = n_samples * 2
        data_rate = sample_rate * 2

        # RIFF 头
        buf.write(b'RIFF')
        buf.write(struct.pack('<I', 36 + n_bytes))
        buf.write(b'WAVE')

        # fmt 块
        buf.write(b'fmt ')
        buf.write(struct.pack('<I', 16))
        buf.write(struct.pack('<H', 1))    # PCM
        buf.write(struct.pack('<H', 1))    # mono
        buf.write(struct.pack('<I', sample_rate))
        buf.write(struct.pack('<I', data_rate))
        buf.write(struct.pack('<H', 2))    # block align
        buf.write(struct.pack('<H', 16))   # bits per sample

        # data 块
        buf.write(b'data')
        buf.write(struct.pack('<I', n_bytes))
        buf.write(pcm.tobytes())

        return buf.getvalue()

    # ── HTTP 转录 ───────────────────────────────────────────────
    def transcribe(self, audio: np.ndarray,
                   response_format: str = 'json',
                   temperature: float = 0.0,
                   temperature_inc: float = 0.2,
                   no_speech_thold: float = 0.6) -> List[Segment]:
        """
        转录一段音频。

        Args:
            audio: 形状 (N,) float32，16kHz
            response_format: json / verbose_json / text / srt / vtt
            temperature: 采样温度
            temperature_inc: 温度增量
            no_speech_thold: 无语音阈值

        Returns:
            Segment 列表（兼容 pywhispercpp 接口）
        """
        if not self._running or self._process is None:
            raise RuntimeError("Vulkan 后端未启动，请先调用 start()")

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        wav_data = self._numpy_to_wav(audio)

        # 构造 multipart/form-data 请求
        boundary = b'----WebKitFormBoundary' + os.urandom(16).hex().encode('ascii')

        body = bytearray()
        # file 字段
        body.extend(b'--' + boundary + b'\r\n')
        body.extend(b'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n')
        body.extend(b'Content-Type: audio/wav\r\n\r\n')
        body.extend(wav_data)
        body.extend(b'\r\n')
        # temperature
        body.extend(b'--' + boundary + b'\r\n')
        body.extend(b'Content-Disposition: form-data; name="temperature"\r\n\r\n')
        body.extend(f'{temperature}'.encode())
        body.extend(b'\r\n')
        # temperature_inc
        body.extend(b'--' + boundary + b'\r\n')
        body.extend(b'Content-Disposition: form-data; name="temperature_inc"\r\n\r\n')
        body.extend(f'{temperature_inc}'.encode())
        body.extend(b'\r\n')
        # no_speech_thold
        body.extend(b'--' + boundary + b'\r\n')
        body.extend(b'Content-Disposition: form-data; name="no_speech_thold"\r\n\r\n')
        body.extend(f'{no_speech_thold}'.encode())
        body.extend(b'\r\n')
        # response_format
        body.extend(b'--' + boundary + b'\r\n')
        body.extend(b'Content-Disposition: form-data; name="response_format"\r\n\r\n')
        body.extend(response_format.encode())
        body.extend(b'\r\n')
        body.extend(b'--' + boundary + b'--\r\n')

        url = f'http://{self.host}:{self.port}/inference'
        req = urllib.request.Request(
            url,
            data=bytes(body),
            headers={
                'Content-Type': f'multipart/form-data; boundary={boundary.decode()}',
            },
            method='POST'
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                result_bytes = resp.read()
        except Exception as e:
            logger.error(f"转录 HTTP 请求失败: {e}")
            raise

        return self._parse_response(result_bytes, response_format)

    def transcribe_text(self, audio: np.ndarray,
                        temperature: float = 0.0) -> str:
        """转录并返回纯文本"""
        segments = self.transcribe(
            audio,
            response_format='text',
            temperature=temperature,
        )
        if isinstance(segments, list):
            return ' '.join(s.text for s in segments)
        return str(segments).strip()

    # ── 响应解析 ────────────────────────────────────────────────
    def _parse_response(self, data: bytes,
                        fmt: str) -> List[Segment]:
        """解析 whisper-server 的转录响应"""
        text = data.decode('utf-8', errors='replace').strip()

        if fmt == 'text':
            return [Segment(text=text, t0=0, t1=0)]

        if fmt in ('json', 'verbose_json'):
            try:
                result = json.loads(text)
            except json.JSONDecodeError:
                logger.warning(f"JSON 解析失败，退回纯文本: {text[:100]}")
                return [Segment(text=text, t0=0, t1=0)]

            segments = []
            if isinstance(result, dict):
                seg_list = result.get('segments', [])
                for s in seg_list:
                    segments.append(Segment(
                        text=s.get('text', ''),
                        t0=int(s.get('start', 0) * 100),
                        t1=int(s.get('end', 0) * 100),
                    ))
                # 如果 segments 为空但有 text 字段
                if not segments and result.get('text'):
                    segments.append(Segment(
                        text=result['text'], t0=0, t1=0
                    ))
            elif isinstance(result, list):
                for s in result:
                    segments.append(Segment(
                        text=s.get('text', ''),
                        t0=int(s.get('start', 0) * 100),
                        t1=int(s.get('end', 0) * 100),
                    ))
            return segments

        # srt / vtt — 退回纯文本
        return [Segment(text=text, t0=0, t1=0)]


# ── 便捷函数 ──────────────────────────────────────────────────────
def create_vulkan_backend(model_path: Optional[str] = None,
                          port: int = 0,
                          gpu_device: int = 0) -> Optional[VulkanBackend]:
    """创建并启动 Vulkan 后端，失败时返回 None"""
    backend = VulkanBackend(
        model_path=model_path,
        port=port,
        gpu_device=gpu_device,
    )
    if not backend.start():
        logger.warning("Vulkan 后端启动失败，返回 None")
        return None
    return backend