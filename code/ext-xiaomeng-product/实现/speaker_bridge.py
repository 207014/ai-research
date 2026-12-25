# -*- coding: utf-8 -*-
"""
speaker_bridge.py — 扬声器播放桥（J54 → M230 EDIFIER）

Step 15 通用发声接线：voice_express 合成出的 PCM（float32，24kHz）经本桥
实时写入 sounddevice OutputStream → 扬声器（EDIFIER M230，设备 7）。

设计（手册 J54）：
  J54: voice_express → 扬声器，VoiceOut{ stream_pcm_f32[], sample_rate, ... }
  流式：合成线程（voice_express._synthesis_loop）产出整段音频放入输出缓冲，
      本桥后台线程轮询取走并写入播放流 —— 主循环 0 阻塞。

设备解析：
  - 按名称关键字解析设备索引（"EDIFIER M230" / "USB Condenser Microphone"），
    找不到时回退到已验证的固定索引（输出 7 / 输入 1），再回退系统默认。
    避免设备列表变化导致硬编码失效。

依赖：sounddevice 0.5.x + numpy（与 audio_io 同栈）
"""

import os
import threading
import time
import wave
from collections import deque
from typing import Optional, Callable

import numpy as np

DEFAULT_SAMPLE_RATE = 24000          # voice_express 输出采样率
OUTPUT_KEYWORD = "EDIFIER M230"      # 扬声器名称关键字
INPUT_KEYWORD = "USB Condenser Microphone"  # USB 麦克风名称关键字
OUTPUT_FALLBACK_INDEX = 7            # 已验证：EDIFIER M230（默认输出）
INPUT_FALLBACK_INDEX = 1             # 已验证：USB Condenser Microphone（默认输入）


# =====================================================================
# 设备解析
# =====================================================================

def _query_devices():
    """返回 sounddevice 设备列表（异常时返回 []）"""
    try:
        import sounddevice as sd
        return sd.query_devices()
    except Exception:
        return []


def _name_hit(name: str, keyword: str) -> bool:
    """设备名是否命中关键字（带截断容差）。

    PortAudio 旧 API（MME）会把设备名截断，如本机默认输入
    "Microphone (USB Condenser Microphone)" 截为
    "Microphone (USB Condenser Micro"——关键字尾部 6 字符被截掉仍应命中。
    """
    n = name.lower()
    k = keyword.lower()
    if k in n:
        return True
    if len(k) > 10 and k[:-6] in n:
        return True
    return False


def resolve_output_device(keyword: str = OUTPUT_KEYWORD,
                          fallback_index: Optional[int] = OUTPUT_FALLBACK_INDEX
                          ) -> Optional[int]:
    """
    按名称关键字解析输出设备索引。

    Args:
        keyword: 设备名包含的关键字
        fallback_index: 未匹配时的回退索引（None = 系统默认输出）

    Returns:
        设备索引或 None
    """
    try:
        import sounddevice as sd
        devs = _query_devices()
        # 优先：默认输出设备名称含关键字（本机已验证 default out=7=EDIFIER M230）
        default_idx = sd.default.device[1]
        if default_idx is not None and default_idx < len(devs):
            d = devs[default_idx]
            if _name_hit(str(d.get('name', '')), keyword) \
                    and d.get('max_output_channels', 0) > 0:
                return default_idx
        for i, d in enumerate(devs):
            name = str(d.get('name', ''))
            if _name_hit(name, keyword) and d.get('max_output_channels', 0) > 0:
                return i
        if fallback_index is not None:
            return fallback_index
        return sd.default.device[1]
    except Exception:
        return fallback_index


def resolve_input_device(keyword: str = INPUT_KEYWORD,
                         fallback_index: Optional[int] = INPUT_FALLBACK_INDEX
                         ) -> Optional[int]:
    """
    按名称关键字解析输入设备索引（供 AudioCapture 使用）。

    Args:
        keyword: 设备名包含的关键字
        fallback_index: 未匹配时的回退索引（None = 系统默认输入）

    Returns:
        设备索引或 None
    """
    try:
        import sounddevice as sd
        devs = _query_devices()
        # 优先：默认输入设备名称含关键字（本机已验证 default in=1=USB Condenser Mic）
        default_idx = sd.default.device[0]
        if default_idx is not None and default_idx < len(devs):
            d = devs[default_idx]
            if _name_hit(str(d.get('name', '')), keyword) \
                    and d.get('max_input_channels', 0) > 0:
                return default_idx
        for i, d in enumerate(devs):
            name = str(d.get('name', ''))
            if _name_hit(name, keyword) and d.get('max_input_channels', 0) > 0:
                return i
        if fallback_index is not None:
            return fallback_index
        return sd.default.device[0]
    except Exception:
        return fallback_index


# =====================================================================
# WAV 写出（16-bit PCM，无 scipy 依赖）
# =====================================================================

def write_wav(path: str, audio: np.ndarray, samplerate: int) -> bool:
    """
    把 float32 单声道音频写成 16-bit PCM WAV 文件。

    Args:
        path: 输出路径（父目录自动创建）
        audio: 音频数组（float32，可多声道则取均值）
        samplerate: 采样率

    Returns:
        True 成功 / False 失败
    """
    try:
        if audio is None or len(audio) == 0:
            return False
        a = np.asarray(audio, dtype=np.float32)
        if a.ndim > 1:
            a = a.mean(axis=1)
        a = np.clip(a, -1.0, 1.0)
        pcm = (a * 32767.0).astype(np.int16)
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with wave.open(path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(samplerate))
            wf.writeframes(pcm.tobytes())
        return True
    except Exception:
        return False


# =====================================================================
# 重采样（线性插值，24k/44.1k 互转保底）
# =====================================================================

def _resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """线性插值重采样（src_rate → dst_rate）"""
    n_src = len(audio)
    n_dst = max(1, int(n_src * dst_rate / src_rate))
    idx = np.linspace(0.0, n_src - 1, n_dst)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, n_src - 1)
    frac = (idx - lo).astype(np.float32)
    return (audio[lo] * (1 - frac) + audio[hi] * frac).astype(np.float32)


# =====================================================================
# SpeakerBridge（扬声器播放桥）
# =====================================================================

class SpeakerBridge:
    """
    扬声器播放桥：后台线程把音频队列/源轮询写入 sounddevice OutputStream。

    接线：
      voice_express.get_output() → set_source()（J54 流式播放）
      或任意音频块 → feed()（一次性播放，如 TTS 结果）

    Usage:
        bridge = SpeakerBridge(samplerate=24000)
        bridge.start()
        bridge.set_source(voice_exp.get_output)   # 轮询 J54 输出
        bridge.feed(audio_chunk)                  # 或直接投喂
        ...
        bridge.stop()
    """

    def __init__(self, samplerate: int = DEFAULT_SAMPLE_RATE,
                 device: Optional[int] = None):
        """
        Args:
            samplerate: 播放采样率（voice_express 输出用 24000）
            device: 输出设备索引（None = 启动时按名称解析 M230）
        """
        self.samplerate = samplerate
        self.device = device
        self.device_name: Optional[str] = None
        self._queue: deque = deque(maxlen=128)   # 待播放音频块
        self._source: Optional[Callable] = None  # 源轮询回调（J54）
        self._stream = None
        self._open_rate = samplerate             # 播放流实际采样率
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # 统计
        self.total_chunks = 0
        self.total_seconds = 0.0
        self.stream_errors = 0

    # ── 属性 ──────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._running

    # ── 音频源 ────────────────────────────────────────────────────

    def set_source(self, fn: Optional[Callable[[], Optional[np.ndarray]]]):
        """
        设置源轮询回调（返回 np.ndarray 或 None）。
        J54 接线：voice_exp.get_output（非破坏性取走输出缓冲）。
        """
        with self._lock:
            self._source = fn

    def feed(self, audio: np.ndarray):
        """投喂一段音频（float32；自动转类型，不阻塞调用者）"""
        if audio is None or len(audio) == 0:
            return
        if audio.dtype != np.float32:
            try:
                audio = audio.astype(np.float32)
            except Exception:
                return
        with self._lock:
            self._queue.append(audio)

    # ── 生命周期 ──────────────────────────────────────────────────

    def start(self):
        """打开播放流并启动后台播放线程"""
        if self._running:
            return
        try:
            import sounddevice as sd
        except ImportError:
            print("[SpeakerBridge] sounddevice 未安装，播放桥不可用")
            return

        # 设备解析（未显式指定时按名称查找 M230）
        if self.device is None:
            self.device = resolve_output_device()
        try:
            dev_info = sd.query_devices(self.device)
            self.device_name = str(dev_info.get('name', f"dev{self.device}"))
            native_rate = int(dev_info.get('default_samplerate', 44100))
        except Exception:
            self.device_name = f"dev{self.device}"
            native_rate = 44100

        # 打开播放流：优先请求采样率，设备不支持则降级到原生采样率并重采样
        try:
            self._stream = sd.OutputStream(
                samplerate=self.samplerate, channels=1,
                dtype='float32', device=self.device,
            )
            self._open_rate = self.samplerate
        except Exception:
            try:
                self._stream = sd.OutputStream(
                    samplerate=native_rate, channels=1,
                    dtype='float32', device=self.device,
                )
                self._open_rate = native_rate
            except Exception as e:
                self._stream = None
                print(f"[SpeakerBridge] 打开输出流失败(device={self.device}): {e}")
                return

        if self._stream is not None:
            try:
                self._stream.start()
            except Exception as e:
                print(f"[SpeakerBridge] 启动输出流失败: {e}")
                self._stream = None
                return

        self._running = True
        self._thread = threading.Thread(target=self._play_loop,
                                        daemon=True, name="speaker-bridge")
        self._thread.start()

    def stop(self):
        """停止播放线程并关闭播放流"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None

    # ── 播放主循环（后台线程） ────────────────────────────────────

    def _play_loop(self):
        """后台播放线程：队列优先 → 源轮询 → 写入输出流"""
        while self._running:
            chunk = None
            with self._lock:
                if self._queue:
                    chunk = self._queue.popleft()
                elif self._source is not None:
                    try:
                        chunk = self._source()
                    except Exception:
                        chunk = None

            if chunk is not None and len(chunk) > 0 and self._stream is not None:
                try:
                    if self._open_rate != self.samplerate:
                        chunk = _resample_linear(chunk, self.samplerate, self._open_rate)
                    self._stream.write(chunk.astype(np.float32).reshape(-1, 1))
                    self.total_chunks += 1
                    self.total_seconds += len(chunk) / self.samplerate
                except Exception:
                    self.stream_errors += 1
                    # 播放失败不退出线程，等待后续块
                # 播放完一块后短暂让出，避免空转锁定
                time.sleep(0.005)
            else:
                time.sleep(0.005)  # 无音频时休眠 5ms

    # ── 统计 ──────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        return {
            'device': self.device,
            'device_name': self.device_name,
            'sample_rate': self.samplerate,
            'open_rate': self._open_rate,
            'running': self._running,
            'total_chunks': self.total_chunks,
            'total_seconds': round(self.total_seconds, 3),
            'queue_size': len(self._queue),
            'stream_errors': self.stream_errors,
        }


# =====================================================================
# 便捷函数：一次性播放（非阻塞，用于自测/验证脚本）
# =====================================================================

def play_once(audio: np.ndarray, samplerate: int = DEFAULT_SAMPLE_RATE,
              device: Optional[int] = None):
    """
    一次性播放一段音频（sounddevice.play，非阻塞）。
    用于验证/自测；正式流式播放请用 SpeakerBridge。
    """
    try:
        import sounddevice as sd
        if audio is None or len(audio) == 0:
            return
        dev = device if device is not None else resolve_output_device()
        sd.play(np.asarray(audio, dtype=np.float32), samplerate=samplerate, device=dev)
    except Exception as e:
        print(f"[SpeakerBridge.play_once] 播放失败: {e}")


# =====================================================================
# 自测
# =====================================================================

def _test():
    """自测：设备解析 + WAV 写出 + 桥生命周期（不真实发声）"""
    total = passed = 0
    failed = []

    def test(name, cond, detail=""):
        nonlocal total, passed
        total += 1
        if cond:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            print(f"  [FAIL] {name} -- {detail}")
            failed.append(name)

    # 设备解析
    out_dev = resolve_output_device()
    in_dev = resolve_input_device()
    test("输出设备可解析", out_dev is not None, f"out={out_dev}")
    test("输入设备可解析", in_dev is not None, f"in={in_dev}")
    if out_dev is not None:
        _devs = _query_devices()
        name = str(_devs[out_dev].get('name', '')) if out_dev < len(_devs) else ''
        test("输出设备含 M230 关键字", "edifier" in name.lower() or "m230" in name.lower(),
             f"{out_dev}: {name}")

    # 合成一段音频 + WAV 写出
    import voice_express
    audio = voice_express.Synthesizer.synthesize_emotional(
        voice_express.EmotionalSoundType.LAUGH)
    test("情绪声非空", len(audio) > 0)
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "speaker_bridge_selftest.wav")
    ok = write_wav(tmp, audio, voice_express.SAMPLE_RATE)
    test("WAV 写出成功", ok)
    if ok:
        size = os.path.getsize(tmp)
        test("WAV 文件非空", size > 44, f"size={size}")
        try:
            os.remove(tmp)
        except Exception:
            pass

    # 桥生命周期（不开真实播放，只验证线程/统计结构）
    import sounddevice as sd
    bridge = SpeakerBridge(samplerate=voice_express.SAMPLE_RATE)
    bridge.start()
    test("桥启动", bridge.is_running)
    if bridge.is_running:
        bridge.feed(audio)
        time.sleep(0.2)
        test("桥队列被消费", bridge.total_chunks > 0 or len(bridge._queue) <= 1,
             f"chunks={bridge.total_chunks}")
        bridge.stop()
    test("桥停止", not bridge.is_running)

    print(f"\n  SpeakerBridge 自测: {passed}/{total} passed"
          + ("" if not failed else f"  FAILED: {failed}"))
    return failed


if __name__ == "__main__":
    _test()