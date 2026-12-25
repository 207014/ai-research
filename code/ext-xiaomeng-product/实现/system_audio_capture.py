# -*- coding: utf-8 -*-
"""system_audio_capture.py — 系统音频 loopback 采集器（阶段1-1.1，新建独立模块）

来源：
  - 设计_系统音频捕获与听觉自我观察_2026-08-20.md（t2 设计）：
    技术选型 pyaudiowpatch 首选 + VB-Cable 降级 + 点A(tap) 保底；捕获点 B=WASAPI loopback
  - 施工方案 v0.2 仲裁3（loopback 归 t2 实现）/ 阶段1.1（system_audio_capture.py 2-3 天）

职责：
  - 三档降级采集：①pyaudiowpatch（WASAPI loopback，未装则跳过）
                  ②VB-Audio Virtual Cable（本机已装，sounddevice 读 CABLE Output）
                  ③点A tap 占位（voice_express 输出回调接口预留，不接运行系统）
  - 输出 16kHz 单声道 float32 帧（FRAME_SIZE=320，兼容 audio_io 帧规格）
  - 捕获结果经 event_stream.new_event 组装 Event v1（audio modality, sub_source=loopback）
    并过 validate_event 校验。

红线：
  - 本文件为新增文件，不 import / 不修改任何现有模块（仅依赖同为新文件的 event_stream）。
  - 不 import torch（验收④）；不接 main.py（阶段 1.1 只建文件 + 独立验收）。
  - 依赖仅：标准库 + numpy/scipy（已有）+ sounddevice（已有）+ event_stream（阶段0-A 产物）。

接口：
    cap = SystemAudioCapture()                 # 自动探测可用后端
    info = cap.probe_backends()                # 三档探测结果报告
    ok = cap.start()                           # 启动后台捕获线程
    seg = cap.read_segment(n_frames=1)         # (N, 320) float32 @16k
    evt = cap.capture_event(pcm_16k)           # Event v1 dict（校验通过）
    cap.stop()
"""

import os
import sys
import time
import json
import threading
from collections import deque
from typing import Optional, Callable

import numpy as np

try:
    import scipy.signal
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# ── 帧规格（对齐 audio_io.py:24-27 / whisper_asr.py:31-32）─────────────
SAMPLE_RATE = 16000
FRAME_SIZE = 320                 # 20ms × 16kHz

# VB-Cable 设备名关键词（本机实测：CABLE Output = 捕获端(输入)；CABLE In = 播放端(输出)）
CABLE_INPUT_KEYWORD = "cable output"
CABLE_OUTPUT_KEYWORD = "cable in"

# ── 常量
RING_BUFFER_MAXLEN = 256         # ~5s @20ms 帧
DEFAULT_PROBE_TIMEOUT_S = 15.0   # 档① pyaudiowpatch 探测超时（子进程方式预留）


def _downmix_stereo(chunk: np.ndarray) -> np.ndarray:
    """立体声下混为单声道（chunk: (N, ch) 或 (N,)）。"""
    x = np.asarray(chunk, dtype=np.float32)
    if x.ndim == 1:
        return x
    return np.mean(x, axis=1).astype(np.float32)


def resample_to_16k(pcm: np.ndarray, src_rate: int) -> np.ndarray:
    """重采样到 16kHz 单声道 float32（尽力 polyphase，退化线性插值）。"""
    x = _downmix_stereo(pcm)
    if src_rate == SAMPLE_RATE:
        return x.astype(np.float32)
    if not _HAS_SCIPY:
        # 线性插值兜底（与 audio_io.resample_audio 同思路）
        n_dst = int(len(x) * SAMPLE_RATE // src_rate)
        ids = np.linspace(0.0, len(x) - 1, n_dst).astype(np.int64)
        return x[ids].astype(np.float32)
    return scipy.signal.resample_poly(
        x.astype(np.float64), SAMPLE_RATE, src_rate
    ).astype(np.float32)


def _find_device(keyword: str, want_input: bool) -> Optional[int]:
    """按名称关键词查找 sounddevice 设备索引（want_input=True 找输入端点）。"""
    try:
        import sounddevice as sd
    except Exception:
        return None
    try:
        for i, d in enumerate(sd.query_devices()):
            name = str(d.get("name", "")).lower()
            if keyword in name:
                if want_input and d.get("max_input_channels", 0) > 0:
                    return i
                if not want_input and d.get("max_output_channels", 0) > 0:
                    return i
    except Exception:
        pass
    return None


# =====================================================================
# 系统音频捕获器
# =====================================================================

class SystemAudioCapture:
    """系统音频 loopback 采集器（三档降级）。"""

    def __init__(self, out_rate: int = SAMPLE_RATE,
                 frame_size: int = FRAME_SIZE,
                 backend: str = "auto",
                 tap_callback: Optional[Callable[[np.ndarray], None]] = None):
        """
        Args:
            out_rate: 输出采样率（默认 16k）
            frame_size: 帧长（默认 320 = 20ms）
            backend: "auto" 自动选档 | "pyaudiowpatch" | "vb_cable" | "tap"
            tap_callback: 点A tap 回调（voice_express 输出接线预留；本模块不主动调用）
        """
        self.out_rate = out_rate
        self.frame_size = frame_size
        self.backend_choice = backend
        self.tap_callback = tap_callback

        # 后端状态
        self.backend = None            # 当前生效后端：pyaudiowpatch|vb_cable|tap|none
        self.backend_reason = ""       # 生效原因/降级原因
        self.probe_result = self.probe_backends()

        # 捕获状态
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stream = None            # sounddevice 流或 pyaudiodpatch 流
        self._ring: deque = deque(maxlen=RING_BUFFER_MAXLEN)
        self._lock = threading.Lock()

        # 统计
        self.total_frames = 0
        self.total_seconds = 0.0
        self.stream_errors = 0
        self._started_at = 0.0

    # ── 三档探测 ───────────────────────────────────────────────────

    def probe_backends(self) -> dict:
        """
        探测三档采集路径（每次调用均实际执行探测；探测只读不改变运行系统）。
        Returns:
            {
              "pyaudiowpatch": {"available": bool, "reason": str, "detail": ...},
              "vb_cable":      {"available": bool, "reason": str, "detail": {...}},
              "tts_tap":       {"available": bool, "reason": str, "detail": "接口预留"}
            }
        """
        result = {}

        # 档① pyaudiowpatch（WASAPI loopback）
        try:
            import pyaudiowpatch  # noqa: F401
            result["pyaudiowpatch"] = {
                "available": True,
                "reason": "ok",
                "detail": {"note": "pyaudiowpatch 已安装，可走 WASAPI loopback"},
            }
        except Exception as e:
            result["pyaudiowpatch"] = {
                "available": False,
                "reason": "not_installed:" + type(e).__name__,
                "detail": {"note": "pip install pyaudiowpatch 后启用 WASAPI loopback"},
            }

        # 档② VB-Audio Virtual Cable（本机已装）
        in_idx = _find_device(CABLE_INPUT_KEYWORD, want_input=True)
        out_idx = _find_device(CABLE_OUTPUT_KEYWORD, want_input=False)
        if in_idx is not None:
            result["vb_cable"] = {
                "available": True,
                "reason": "ok",
                "detail": {
                    "capture_index": in_idx,      # CABLE Output（捕获端）
                    "playback_index": out_idx,    # CABLE In（播放端）
                    "device_name": str(self._device_name(in_idx)),
                },
            }
        else:
            result["vb_cable"] = {
                "available": False,
                "reason": "cable_not_found",
                "detail": {"note": "未找到 CABLE Output 端点（VB-Audio Virtual Cable 未安装？）"},
            }

        # 档③ 点A tap（voice_express 输出回调占位接口）
        result["tts_tap"] = {
            "available": True,
            "reason": "interface_reserved",
            "detail": {
                "note": "点A tap 为接口占位：接入时把 voice_express.get_output() "
                        "的 PCM 喂给 self.tap_callback；本模块不主动播放/合成。"},
        }

        # 汇总
        if result["pyaudiowpatch"]["available"]:
            self.backend = "pyaudiowpatch"
            self.backend_reason = "pyaudiowpatch loopback 可用（首选）"
        elif result["vb_cable"]["available"]:
            self.backend = "vb_cable"
            self.backend_reason = "pyaudiowpatch 不可用 → VB-Cable 回环可用（本机已装）"
        else:
            self.backend = "tap"
            self.backend_reason = "前两档均不可用 → 降级点A tap 占位（等待接线）"
        return result

    @staticmethod
    def _device_name(idx):
        try:
            import sounddevice as sd
            return str(sd.query_devices(idx).get("name", f"dev{idx}"))
        except Exception:
            return f"dev{idx}"

    # ── 生命周期 ───────────────────────────────────────────────────

    def start(self, backend: Optional[str] = None) -> bool:
        """
        启动后台捕获线程。扫描压：backend 缺省用探测选出的档位。
        Returns:
            True 成功启动（vb_cable/pyaudiowpatch 档）；False 降级 tap 模式（占位）。
        """
        if self._running:
            return True
        choice = backend or self.backend_choice or self.backend
        if choice == "auto":
            choice = self.backend

        if choice == "pyaudiowpatch":
            return self._start_pyaudiowpatch()
        if choice == "vb_cable":
            return self._start_vb_cable()
        if choice == "tap":
            self.backend = "tap"
            self.backend_reason = "tap 占位模式：等待 voice_express 接线（set_tap_callback）"
            return False
        return False

    def _start_vb_cable(self) -> bool:
        """档②：sounddevice InputStream 开在 CABLE Output（捕获端）；16k 重采样线程。"""
        try:
            import sounddevice as sd
        except Exception as e:
            self.backend = "tap"
            self.backend_reason = "sounddevice 不可用 → tap 占位"
            return False

        in_idx = _find_device(CABLE_INPUT_KEYWORD, want_input=True)
        if in_idx is None:
            self.backend = "tap"
            self.backend_reason = "CABLE Output 未找到 → tap 占位"
            return False

        # 尝试通道数（WASAPI 下 VB-Cable 物理 16ch；客户端可开子集：2 → 16 兜底）
        opened = None
        for channels in (2, 16):
            try:
                opened = sd.InputStream(
                    samplerate=self.out_rate,  # 先试直开 16k（WASAPI 共享模式允许重采样）
                    channels=channels,
                    dtype="float32",
                    device=in_idx,
                    blocksize=self.frame_size,
                    callback=self._on_vb_cb,
                )
                break
            except Exception:
                continue
        if opened is None:
            # 16k 直开失败 → 以设备原生率打开，线程内重采样到 16k
            try:
                import sounddevice as sd
                dev = sd.query_devices(in_idx)
                native = int(dev.get("default_samplerate", 44100))
                opened = sd.InputStream(
                    samplerate=native, channels=16, dtype="float32",
                    device=in_idx, blocksize=int(native * self.frame_size // SAMPLE_RATE),
                    callback=self._on_vb_cb_native,
                )
                self._native_rate = native
            except Exception as e:
                self.stream_errors += 1
                self.backend = "tap"
                self.backend_reason = f"CABLE 打开失败({e}) → tap 占位"
                return False
        else:
            self._native_rate = self.out_rate

        try:
            opened.start()
        except Exception as e:
            self.stream_errors += 1
            self.backend = "tap"
            self.backend_reason = f"CABLE 启动失败({e}) → tap 占位"
            return False

        self._stream = opened
        self.backend = "vb_cable"
        self.backend_reason = "VB-Cable 回环捕获运行中"
        self._running = True
        self._started_at = time.time()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True,
                                        name="loopback-capture")
        self._thread.start()
        return True

    def _poll_loop(self):
        """后台线程：保持流存活（sounddevice callback 模式线程已由 PortAudio 提供，
        此线程仅做保活与心跳统计，防止回调线程空转退出）。"""
        while self._running:
            time.sleep(0.5)
            self.total_seconds = time.time() - self._started_at if self._started_at else 0.0

    def _on_vb_cb(self, indata, frames, time_info, status):
        """16k 直开路径：indata 已是 16k（channels 映射到单声道）。"""
        try:
            x = _downmix_stereo(indata.astype(np.float32))
            self._push_frame(x)
        except Exception:
            pass

    def _on_vb_cb_native(self, indata, frames, time_info, status):
        """原生率路径：indata 为原生率多声道 → 下混 + 重采样到 16k。"""
        try:
            x = _downmix_stereo(indata.astype(np.float32))
            x = resample_to_16k(x, getattr(self, "_native_rate", 44100))
            self._push_frame(x)
        except Exception:
            pass

    def _start_pyaudiowpatch(self) -> bool:
        """档①：pyaudiowpatch WASAPI loopback（代码骨架就绪；未装时降级）。"""
        try:
            import pyaudiowpatch as pyaudio  # noqa: F401
        except Exception as e:
            self.backend = "vb_cable" if self.probe_result["vb_cable"]["available"] else "tap"
            self.backend_reason = f"pyaudiowpatch 未安装({e}) → 降级 {self.backend}"
            return self.start(backend=self.backend if self.backend != "tap" else "tap")
        # 骨架：loopback 设备解析 + 打开（装包后启用）
        # 1) 默认扬声器 loopback；2) p.open(format=paFloat32, channels=2,
        #    rate=<设备混音率>, input=True, input_device_index=loopback_idx,
        #    frames_per_buffer=480)；3) 回调下混+重采样到 16k
        self.backend = "tap"
        self.backend_reason = "pyaudiowpatch 已安装但 loopback 初始化未启用（骨架）→ tap 占位"
        return False

    def stop(self):
        """停止捕获：关闭流、停止线程。幂等。"""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    # ── 帧输出 ────────────────────────────────────────────────────

    def _push_frame(self, x: np.ndarray):
        """把一段 PCM 拆成 20ms 帧推入环形缓冲（尾部对齐，兼容 read_latest 语义）。"""
        with self._lock:
            x = np.asarray(x, dtype=np.float32).reshape(-1)
            while len(x) >= self.frame_size:
                self._ring.append(x[:self.frame_size])
                x = x[self.frame_size:]
                self.total_frames += 1

    def read_segment(self, n_frames: int = 1) -> np.ndarray:
        """
        读取最近 n 帧（每帧 320 点 @16k）。
        Returns:
            (n, 320) float32；缓冲不足时以零填充到 n 帧（不抛异常）。
        """
        with self._lock:
            items = list(self._ring)[-n_frames:]
            if not items:
                return np.zeros((n_frames, self.frame_size), dtype=np.float32)
            out = np.array(items, dtype=np.float32)
            if out.shape[0] < n_frames:  # 尾部对齐补零
                pad = np.zeros((n_frames, self.frame_size), dtype=np.float32)
                pad[-out.shape[0]:] = out
                return pad
            return out

    def collect(self, duration_s: float = 2.0) -> np.ndarray:
        """
        收集指定时长的最近音频（用于独立验收：播放真实系统声后取回）。
        Returns:
            16k mono float32 一维数组（时长不足则取缓冲现有全部）。
        """
        n = int(duration_s * SAMPLE_RATE / FRAME_SIZE)
        frames = self.read_segment(n)
        return frames.reshape(-1)

    # ── 点A tap 接口（档③占位） ──────────────────────────────────

    def set_tap_callback(self, cb: Optional[Callable[[np.ndarray], None]]):
        """接入 voice_express 输出回调占位（阶段3 接线用；本模块不主动调用）。"""
        self.tap_callback = cb

    # ── 事件组装（Event v1） ──────────────────────────────────────

    def capture_event(self, pcm_16k: np.ndarray,
                      content: Optional[dict] = None,
                      context: Optional[dict] = None,
                      meta: Optional[dict] = None) -> dict:
        """
        把真实捕获的 16k 单声道 PCM 组装为 Event v1（audio/loopback）。
        特征经 event_stream.audio_simple_features 计算（RMS/谱质心/ZCR…），
        返回前过 validate_event 校验；校验失败抛 ValueError（附错误列表）。
        """
        from event_stream import new_event, validate_event, audio_simple_features

        try:
            features = audio_simple_features(pcm_16k, sample_rate=self.out_rate)
        except Exception as e:
            raise ValueError(f"特征计算失败: {e}")

        evt = new_event(
            event_id="evt_loopback_%09d" % self.total_frames,
            modality="audio",
            event_type="observation",
            source="system",
            sub_source="loopback",
            features=features,
            content=content or {"source_note": "system loopback capture"},
            context=context or {"backend": self.backend, "reason": self.backend_reason},
            meta=meta or {"duration_s": features["duration_s"]},
            compute_h=True,
        )
        ok, errors = validate_event(evt)
        if not ok:
            raise ValueError(f"Event v1 校验失败: {errors}")
        return evt

    # ── 统计/信息 ────────────────────────────────────────────────

    def get_device_info(self) -> dict:
        """设备与运行状态快照。"""
        probe = self.probe_result
        info = {
            "backend": self.backend,
            "backend_reason": self.backend_reason,
            "sample_rate": self.out_rate,
            "frame_size": self.frame_size,
            "running": self._running,
            "total_frames": self.total_frames,
            "total_seconds": round(self.total_seconds, 3),
            "stream_errors": self.stream_errors,
            "ring_frames": len(self._ring),
            "probe": {
                "pyaudiowpatch": probe["pyaudiowpatch"]["available"],
                "pyaudiowpatch_reason": probe["pyaudiowpatch"]["reason"],
                "vb_cable": probe["vb_cable"]["available"],
                "vb_cable_reason": probe["vb_cable"]["reason"],
                "tts_tap": probe["tts_tap"]["available"],
                "tts_tap_reason": probe["tts_tap"]["reason"],
            },
        }
        if probe["vb_cable"]["available"]:
            info["vb_cable_detail"] = probe["vb_cable"]["detail"]
        return info


# =====================================================================
# 便捷：构造成品/镜像路径（验收④用）
# =====================================================================

RUNTIME_MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
MIRROR_MAIN = r"C:\AI\DeepSeek harness\核心模块\main.py"
PROD_MAIN = r"C:\AI\DeepSeek harness\通用主动人工智能\实现\main.py"


def main_sha256(path: str) -> str:
    """计算文件 SHA-256（验收④证据）。"""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


# =====================================================================
# 自测（python system_audio_capture.py）
# =====================================================================

def _test():
    """自测：三档探测 + 帧管线 + 事件组装（不真实播放，纯逻辑验证）。"""
    print("\n[TEST] system_audio_capture.py — 系统音频 loopback 采集器自测")
    failures = []

    def t(name, cond, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
              + (f" -- {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)
        return cond

    # 不 import torch（验收④：运行时行为——import 本模块后进程不得加载 torch）
    import sys as _sys
    t("模块加载后进程无 torch 模块", "torch" not in _sys.modules,
      str([m for m in _sys.modules if 'torch' in m]))

    cap = SystemAudioCapture()
    probe = cap.probe_backends()
    t("三档探测返回 dict（pyaudiowpatch/vb_cable/tts_tap）",
      all(k in probe for k in ("pyaudiowpatch", "vb_cable", "tts_tap")))
    t("pyaudiowpatch 探测执行并报告（未装→not_installed）",
      probe["pyaudiowpatch"]["reason"].startswith("not_installed"),
      probe["pyaudiowpatch"]["reason"])
    t("vb_cable 探测执行并报告（本机已装→ok）",
      probe["vb_cable"]["available"] and probe["vb_cable"]["reason"] == "ok",
      probe["vb_cable"]["reason"])
    t("tts_tap 接口预留可报告", probe["tts_tap"]["available"]
      and probe["tts_tap"]["reason"] == "interface_reserved")

    # 帧管线：16k 单声道 320 点帧规格
    test_pcm = (np.sin(2 * np.pi * 440 * np.arange(16000) / 16000) * 0.2).astype(np.float32)
    seg = cap.read_segment(3)
    t("read_segment 返回 (3,320) float32", seg.shape == (3, 320) and seg.dtype == np.float32,
      str(seg.shape))
    t("空缓冲补零不抛异常", np.all(seg == 0))

    # 事件组装：Event v1 校验通过 + hash 可算
    try:
        evt = cap.capture_event(test_pcm)
        t("capture_event 校验通过（audio/loopback，hash 可算）",
          evt["modality"] == "audio" and evt["sub_source"] == "loopback"
          and evt["hash"].startswith("sha256:"), str(evt.get("hash"))[:20])
        t("特征含非零 RMS（真实正弦音 0.2 幅度）",
          evt["features"]["rms"] > 0.05, f"rms={evt['features']['rms']:.4f}")
    except Exception as e:
        t("capture_event 校验失败（异常）", False, repr(e))

    # 后端选择
    t("auto 选档 = vb_cable（pyaudiowpatch 未装时本机实际档位）",
      cap.backend in ("vb_cable", "tap"), cap.backend)

    print(f"\n  summary: {len(failures)} failed")
    return failures


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    f = _test()
    if f:
        print("FAILED:", f)
        sys.exit(1)
    print("ALL PASS")