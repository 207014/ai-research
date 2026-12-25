"""
tts — 文本转语音（GPT-SoVITS 子进程代理模式）

Step 7 语音栈：将文本合成为语音输出。
规格来源：设计文档 §26.3（角色音色）、§26.4（情绪韵律）
施工手册 §4658：TTS 按需加载 SLA — 主进程启动不 import torch（子进程隔离）

接线点:
  J36: 语言引擎 → TTS 工具（文本，事件驱动）
  J36a: TTS → 扬声器（音频流）

架构变更（2026-08-22）:
  GPTSovitsEngine 改为子进程代理模式：
  - 主进程侧：通过 JSON/stdin-stdout 协议与 tts_worker 子进程通信
  - 子进程内：独立 Python 进程，import torch + gpt_sovits（慢加载不阻塞主进程）
  - 首次合成拉起子进程，后续复用（常驻模式）

角色音色: 希儿（崩坏三，清亮少女声，仅个人/研究用途）
  情感参考库: {平静, 开心, 害羞, 紧张, 坚定, 战斗}
  韵律参数: 语速 ∝ (1 + 0.3·tanh(mood))
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
import numpy as np
from typing import Optional, Callable, List, Dict, Iterator, Tuple
from enum import Enum

# resample_audio 复用 audio_io（安全，顶层无 torch import）
try:
    from audio_io import resample_audio
except ImportError:
    from 核心模块.audio_io import resample_audio

# tts_enhance 顶层仅 import os/numpy（无 torch/scipy），主进程可安全引用其开关函数
try:
    from tts_enhance import enhance_enabled as _tts_enhance_enabled
except Exception:
    def _tts_enhance_enabled():
        return False

# ── 常量 ──────────────────────────────────────────────────────────
# V1 音质增强（TTS_ENHANCE 默认 on）：worker 超分输出 48k → SAMPLE_RATE 联动 48000，
# 播放链路（conversation_handler 活引用本常量作 src_rate）直通 48k，AudioPlayer 自适应设备率。
# TTS_ENHANCE=0 → 24000（现状：worker 32k wav → 此处重采样 24000，行为与旧版完全一致）。
SAMPLE_RATE = 48000 if _tts_enhance_enabled() else 24000
OUTPUT_SAMPLE_RATE = SAMPLE_RATE
FRAME_SIZE = 480              # 20ms @24kHz（TTS 常用输出帧率；48k 增强时帧率语义为播放基准率）

# 情感类型
class Emotion(str, Enum):
    CALM = "calm"              # 平静
    HAPPY = "happy"            # 开心
    SHY = "shy"                # 害羞
    NERVOUS = "nervous"        # 紧张
    DETERMINED = "determined"  # 坚定
    BATTLE = "battle"          # 战斗

# 心境到情感的映射（来自 26.4 节）
MOOD_TO_EMOTION = {
    'very_negative': Emotion.NERVOUS,
    'negative': Emotion.CALM,
    'neutral': Emotion.CALM,
    'positive': Emotion.HAPPY,
    'very_positive': Emotion.DETERMINED,
    'anxious': Emotion.NERVOUS,
    'angry': Emotion.BATTLE,
}

# 心境带阈值（26.4）：数值区间 → 情绪标签
# 验收线：mood=0.8→positive→happy、mood=-0.8→very_negative→nervous、mood=0→neutral→calm
_MOOD_BANDS = [
    (-1.0, -0.6, "very_negative"),
    (-0.6, -0.25, "negative"),
    (-0.25, 0.35, "neutral"),
    (0.35, 0.9, "positive"),
    (0.9, 1.01, "very_positive"),
]


def mood_to_emotion(mood: float = 0.0) -> str:
    """
    心境值(-1~1) → 情感标签（26.4 映射带，经 MOOD_TO_EMOTION 表）。

    Args:
        mood: 心境值 -1~1（越界自动钳制）

    Returns:
        str: 情感标签（nervous/calm/happy/determined…）
    """
    mood = max(-1.0, min(1.0, mood))
    for lo, hi, band in _MOOD_BANDS:
        if lo <= mood < hi:
            return MOOD_TO_EMOTION[band].value
    return MOOD_TO_EMOTION["neutral"].value


def _time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    """时域拉伸（保音高调语速）：rate>1 更快，rate<1 更慢；懒加载 librosa"""
    if abs(rate - 1.0) < 0.02:
        return audio
    import librosa
    return librosa.effects.time_stretch(
        np.asarray(audio, dtype=np.float32), rate=float(rate)
    ).astype(np.float32)


# 韵律系数（来自 26.4）
def prosody_params(mood: float = 0.0, emotion: str = 'calm') -> dict:
    """
    根据心境生成韵律参数。
    
    Args:
        mood: -1~1 的心境值
        emotion: 情感标签
    
    Returns:
        {'rate': float, 'pitch_shift': float, 'reference': str}
    """
    rate = 1.0 + 0.3 * np.tanh(mood)
    emotion_rates = {
        'calm': 0.95, 'happy': 1.15, 'shy': 0.85,
        'nervous': 1.1, 'determined': 1.05, 'battle': 1.2,
    }
    rate *= emotion_rates.get(emotion, 1.0)
    return {
        'rate': float(rate),
        'pitch_shift': float(mood * 0.5),
        'reference_emotion': emotion,
    }


class TTSError(Exception):
    """TTS 异常基类"""
    pass


class TTSEngineUnavailable(TTSError):
    """TTS 引擎不可用（未安装）"""
    pass


# ── TTSWorkerClient（子进程通信客户端） ────────────────────────────
class TTSWorkerClient:
    """
    tts_worker 子进程通信客户端。
    
    管理子进程生命周期，通过 JSON 行协议发送请求/接收响应。
    首次 synthesize 时懒启动子进程，后续复用。
    """
    
    def __init__(self, worker_script: str = None):
        """
        Args:
            worker_script: tts_worker.py 路径（None = 自动定位）
        """
        if worker_script is None:
            # 自动定位：与当前文件同目录
            self._worker_script = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "tts_worker.py"
            )
        else:
            self._worker_script = worker_script
        
        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._req_id = 0
        self._start_time: Optional[float] = None
    
    @property
    def is_running(self) -> bool:
        """子进程是否在运行"""
        if self._process is None:
            return False
        if self._process.poll() is not None:
            return False  # 已退出
        return True
    
    def start(self):
        """启动子进程（非阻塞）"""
        with self._lock:
            if self.is_running:
                return
            
            if not os.path.exists(self._worker_script):
                raise FileNotFoundError(
                    f"tts_worker.py 未找到: {self._worker_script}"
                )
            
            # stderr → 文件（避免 pipe buffer 满导致子进程阻塞）
            log_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "09_临时"
            )
            os.makedirs(log_dir, exist_ok=True)
            stderr_log = os.path.join(log_dir, "tts_worker_stderr.log")
            stderr_file = open(stderr_log, "a", encoding="utf-8")
            
            self._process = subprocess.Popen(
                [sys.executable, self._worker_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,  # 文本模式
                encoding="utf-8",  # 协议字节统一 UTF-8（含中文文本）
                errors="replace",
                bufsize=1,  # 行缓冲
            )
            print(f"[TTSWorker] 子进程已启动 (PID={self._process.pid}), stderr→{stderr_log}")
            self._start_time = time.time()
            print(f"[TTSWorker] 子进程已启动 (PID={self._process.pid})")
    
    def stop(self, timeout: float = 5.0):
        """停止子进程"""
        with self._lock:
            if self._process is None:
                return
            try:
                # 发送 shutdown
                self._send_raw({"method": "shutdown"})
                self._process.wait(timeout=timeout)
            except Exception:
                # 超时则强杀
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._process = None
            print("[TTSWorker] 子进程已停止")
    
    def _send_raw(self, req: dict) -> dict:
        """发送请求并等待响应（不获取锁，由调用者保证）"""
        if not self.is_running:
            raise RuntimeError("TTS Worker 未启动")
        
        req_line = json.dumps(req, ensure_ascii=False)
        try:
            self._process.stdin.write(req_line + "\n")
            self._process.stdin.flush()
        except BrokenPipeError:
            self._process = None
            raise RuntimeError("TTS Worker 管道中断（子进程可能崩溃）")
        
        # 读取响应
        resp_line = self._process.stdout.readline()
        if not resp_line:
            self._process = None
            raise RuntimeError("TTS Worker 无响应（子进程可能崩溃）")
        
        try:
            return json.loads(resp_line.strip())
        except json.JSONDecodeError:
            raise RuntimeError(f"TTS Worker 返回非 JSON: {resp_line[:200]}")
    
    def _next_id(self) -> str:
        self._req_id += 1
        return f"req_{self._req_id}"
    
    def ping(self) -> bool:
        """健康检查"""
        with self._lock:
            if not self.is_running:
                return False
            try:
                resp = self._send_raw({"id": self._next_id(), "method": "ping"})
                return resp.get("status") == "ok"
            except Exception:
                return False
    
    def synthesize(self, text: str, ref_audio_path: str = None,
                   ref_text: str = None, emotion: str = "calm",
                   mood: float = 0.0, output_dir: str = None) -> dict:
        """
        合成语音。
        
        Returns:
            {"sample_rate": int, "audio_path": str, "duration": float, "rms": float}
        """
        # 确保子进程运行
        if not self.is_running:
            self.start()
            # 首次启动后给子进程时间加载（不阻塞等，synthesize 本身会等）
        
        req = {
            "id": self._next_id(),
            "method": "synthesize",
            "text": text,
            "emotion": emotion,
            "mood": mood,
        }
        if ref_audio_path:
            req["ref_audio_path"] = ref_audio_path
        if ref_text:
            req["ref_text"] = ref_text
        if output_dir:
            req["output_dir"] = output_dir
        
        with self._lock:
            resp = self._send_raw(req)
        
        if resp.get("status") != "ok":
            error_msg = resp.get("message", "未知错误")
            raise TTSError(f"TTS 合成失败: {error_msg}")
        
        return {
            "sample_rate": resp.get("sample_rate", 24000),
            "audio_path": resp.get("audio_path", ""),
            "duration": resp.get("duration", 0.0),
            "rms": resp.get("rms", 0.0),
        }
    
    def __del__(self):
        try:
            self.stop(timeout=2.0)
        except Exception:
            pass


# ── 全局子进程客户端 ──────────────────────────────────────────────
_worker_client = TTSWorkerClient()
_worker_lock = threading.Lock()


# ── TTSBase（抽象基类） ──────────────────────────────────────────
class TTSBase:
    """TTS 引擎抽象基类"""
    
    def synthesize(self, text: str, **kwargs) -> np.ndarray:
        """合成文本为音频，返回 float32 数组"""
        raise NotImplementedError
    
    @property
    def name(self) -> str:
        return self.__class__.__name__
    
    @property
    def available(self) -> bool:
        """引擎是否可用"""
        try:
            self._check_available()
            return True
        except (ImportError, TTSError):
            return False
    
    def _check_available(self):
        """检查依赖是否安装"""
        pass


# ── GPTSovitsEngine（GPT-SoVITS 引擎，子进程代理） ────────────────
class GPTSovitsEngine(TTSBase):
    """
    GPT-SoVITS TTS 引擎（子进程代理模式）。
    
    不直接 import torch — 通过 tts_worker 子进程合成。
    主进程启动 0 影响。
    """
    
    def __init__(self, ref_audio_path: Optional[str] = None,
                 ref_text: Optional[str] = None,
                 device: str = 'cpu'):
        """
        Args:
            ref_audio_path: 参考音频路径（希儿音色素材）
            ref_text: 参考音频对应文本
            device: 推理设备（子进程代理，仅传递）
        """
        self.ref_audio_path = ref_audio_path
        self.ref_text = ref_text
        self.device = device
    
    def _check_available(self):
        """检查 tts_worker.py 是否存在和子进程可启动"""
        worker_script = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "tts_worker.py"
        )
        if not os.path.exists(worker_script):
            raise TTSEngineUnavailable(
                f"tts_worker.py 未找到: {worker_script}\n"
                "请确保 tts_worker.py 与 tts.py 在同一目录"
            )
        # 尝试简短 ping 验证
        try:
            client = TTSWorkerClient(worker_script=worker_script)
            client.start()
            ok = client.ping()
            client.stop()
            if not ok:
                raise TTSEngineUnavailable("TTS Worker ping 失败")
        except Exception as e:
            raise TTSEngineUnavailable(f"TTS Worker 不可用: {e}")
    
    def load_ref_audio(self, audio_path: str, text: str):
        """加载参考音频"""
        self.ref_audio_path = audio_path
        self.ref_text = text
    
    def synthesize(self, text: str, emotion: str = 'calm',
                   mood: float = 0.0, **kwargs) -> np.ndarray:
        """
        合成文本为语音（通过子进程代理）。
        
        Args:
            text: 待合成文本
            emotion: 情感标签
            mood: 心境值 -1~1
        
        Returns:
            audio: float32 数组
        """
        global _worker_client
        
        with _worker_lock:
            result = _worker_client.synthesize(
                text=text,
                ref_audio_path=self.ref_audio_path,
                ref_text=self.ref_text,
                emotion=emotion,
                mood=mood,
            )
        
        # 从 WAV 文件读取音频
        audio_path = result.get("audio_path", "")
        if not audio_path or not os.path.exists(audio_path):
            raise TTSError(f"合成音频文件未找到: {audio_path}")
        
        import wave
        try:
            with wave.open(audio_path, 'rb') as wf:
                sr = wf.getframerate()
                frames = wf.getnframes()
                pcm = np.frombuffer(wf.readframes(frames), dtype=np.int16)
                # 转 float32 [-1, 1]
                audio = pcm.astype(np.float32) / 32767.0
        except Exception as e:
            raise TTSError(f"读取合成音频失败: {e}")

        # GPT-SoVITS 实际输出 32000Hz；统一重采样到 SAMPLE_RATE=24000，
        # 保证下游（conversation_handler 重采样基准）音调/语速正确
        if sr != SAMPLE_RATE:
            audio = resample_audio(audio, src_rate=sr, dst_rate=SAMPLE_RATE)

        # 26.4 韵律接线：prosody_params 真调用 → rate 经时域拉伸生效（保音高）。
        # 仅在 |mood|>0.2 时应用（默认 mood=0 保持原行为，回归兼容）。
        _params = prosody_params(mood, emotion)
        _rate = _params["rate"]
        _applied = abs(mood) > 0.2 and abs(_rate - 1.0) > 0.03
        if _applied:
            audio = _time_stretch(audio, _rate)
        print(f"[TTS-prosody] mood={mood:+.2f} emotion={emotion} "
              f"rate={_rate:.3f} applied={_applied} samples={len(audio)}")

        return audio
    
    @property
    def name(self) -> str:
        return "GPT-SoVITS"


# ── F5TTSEngine（F5-TTS 降级引擎） ────────────────────────────────
class F5TTSEngine(TTSBase):
    """
    F5-TTS 降级引擎。
    
    规格: 无 GPU 降级路径，~2.2GB 显存起，CPU 可运行。
    注意：F5-TTS 也 import torch，后续也应子进程化。
    """
    
    def __init__(self, model_name: str = 'F5-TTS',
                 device: str = 'cpu'):
        self.model_name = model_name
        self.device = device
        self._engine = None
    
    def _check_available(self):
        try:
            import f5_tts
        except ImportError:
            raise TTSEngineUnavailable(
                "F5-TTS 未安装。安装: pip install F5-TTS\n"
                "参考: https://github.com/SWivid/F5-TTS"
            )
    
    def synthesize(self, text: str, emotion: str = 'calm',
                   mood: float = 0.0, **kwargs) -> np.ndarray:
        if not self._engine:
            # F5-TTS ≥1.x：F5TTS 类已迁移到 f5_tts.api（README 记录 API 变更）；
            # 旧路径 f5_tts.F5TTS 作降级回退，保证新旧版本都能 import。
            try:
                from f5_tts.api import F5TTS
            except ImportError:
                from f5_tts import F5TTS
            self._engine = F5TTS(
                model_name=self.model_name,
                device=self.device,
            )
        
        audio = self._engine.synthesize(text)
        
        if isinstance(audio, np.ndarray):
            return audio.astype(np.float32)
        return np.array(audio, dtype=np.float32)
    
    @property
    def name(self) -> str:
        return "F5-TTS"


# ── 流式分段（26.1 降级 SLA：≤4s 话语 2s 内应答；更长话语流式分段产出） ──
MAX_SEGMENT_LEN = 40      # 单段最大字符数
MERGE_UNIT_MAX = 5        # ≤5 字的连续短句才合并（减少段数，目标 ~20-40 字）
_SENT_END_CHARS = '。！？；…'
_SUB_END_CHARS = '，、,'  # 超长句内部的次级停顿


def _is_sentence_end(text: str, i: int) -> int:
    """
    判断 text[i] 是否为句末标点；是则返回该标点结束后的下标
    （连续省略号整体吞并），否则返回 0。

    规则:
      - 。！？；… 直接为句末（… 连续出现整体为一段，如 ……）
      - 英文 . ! ? ; 为句末，但：
          * 数字小数点不切（3.14 / v2.5 / 12.5 → 数字中的 . 不是句末）
          * 英文省略号 ...（≥3 个连续 .）整体为句末
    """
    ch = text[i]
    if ch in _SENT_END_CHARS:
        # 吞并连续中文省略号（……）
        j = i
        while j + 1 < len(text) and text[j + 1] == '…':
            j += 1
        return j + 1
    if ch in '!?;':
        return i + 1
    if ch == '.':
        # 英文省略号 ...（3 个及以上连续句点）整体为句末
        dots = 1
        while i + dots < len(text) and text[i + dots] == '.':
            dots += 1
        if dots >= 3:
            return i + dots
        # 数字小数点（如 3.14、v2.5）不视为句末
        prev_digit = i > 0 and text[i - 1].isdigit()
        next_digit = i + 1 < len(text) and text[i + 1].isdigit()
        if not (prev_digit and next_digit):
            return i + 1
    return 0


def _cut_sentences(text: str) -> List[str]:
    """按句末标点切原子句（标点附着前句，无残缺标点；保留段间空白）"""
    sents: List[str] = []
    start, i, n = 0, 0, len(text)
    while i < n:
        end = _is_sentence_end(text, i)
        if end:
            sents.append(text[start:end])
            start = end
            i = end
        else:
            i += 1
    tail = text[start:]
    if tail.strip():
        sents.append(tail)
    return [s for s in sents if s.strip()]


def _merge_short_sentences(sents: List[str], max_len: int) -> List[str]:
    """连续短句（各 ≤ MERGE_UNIT_MAX 字）贪心合并，目标 ~20-40 字，减少段数"""
    merged: List[str] = []
    cur = ''
    for s in sents:
        if (cur and len(s.strip()) <= MERGE_UNIT_MAX
                and len(cur) + len(s) <= max_len):
            cur += s
        else:
            if cur:
                merged.append(cur)
            cur = s
    if cur:
        merged.append(cur)
    return merged


def _split_long_sentence(seg: str, max_len: int) -> List[str]:
    """超长段（>max_len）按次级停顿（，、,）再切；仍超长则硬切 max_len"""
    parts: List[str] = []
    cur = ''
    for piece in re.split(r'([，、,])', seg):
        if not piece:
            continue
        if cur and len(cur) + len(piece) <= max_len:
            cur += piece
        else:
            if cur:
                parts.append(cur)
            cur = piece
    if cur:
        parts.append(cur)
    # 硬切兜底（如无逗号的超长句）
    out: List[str] = []
    for p in parts:
        while len(p) > max_len:
            out.append(p[:max_len])
            p = p[max_len:]
        if p:
            out.append(p)
    return out


def split_sentences(text: str, max_len: int = MAX_SEGMENT_LEN) -> List[str]:
    """
    按中英文标点拆句，供 TTS 流式分段合成（26.1 降级 SLA）。

    规则:
      1. 句末标点切句：。！？；… 及英文 . ! ? ;（标点附着前句，无残缺标点）
      2. 数字小数点不切（3.14 / v2.5 / 12.5）；英文省略号 ... 整体为句末
      3. 连续短句（各 ≤5 字）可合并到 ~20-40 字，减少段数
      4. 每段 ≤ max_len（默认 40）字；超长句内部按逗号（，、,）再切，
         仍超长则硬切 max_len

    示例:
      "你好。今天天气怎么样？" → ["你好。", "今天天气怎么样？"]（2 段）
      "好的。嗯。知道了。"     → ["好的。嗯。知道了。"]（合并为 1 段）

    Args:
        text: 待拆句文本
        max_len: 单段最大字符数（默认 40）

    Returns:
        分段列表（每段 ≤ max_len 字，句序正确，无残缺标点）
    """
    if not text or not text.strip():
        return []
    text = text.strip()
    sents = _cut_sentences(text)
    sents = _merge_short_sentences(sents, max_len)
    out: List[str] = []
    for s in sents:
        if len(s) <= max_len:
            out.append(s)
        else:
            out.extend(_split_long_sentence(s, max_len))
    return out


# ── TTSManager（TTS 管理器，支持引擎切换） ────────────────────────
class TTSManager:
    """
    TTS 管理器，支持首选/降级引擎自动切换。
    
    J36: 接收语言引擎的文本输入。
    J36a: 输出合成音频流到扬声器。
    
    2026-08-22: GPTSovitsEngine 为子进程代理，_check_available 会拉起子进程验证。
    TTSManager._init_engines 中使用子进程 ping 验证可用性，不再 import torch。
    
    Usage:
        mgr = TTSManager()
        mgr.load_reference(ref_audio_path, ref_text)
        audio = mgr.synthesize("你好")
    """
    
    def __init__(self, preferred: str = 'gpt-sovits',
                 device: str = 'cpu'):
        """
        Args:
            preferred: 首选引擎 ('gpt-sovits' | 'f5-tts')
            device: 推理设备
        """
        self.preferred = preferred
        self.device = device
        self._engines: Dict[str, TTSBase] = {}
        self._active_engine: Optional[TTSBase] = None
        self._lock = threading.Lock()
        self._ref_audio_path: Optional[str] = None
        self._ref_text: Optional[str] = None
        
        # 初始化引擎
        self._init_engines()
    
    def _init_engines(self):
        """初始化可用引擎"""
        # GPT-SoVITS（子进程代理，不 import torch）
        try:
            engine = GPTSovitsEngine(
                ref_audio_path=self._ref_audio_path,
                ref_text=self._ref_text,
                device=self.device,
            )
            self._engines['gpt-sovits'] = engine
            # 注意：子进程验证在首次 synthesize 或显式 check 时进行
            # 这里不调 available（不拉起子进程），减少启动开销
        except Exception:
            pass
        
        # F5-TTS
        try:
            engine = F5TTSEngine(device=self.device)
            if engine.available:
                self._engines['f5-tts'] = engine
        except Exception:
            pass
        
        # 选择活跃引擎
        self._select_engine()
    
    def _select_engine(self):
        """按优先级选择引擎"""
        if self.preferred == 'gpt-sovits' and 'gpt-sovits' in self._engines:
            self._active_engine = self._engines['gpt-sovits']
        elif 'f5-tts' in self._engines:
            self._active_engine = self._engines['f5-tts']
        elif self._engines:
            self._active_engine = list(self._engines.values())[0]
        else:
            self._active_engine = None
    
    def load_reference(self, audio_path: str, text: str):
        """加载参考音频（希儿音色素材）"""
        self._ref_audio_path = audio_path
        self._ref_text = text
        if 'gpt-sovits' in self._engines:
            self._engines['gpt-sovits'].ref_audio_path = audio_path
            self._engines['gpt-sovits'].ref_text = text
    
    def synthesize(self, text: str, emotion: str = 'calm',
                   mood: float = 0.0) -> np.ndarray:
        """
        合成语音。
        
        Args:
            text: 待合成文本
            emotion: 情感标签
            mood: 心境值
        
        Returns:
            audio: float32 数组
        """
        if self._active_engine is None:
            raise TTSEngineUnavailable("无可用 TTS 引擎")
        
        with self._lock:
            return self._active_engine.synthesize(
                text=text, emotion=emotion, mood=mood
            )

    def synthesize_stream(self, text: str, emotion: str = 'calm',
                          mood: float = 0.0,
                          max_len: int = MAX_SEGMENT_LEN
                          ) -> Iterator[Tuple[str, np.ndarray]]:
        """
        流式分段合成（26.1 降级 SLA：首段 ≤2s 开口，后续随转录流式产出）。

        拆句（split_sentences，每段 ≤ max_len 字）→ 逐段调用 synthesize
        （GPTSovitsEngine 子进程代理，复用已加载模型，段间无模型加载开销）。
        每完成一段即 yield (segment_text, audio)：调用方收到首段即可播放，
        首包延迟 ≈ 单段合成时间（~1.5s），远小于整段合成的 2.5s+。

        Args:
            text: 待合成文本（任意长度，内部按标点拆段）
            emotion: 情感标签（默认 calm）
            mood: 心境值 -1~1
            max_len: 单段最大字符数（默认 40）

        Yields:
            (segment_text, audio): 分段文本与其 float32 音频（24000Hz）

        兼容性: 非流式 synthesize() 原接口不变；单句短回复（≤max_len 字）
        走本方法 = 一段，行为与原合成一致。
        """
        for seg in split_sentences(text, max_len=max_len):
            audio = self.synthesize(seg, emotion=emotion, mood=mood)
            yield seg, audio

    @property
    def active_engine_name(self) -> str:
        return self._active_engine.name if self._active_engine else "none"
    
    @property
    def available_engines(self) -> List[str]:
        return list(self._engines.keys())
    
    @property
    def is_available(self) -> bool:
        return self._active_engine is not None


# ── 便捷工厂 ──────────────────────────────────────────────────────
def create_tts(preferred: str = 'gpt-sovits',
               device: str = 'cpu',
               ref_audio: Optional[str] = None,
               ref_text: Optional[str] = None) -> TTSManager:
    """创建 TTS 管理器"""
    mgr = TTSManager(preferred=preferred, device=device)
    if ref_audio and ref_text:
        mgr.load_reference(ref_audio, ref_text)
    return mgr