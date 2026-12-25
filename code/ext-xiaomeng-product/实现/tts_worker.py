"""
tts_worker — TTS 子进程 Worker

设计目标（施工手册 §4658 TTS 按需加载 SLA）：
  主进程启动时 0 影响（不 import torch），需要说话时才拉起本子进程。
  子进程内 import gpt_sovits + 加载模型（首次 30-120s，后续秒回）。

通信协议：JSON 行 over stdin/stdout
  请求 → {"id": str, "method": str, ...params}
  响应 → {"id": str, "status": "ok"|"error", ...result}

支持方法：
  - synthesize: 合成语音，输出 WAV 文件路径
  - ping: 健康检查
  - shutdown: 优雅退出

模型路径（固定）：
  C:\AI\通用智能\models\gpt_sovits\pretrained_models\

设备选择（TTS_DEVICE 环境变量，默认 cpu）：
  - cpu : 系统 python + torch cpu（现状，默认，行为不变）
  - dml : AMD DirectML（fp32）—— 自动改用独立 venv python 重启自身
          （dm_venv: torch 2.4.1 + torch-directml + transformers 4.44.2，
          系统 torch 2.13.0+cpu 不受影响）；venv 缺失 / import 失败 /
          推理报错 → 打印警告并自动回退 cpu（不崩）
  - cuda: NVIDIA CUDA（预留；torch.cuda 不可用 → 自动回退 cpu）
"""

import json
import os
import subprocess
import sys
import time
import traceback
import wave
import numpy as np

# 合成后音质增强（V1：AP-BWE 48k 超分 + 高频柔和；TTS_ENHANCE 开关，默认 on；
# 加载失败/异常自动回退原始音频——见 tts_enhance.py）
try:
    import tts_enhance
except Exception:
    tts_enhance = None

# PyTorch 2.6+ 默认 weights_only=True，GPT-SoVITS 权重含自定义类
# 需要在 torch.load 前注册信任类
_TORCH_SAFE_GLOBALS_REGISTERED = False

# ── 路径常量（2026-08-20 统一修正：兼容开发/成品双目录布局） ──────────
# 开发: 模块在 <root>\核心模块\，模型在 <root>\models\（模型在模块上级）
# 成品: 模块在 <root>\实现\，模型在 <root>\实现\models\（模型与模块同级）
def _resolve_models_dir():
    _me = os.path.dirname(os.path.abspath(__file__))   # 模块所在目录
    _base = os.path.dirname(_me)                        # 模块上级目录
    for cand in (_me, _base):                            # 先同级后上级
        if os.path.isdir(os.path.join(cand, "models", "gpt_sovits")):
            return cand
    return _me  # 兜底（调用处会校验并回退）

_MODELS_BASE = _resolve_models_dir()
MODEL_ROOT = os.path.join(_MODELS_BASE, "models", "gpt_sovits", "pretrained_models")
BERT_PATH = os.path.join(MODEL_ROOT, "chinese-roberta-wwm-ext-large")
CNHUBERT_PATH = os.path.join(MODEL_ROOT, "chinese-hubert-base")
SOVITS_PATH = os.path.join(MODEL_ROOT, "s2G488k.pth")
GPT_PATH = os.path.join(MODEL_ROOT, "s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt")
OUTPUT_SAMPLE_RATE = 24000

# ── 情感→参考音频映射（26.4 情感韵律联动） ──────────────────────────
EMOTION_REF_DIR = os.path.join(_MODELS_BASE, "models", "gpt_sovits", "ref_emotion")

EMOTION_REF_MAP = {
    "calm":       os.path.join(EMOTION_REF_DIR, "ref_emotion_calm.wav"),
    "happy":      os.path.join(EMOTION_REF_DIR, "ref_emotion_happy.wav"),
    "shy":        os.path.join(EMOTION_REF_DIR, "ref_emotion_shy.wav"),
    "nervous":    os.path.join(EMOTION_REF_DIR, "ref_emotion_nervous.wav"),
    "determined": os.path.join(EMOTION_REF_DIR, "ref_emotion_determined.wav"),
    "battle":     os.path.join(EMOTION_REF_DIR, "ref_emotion_battle.wav"),
}

EMOTION_REF_TEXT_MAP = {
    "calm":       "这里的大家都很温柔呢",
    "happy":      "舰长这周一直陪在希尔身边呢希尔很开心",
    "shy":        "夜晚好安静能陪希尔说说话吗",
    "nervous":    "希尔很担心在进行任务的大家",
    "determined": "所有的回忆希尔都会好好保存在心里的",
    "battle":     "那场实验给希尔带来了很多伤痛",
}

_EMOTION_DEFAULT_REF = os.path.join(
    _MODELS_BASE, "models", "gpt_sovits", "ref_audio_xier_sunrise21.wav"
)
_EMOTION_DEFAULT_TEXT = "太阳每天都会按时升起呢"

# ── 全局状态 ──────────────────────────────────────────────────────────
_inference = None   # GPTSoVITSInference 实例（懒加载）
_ready = False      # 模型是否已就绪
_DEVICE_MODE = "cpu"  # 推理设备模式: cpu / dml / cuda（__main__ 从 TTS_DEVICE 解析）
_DML_FALLBACK_DONE = False  # DML 推理失败已自动回退 cpu（只允许一次，避免死循环）


def _patch_torch_load():
    """monkey-patch torch.load 以支持 GPT-SoVITS 旧格式权重"""
    global _TORCH_SAFE_GLOBALS_REGISTERED
    if _TORCH_SAFE_GLOBALS_REGISTERED:
        return
    
    import torch
    
    _original_load = torch.load
    
    def _patched_load(f, *args, **kwargs):
        # 判断是否为 GPT-SoVITS 权重文件（信任来源，需 weights_only=False）
        f_str = str(f)
        if ('s2G488k' in f_str or 's1bert25hz' in f_str 
            or 'pretrained_models' in f_str):
            kwargs['weights_only'] = False
        return _original_load(f, *args, **kwargs)
    
    torch.load = _patched_load
    _TORCH_SAFE_GLOBALS_REGISTERED = True


def _resolve_device_mode() -> str:
    """解析 TTS_DEVICE 环境变量：cpu(默认)/dml/cuda；非法值警告并回退 cpu。"""
    mode = os.environ.get("TTS_DEVICE", "cpu").strip().lower()
    if mode not in ("cpu", "dml", "cuda"):
        sys.stderr.write(f"[tts_worker] 未知 TTS_DEVICE={mode!r}，回退 cpu\n")
        sys.stderr.flush()
        return "cpu"
    return mode


# GPU 模式依赖独立 Python 环境：系统 torch 2.13.0+cpu 与 torch-directml 锁定的
# torch 2.4.1 不兼容，DirectML 推理必须在 dm_venv 内跑（含 transformers 4.44.2 降级）。
# 换 NVIDIA 卡时，只需在此为 cuda 增加一条 cu-torch venv 的 python 路径，机制相同。
_DEVICE_VENV_PYTHON = {
    "dml": r"C:\AI\DeepSeek harness\09_临时\dm_venv\Scripts\python.exe",
}


def _maybe_respawn_for_device() -> bool:
    """
    GPU 模式需要独立 Python 环境（如 dm_venv）时，自动用该 venv 的 python 重新启动
    自己，并把协议管道（stdin/stdout/stderr）直接继承给新进程 —— 启动方（tts.py）
    无感知，无需改动。本进程变为"守门人"：等待新进程结束再退出，保证 tts.py 的
    is_running（poll()）在整个生命周期内始终为真。

    返回 True = 已完成重启并等待新进程结束（调用方应退出）；
    返回 False = 在当前进程继续（cpu 模式 / 已在目标环境 / venv 缺失或未配置）。
    回退安全：venv python 不存在或未配置 → 打印警告、继续当前进程（后续
    _select_device 对 dml 也会 import 失败并回退 cpu，worker 不崩）。
    """
    if _DEVICE_MODE == "cpu":
        return False
    # 决策日志（诊断用，仅 stderr；cpu 模式不打印，日志与改造前一致）
    sys.stderr.write(
        f"[tts_worker] respawn-check: mode={_DEVICE_MODE} "
        f"spawned={os.environ.get('TTS_WORKER_SPAWNED')!r} "
        f"sys.executable={os.path.abspath(sys.executable)} "
        f"target={_DEVICE_VENV_PYTHON.get(_DEVICE_MODE)!r}\n"
    )
    sys.stderr.flush()
    # 已由前一轮重启注入的环境标记，防止无限递归
    if os.environ.get("TTS_WORKER_SPAWNED") == "1":
        return False

    target_python = _DEVICE_VENV_PYTHON.get(_DEVICE_MODE)
    if not target_python:
        sys.stderr.write(
            f"[tts_worker] TTS_DEVICE={_DEVICE_MODE} 需要独立 python 环境，"
            f"但 _DEVICE_VENV_PYTHON 未配置该模式，自动回退 cpu\n"
        )
        sys.stderr.flush()
        return False
    target_python = os.path.abspath(target_python)
    if not os.path.exists(target_python):
        sys.stderr.write(
            f"[tts_worker] TTS_DEVICE={_DEVICE_MODE} 但 venv python 不存在: {target_python}\n"
            "[tts_worker] 自动回退 cpu（在当前环境继续运行）\n"
        )
        sys.stderr.flush()
        return False
    if os.path.abspath(sys.executable).lower() == target_python.lower():
        return False  # 当前已是目标 python（如用户直接用 dm_venv 启动），无需重启

    sys.stderr.write(
        f"[tts_worker] TTS_DEVICE={_DEVICE_MODE}，改用 {target_python} 重启自身"
        f"（继承协议管道，启动方无感知）...\n"
    )
    sys.stderr.flush()

    env = dict(os.environ)
    env["TTS_WORKER_SPAWNED"] = "1"
    proc = subprocess.Popen(
        [target_python, os.path.abspath(__file__)],
        stdin=None, stdout=None, stderr=None,  # 继承当前协议管道
        env=env,
    )
    rc = proc.wait()
    sys.exit(rc if rc is not None else 0)


def _select_device(mode: str):
    """
    按 TTS_DEVICE 选择推理设备，返回 (device, is_half)。
      - cpu : 系统 python + torch cpu（默认，现状不变）
      - dml : torch_directml.device()（fp32；import 失败/设备不可用 → 警告并回退 cpu）
      - cuda: torch.cuda（预留；无 NVIDIA CUDA 可用 → 警告并回退 cpu）
    任何异常都不上抛 —— GPU 失败自动回退 cpu，worker 不崩。
    """
    if mode == "dml":
        try:
            import torch_directml
            device = torch_directml.device()
            try:
                dev_name = torch_directml.device_name(0)
            except Exception:
                dev_name = str(device)
            sys.stderr.write(f"[tts_worker] DirectML 设备: {dev_name}\n")
            sys.stderr.flush()
            return device, False  # DirectML 用 fp32（half 实测更慢，见 DML_可行性报告）
        except Exception as e:
            sys.stderr.write(f"[tts_worker] DirectML 不可用（{e}），自动回退 cpu\n")
            sys.stderr.flush()
            return "cpu", False

    if mode == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                try:
                    dev_name = torch.cuda.get_device_name(0)
                except Exception:
                    dev_name = "cuda"
                sys.stderr.write(f"[tts_worker] CUDA 设备: {dev_name}\n")
                sys.stderr.flush()
                return "cuda", False
            sys.stderr.write(
                "[tts_worker] CUDA 不可用（无 NVIDIA 卡或 torch 无 CUDA 支持），自动回退 cpu\n"
            )
            sys.stderr.flush()
            return "cpu", False
        except Exception as e:
            sys.stderr.write(f"[tts_worker] CUDA 检查失败（{e}），自动回退 cpu\n")
            sys.stderr.flush()
            return "cpu", False

    # cpu（默认）
    return "cpu", False


def _patch_dml_one_hot():
    """
    DirectML 兼容补丁：F.one_hot 的 scatter 实现与 DML 约束冲突
    （core_vq.py:212 报 "DirectML scatter doesn't allow partially modified dimensions"）。
    对 privateuseone（DML）张量转 CPU 计算再搬回 —— 结果张量极小且推理路径不消费。
    参考 09_临时/dm_test_infer.py 已验证实现（6 行 monkey-patch）。
    """
    import torch.nn.functional as F
    if getattr(F, "_dsh_dml_one_hot_patched", False):
        return
    _orig_one_hot = F.one_hot

    def _dm_safe_one_hot(tensor, num_classes=-1):
        dev = getattr(tensor, "device", None)
        if dev is not None and getattr(dev, "type", None) == "privateuseone":
            return _orig_one_hot(tensor.detach().cpu(), num_classes).to(dev)
        return _orig_one_hot(tensor, num_classes)

    F.one_hot = _dm_safe_one_hot
    F._dsh_dml_one_hot_patched = True
    sys.stderr.write("[tts_worker] 已应用 DirectML F.one_hot 兼容补丁\n")
    sys.stderr.flush()


def _load_models():
    """
    在子进程中加载 GPT-SoVITS 全套模型。
    本函数会 import torch + gpt_sovits（慢，但只发生在子进程）。
    设备按 _DEVICE_MODE（TTS_DEVICE 环境变量）选择：cpu / dml / cuda；
    GPU 不可用或推理报错 → 自动回退 cpu（不崩）。
    """
    global _inference, _ready

    t0 = time.time()

    # 选择推理设备（DML import 失败 / CUDA 不可用 → 内部自动回退 cpu）
    device, is_half = _select_device(_DEVICE_MODE)
    sys.stderr.write(
        f"[tts_worker] 推理设备: mode={_DEVICE_MODE} device={device} is_half={is_half}\n"
    )
    sys.stderr.flush()

    # DirectML 兼容补丁（core_vq.py:212 F.one_hot scatter 限制，见 09_临时/dm_test_infer.py）
    if _DEVICE_MODE == "dml":
        _patch_dml_one_hot()

    # 首次 import torch 和 gpt_sovits（卡顿发生在此）
    sys.stderr.write(f"[tts_worker] 开始加载模型 (PID={os.getpid()})...\n")
    sys.stderr.flush()

    from gpt_sovits.infer.inference import GPTSoVITSInference

    t1 = time.time()
    sys.stderr.write(f"[tts_worker] import 完成 ({t1-t0:.1f}s)\n")
    sys.stderr.flush()

    # 检查模型文件是否存在
    _check_model_files()

    # 创建推理实例
    _inference = GPTSoVITSInference(
        bert_path=BERT_PATH,
        cnhubert_base_path=CNHUBERT_PATH,
        device=device,
        is_half=is_half,
    )

    t2 = time.time()
    sys.stderr.write(f"[tts_worker] BERT/CNHubert 加载完成 ({t2-t1:.1f}s)\n")
    sys.stderr.flush()

    # 打补丁：torch.load 对 GPT-SoVITS 旧权重使用 weights_only=False
    _patch_torch_load()

    # 加载 SoVITS 权重
    _inference.load_sovits(SOVITS_PATH)
    t3 = time.time()
    sys.stderr.write(f"[tts_worker] SoVITS 权重加载完成 ({t3-t2:.1f}s)\n")
    sys.stderr.flush()

    # 加载 GPT 权重
    _inference.load_gpt(GPT_PATH)
    t4 = time.time()
    sys.stderr.write(f"[tts_worker] GPT 权重加载完成 ({t4-t3:.1f}s)\n")
    sys.stderr.flush()

    _ready = True
    sys.stderr.write(f"[tts_worker] 模型全部就绪，总耗时 {t4-t0:.1f}s\n")
    sys.stderr.flush()

    # V1 音质增强（AP-BWE 48k 超分）：预热模型权重（TTS_ENHANCE on 时）。
    # 失败仅警告、不影响 TTS 主线——post_process 内部自动回退原始音频。
    if tts_enhance is not None:
        tts_enhance.prewarm()


def _check_model_files():
    """检查模型文件完整性"""
    required = [
        (BERT_PATH, "bert 模型目录"),
        (CNHUBERT_PATH, "cnhubert 模型目录"),
        (SOVITS_PATH, "SoVITS 权重"),
        (GPT_PATH, "GPT 权重"),
    ]
    missing = []
    for path, name in required:
        if not os.path.exists(path):
            missing.append(f"{name}: {path}")
    if missing:
        raise FileNotFoundError(
            f"模型文件缺失，请先运行下载脚本:\n" + "\n".join(missing)
        )


def _do_synthesize(text: str, ref_path: str, ref_txt: str,
                   output_dir: str) -> dict:
    """执行一次真实合成（模型必须已就绪）。返回结果 dict（见 _synthesize）。"""
    # 设置参考音频（自动语言检测，NLTK 数据已安装）
    _inference.set_prompt_audio(
        prompt_audio_path=ref_path,
        prompt_text=ref_txt,
        prompt_language="auto",
    )

    # 合成（GPT-SoVITS 不支持 speed 参数直接传入，语速经 top_k/top_p/temperature 间接控制）
    sample_rate, audio_data = _inference.get_tts_wav(
        text=text,
        text_language="auto",
        top_k=5,
        top_p=1,
        temperature=1,
    )

    # audio_data 是 np.int16 数组
    duration = len(audio_data) / sample_rate if sample_rate > 0 else 0
    rms = float(np.sqrt(np.mean(audio_data.astype(np.float32) ** 2))) if len(audio_data) > 0 else 0.0

    # ── V1 post_process（TTS_ENHANCE on 时）：合成后、写 wav 前增强 ──
    # AP-BWE 超分到 48k + high-shelf -1.5dB@9k；失败/关闭 → 原样回退。
    # 增强成功时 sample_rate 变为 48000（播放链路 src_rate 自适应，48k 直通）。
    enhanced = False
    t_enhance_ms = 0.0
    if tts_enhance is not None:
        _t0 = time.perf_counter()
        audio_data, sample_rate, _stats = tts_enhance.post_process(audio_data, sample_rate)
        t_enhance_ms = (time.perf_counter() - _t0) * 1000
        enhanced = bool(_stats.get("enhanced", False))
        duration = len(audio_data) / sample_rate if sample_rate > 0 else 0
        rms = float(np.sqrt(np.mean(audio_data.astype(np.float32) ** 2))) if len(audio_data) > 0 else 0.0
        sys.stderr.write(
            f"[tts_worker] 增强: {'V1-48k' if enhanced else 'off/fallback'} "
            f"({_stats.get('reason', '-')}) 耗时 {t_enhance_ms:.0f}ms\n"
        )
        sys.stderr.flush()

    # 写 WAV 文件
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "09_临时")
    os.makedirs(output_dir, exist_ok=True)

    timestamp = int(time.time() * 1000)
    out_path = os.path.join(output_dir, f"tts_speech_{timestamp}.wav")

    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data.tobytes())

    sys.stderr.write(f"[tts_worker] 合成完成: {out_path} ({duration:.2f}s, RMS={rms:.1f})\n")
    sys.stderr.flush()

    return {
        "sample_rate": sample_rate,
        "audio_path": out_path,
        "duration": duration,
        "rms": rms,
        "enhanced": enhanced,
        "t_enhance_ms": t_enhance_ms,
    }


def _synthesize(text: str, ref_audio_path: str = None, ref_text: str = None,
                emotion: str = "calm", mood: float = 0.0,
                output_dir: str = None) -> dict:
    """
    合成语音。

    Args:
        text: 待合成文本
        ref_audio_path: 参考音频路径（None 则使用默认）
        ref_text: 参考音频对应文本
        emotion: 情感标签（保留接口，子进程内暂不处理）
        mood: 心境值（保留接口）
        output_dir: 输出目录（None 则用临时目录）

    Returns:
        {"sample_rate": int, "audio_path": str, "duration": float, "rms": float}

    回退安全：DML 模式推理报错 → 打印警告、自动回退 cpu 并重试一次（不崩）。
    """
    global _DEVICE_MODE, _DML_FALLBACK_DONE, _inference, _ready

    if not _ready:
        _load_models()

    # 情感→参考音频选择（26.4 情感韵律联动）
    # 若调用方显式指定了 ref_audio_path 则优先使用；否则按 emotion 选择对应参考音频
    if ref_audio_path:
        ref_path = ref_audio_path
        ref_txt = ref_text or "太阳每天都会按时升起呢"
    elif emotion in EMOTION_REF_MAP:
        ref_path = EMOTION_REF_MAP[emotion]
        ref_txt = ref_text or EMOTION_REF_TEXT_MAP.get(emotion, _EMOTION_DEFAULT_TEXT)
        sys.stderr.write(f"[tts_worker] emotion={emotion} -> ref={os.path.basename(ref_path)}\n")
        sys.stderr.flush()
        # 若情感参考文件不存在则降级到默认 calm 参考
        if not os.path.exists(ref_path):
            sys.stderr.write(f"[tts_worker] {os.path.basename(ref_path)} not found, falling back to default\n")
            sys.stderr.flush()
            ref_path = _EMOTION_DEFAULT_REF
            ref_txt = ref_text or _EMOTION_DEFAULT_TEXT
    else:
        ref_path = _EMOTION_DEFAULT_REF
        ref_txt = ref_text or _EMOTION_DEFAULT_TEXT
    
    ref_path = os.path.abspath(ref_path)

    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"参考音频不存在: {ref_path}")

    try:
        return _do_synthesize(text, ref_path, ref_txt, output_dir)
    except Exception:
        # DML 推理报错 → 打印警告、自动回退 cpu 并重试一次（不崩）
        if _DEVICE_MODE == "dml" and not _DML_FALLBACK_DONE:
            _DML_FALLBACK_DONE = True
            sys.stderr.write("[tts_worker] DML 推理失败，自动回退 cpu 并重试一次:\n")
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
            _DEVICE_MODE = "cpu"
            _inference = None
            _ready = False
            _load_models()
            return _do_synthesize(text, ref_path, ref_txt, output_dir)
        raise


def _handle_request(req: dict) -> dict:
    """处理一个请求"""
    method = req.get("method", "")
    req_id = req.get("id", "unknown")

    if method == "ping":
        return {
            "id": req_id, "status": "ok", "ready": _ready,
            # 附加调试信息（tts.py 只检查 status=="ok"，新增字段完全兼容）
            "device_mode": _DEVICE_MODE,
            "python": sys.executable,
        }

    elif method == "shutdown":
        sys.stderr.write("[tts_worker] shutdown 请求，退出\n")
        sys.stderr.flush()
        return {"id": req_id, "status": "ok", "message": "shutting down"}

    elif method == "synthesize":
        text = req.get("text", "")
        if not text:
            return {"id": req_id, "status": "error", "message": "text is required"}

        ref_audio = req.get("ref_audio_path")
        ref_text = req.get("ref_text")
        emotion = req.get("emotion", "calm")
        mood = req.get("mood", 0.0)
        output_dir = req.get("output_dir")

        try:
            result = _synthesize(
                text=text,
                ref_audio_path=ref_audio,
                ref_text=ref_text,
                emotion=emotion,
                mood=mood,
                output_dir=output_dir,
            )
            return {"id": req_id, "status": "ok", **result}
        except Exception as e:
            sys.stderr.write(f"[tts_worker] synthesize 失败: {e}\n{traceback.format_exc()}\n")
            sys.stderr.flush()
            return {"id": req_id, "status": "error", "message": str(e)}

    else:
        return {"id": req_id, "status": "error", "message": f"unknown method: {method}"}


def _main_loop():
    """
    主循环：从 stdin 读取 JSON 请求，处理，写 JSON 响应到 stdout。
    每行一个 JSON。
    """
    # 显式 UTF-8：无论调用方 locale 如何，协议字节统一 UTF-8
    try:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    # 预加载？不——按需加载，让主进程先启动
    # 但可以先标记为 not ready，只在 synthesize 时加载

    sys.stderr.write(f"[tts_worker] 启动完成 (PID={os.getpid()})，等待请求...\n")
    sys.stderr.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            sys.stderr.write(f"[tts_worker] JSON 解析错误: {e}\n")
            sys.stderr.flush()
            continue

        resp = _handle_request(req)
        resp_line = json.dumps(resp, ensure_ascii=False)
        sys.stdout.write(resp_line + "\n")
        sys.stdout.flush()

        # shutdown 后退出
        if req.get("method") == "shutdown":
            break

    sys.stderr.write("[tts_worker] 正常退出\n")
    sys.stderr.flush()


if __name__ == "__main__":
    # 设备模式（TTS_DEVICE 环境变量覆盖，默认 cpu）
    _DEVICE_MODE = _resolve_device_mode()
    if _maybe_respawn_for_device():
        # 已转交目标 venv python（如 dm_venv）完成全部工作，本进程作为守门人退出
        sys.exit(0)
    _main_loop()