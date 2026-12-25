# -*- coding: utf-8 -*-
"""
tts_enhance — TTS 合成后音质增强（V1：AP-BWE 48k 超分 + 高频柔和）

用户选定 V1（听音方案）：
  AP-BWE 24k/32k→48k 超分（真实恢复 16-24k 空气感）
  + high-shelf -1.5dB @ 9kHz（收敛刺耳区、保留空气感）
  + RMS 匹配输入响度（A/B 公平、不改变响度感知）

设计约束（对接生产 TTS 链路）：
  - 可开关：TTS_ENHANCE 环境变量（默认 on；=0/off/false 关闭 → 行为与现状完全一致）
  - 失败安全：模型缺失 / 加载失败 / 处理异常 → 自动回退原始音频（不崩、不阻塞说话）
  - 依赖：torch（worker 已 import）+ scipy.signal（按需懒加载，仅 post_process 路径）
  - 权重自包含：models\\gpt_sovits\\apbwe\\（24kto48k 权重 + config + 模型代码，MIT 许可复制）
  - 懒加载单例：模型首次调用时加载（~0.3s / ~120MB 常驻），失败后锁定不再重试

集成点：tts_worker._do_synthesize（合成后、写 wav 前）调用 post_process；
输出 48k wav，sample_rate=48000 沿链路传给 AudioPlayer（src_rate 自适应）。
"""
import importlib.util
import os
import sys
import time

import numpy as np

# ── 生产权重路径（自包含，不依赖 09_临时） ───────────────────────────
_MODELS_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
)
APBWE_ROOT = os.path.join(_MODELS_ROOT, "gpt_sovits", "apbwe")
CKPT_PATH = os.path.join(APBWE_ROOT, "24kto48k", "g_24kto48k.zip")
CFG_PATH = os.path.join(APBWE_ROOT, "24kto48k", "config.json")
MODEL_PY = os.path.join(APBWE_ROOT, "models", "model.py")

TARGET_SR = 48000          # AP-BWE 超分目标采样率
SMOOTH_FREQ = 9000         # high-shelf 拐点
SMOOTH_DB = -1.5           # 高频柔和量（用户选定 V1）


def _env_flag(name: str, default_on: bool = True) -> bool:
    """解析开关型环境变量：0/false/off/no 视为关，其余（含空/未设）按 default_on。"""
    v = os.environ.get(name)
    if v is None:
        return default_on
    v = v.strip().lower()
    if v in ("0", "false", "off", "no", ""):
        return False
    return True


def enhance_enabled() -> bool:
    """TTS_ENHANCE 开关（默认 on；用户已选定 V1）。"""
    return _env_flag("TTS_ENHANCE", default_on=True)


# ── 全局懒加载状态 ────────────────────────────────────────────────────
_model = None
_h = None
_load_failed = False
_load_error = None


def _debug(msg: str):
    sys.stderr.write(f"[tts_enhance] {msg}\n")
    sys.stderr.flush()


def _shelf_sos(f0, gain_db, fs, kind="high"):
    """1 阶 high/low shelf SOS（RBJ cookbook，与 enhance_test/enhance.py 一致）。"""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    cw = np.cos(w0)
    sw = np.sin(w0)
    if kind == "high":
        b = np.array([A * ((A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * sw),
                      -2 * A * ((A - 1) + (A + 1) * cw),
                      A * ((A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * sw)])
        a = np.array([(A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * sw,
                      2 * ((A - 1) - (A + 1) * cw),
                      (A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * sw])
    else:
        b = np.array([A * ((A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * sw),
                      2 * A * ((A - 1) - (A + 1) * cw),
                      A * ((A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * sw)])
        a = np.array([(A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * sw,
                      -2 * ((A - 1) + (A + 1) * cw),
                      (A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * sw])
    return np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]])


def _load_model_module():
    """从生产路径加载 APNet_BWE_Model（importlib 从文件加载，避开包名冲突）。"""
    spec = importlib.util.spec_from_file_location("apbwe_models_model", MODEL_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_apbwe():
    """加载 AP-BWE 模型。返回 (model, h)。任何异常上抛（由调用方回退）。"""
    global _model, _h

    import json
    import torch
    from scipy import signal as sp_signal

    if not (os.path.exists(CKPT_PATH) and os.path.exists(CFG_PATH)):
        raise FileNotFoundError(f"AP-BWE 权重缺失: {CKPT_PATH} / {CFG_PATH}")

    class DictToAttrRecursive(dict):
        def __init__(self, d):
            super().__init__(d)
            for k, v in d.items():
                if isinstance(v, dict):
                    v = DictToAttrRecursive(v)
                self[k] = v
                setattr(self, k, v)

        def __getattr__(self, item):
            try:
                return self[item]
            except KeyError:
                raise AttributeError(item)

    with open(CFG_PATH, encoding="utf-8") as fh:
        h = DictToAttrRecursive(json.load(fh))
    mod = _load_model_module()
    model = mod.APNet_BWE_Model(h)
    sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["generator"])
    model.eval()
    _model, _h = model, h
    return model, h


def get_model():
    """懒加载单例（失败锁定，只警告一次）。返回 (model, h) 或 (None, None)。"""
    global _model, _h, _load_failed, _load_error
    if _model is not None:
        return _model, _h
    if _load_failed:
        return None, None
    t0 = time.perf_counter()
    try:
        _load_apbwe()
        _debug(f"AP-BWE 模型加载完成 ({time.perf_counter()-t0:.2f}s, "
               f"hr={_h.hr_sampling_rate}Hz)")
        return _model, _h
    except Exception as e:
        _load_failed = True
        _load_error = f"{type(e).__name__}: {e}"
        _debug(f"AP-BWE 模型加载失败，增强自动回退原始音频: {_load_error}")
        return None, None


def _apbwe_forward(model, h, x, sr_in):
    """AP-BWE 超分主路径（与 enhance_test/run_apbwe.py 一致）：
    scipy polyphase 重采样 → STFT → 模型扩展 → iSTFT。返回 48k float32。"""
    import torch
    from scipy import signal as sp_signal

    x48 = sp_signal.resample_poly(x, TARGET_SR, sr_in).astype(np.float32)
    audio = torch.from_numpy(x48).unsqueeze(0)  # [1, T]
    with torch.no_grad():
        hann = torch.hann_window(h.win_size).to(audio.device)
        s = torch.stft(audio, h.n_fft, hop_length=h.hop_size, win_length=h.win_size,
                       window=hann, center=True, pad_mode="reflect",
                       normalized=False, return_complex=True)
        amp_nb, pha_nb = torch.log(torch.abs(s) + 1e-4), torch.angle(s)
        amp_wb, pha_wb, _ = model(amp_nb, pha_nb)
        amp = torch.exp(amp_wb)
        com = torch.complex(amp * torch.cos(pha_wb), amp * torch.sin(pha_wb))
        y = torch.istft(com, h.n_fft, hop_length=h.hop_size, win_length=h.win_size,
                        window=hann, center=True)
    return y.squeeze().cpu().numpy()


def smoothing_48k(x):
    """高频柔和：high-shelf -1.5dB @ 9kHz（V1，gen_variants.smoothing_48k 精确实现）。"""
    from scipy import signal as sp_signal
    sos = _shelf_sos(SMOOTH_FREQ, SMOOTH_DB, TARGET_SR, "high")
    return sp_signal.sosfilt(sos, x)


def post_process(audio, sr_in, match_loudness=True):
    """
    V1 post_process：合成音频 → AP-BWE 超分到 48k → high-shelf -1.5dB@9k → 输出。

    Args:
        audio: np.ndarray（int16 或 float32 均可）
        sr_in: 输入采样率（Hz）
        match_loudness: RMS 匹配输入响度（默认开，V1 听音基准）

    Returns:
        (audio_out, sr_out, stats):
          - 增强成功: 48k float32（若输入 int16 则输出 int16），stats["enhanced"]=True
          - 关闭/失败: 原样返回 (audio, sr_in)，stats["enhanced"]=False + reason

    失败安全：任何异常 → 回退原始，不崩不阻塞。
    """
    if not enhance_enabled():
        return audio, sr_in, {"enhanced": False, "reason": "TTS_ENHANCE off"}

    t0 = time.perf_counter()
    try:
        model, h = get_model()
        if model is None or h is None:
            return audio, sr_in, {"enhanced": False, "reason": _load_error or "model unavailable"}

        is_int16 = np.issubdtype(np.asarray(audio).dtype, np.integer)
        x = np.asarray(audio, dtype=np.float32)
        if is_int16:
            x = x / 32768.0
        elif not np.issubdtype(x.dtype, np.floating):
            x = x.astype(np.float32)

        rms_in = float(np.sqrt(np.mean(x ** 2)) + 1e-12)

        y = _apbwe_forward(model, h, x, sr_in)      # 48k float32
        y = smoothing_48k(y)                        # high-shelf -1.5dB@9k

        if match_loudness:
            rms_out = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
            y = y * (rms_in / rms_out)
        y = np.clip(y, -1.0, 1.0)

        t_ms = (time.perf_counter() - t0) * 1000
        _debug(f"V1 post_process: {len(x)/sr_in:.2f}s -> {len(y)/TARGET_SR:.2f}s "
               f"({t_ms:.0f}ms)")

        if is_int16:
            y = (y * 32767.0).astype(np.int16)
        return y, TARGET_SR, {"enhanced": True, "t_ms": t_ms}
    except Exception as e:
        _debug(f"post_process 失败，回退原始音频: {type(e).__name__}: {e}")
        return audio, sr_in, {"enhanced": False, "reason": str(e)}


def prewarm():
    """worker 加载模型阶段预热 AP-BWE（失败仅警告，不影响 TTS 主线）。"""
    if not enhance_enabled():
        return
    get_model()