# -*- coding: utf-8 -*-
"""
speech_embed.py —— 自研 128 维声音向量（纯数学、零训练、零外部模型）

定位：统一音频向量通道（声音子系统改造方案综合稿 Step 1）。任何声音
（人声/物声/自声）经此函数变成一条 128 维 L2 归一化指纹向量；后续
"声音进记忆 / 记忆认人"全部以它做向量检索。modality（这是谁的声音/
什么声音）由调用方在写记忆时区分，本模块只做"声音 -> 向量"。

维度固定 128：与手册 J52 契约 embedding[128]（V8 手册 L5317）对齐，
【勿改维度】。语义向量主通道是 384 维，与本 128 维通道互不混库
（维度不齐的混用是接线雷，方案 §7 维度约定 / D9 纪律）。

方法（铁律 A：堆数学不堆参数；自研一体铁律：无网络、无训练、无外部模型）：
  1. 复用 speech.speech_features 的 mel(80)/F0/能量（只 import 不改接口）
  2. 统计池化（帧级特征 -> 段级指纹），128 维布局：
       [0:80]    mel 均值 · 去谱倾斜(线性去趋势)+z-score（80 全带；谱形状=音色主干：
                去掉共有长泄漏尾/光滑趋势、只留带间峰谷相对结构；全局响度交给能量维；
                纯静音/全平坦 -> 全 0）
       [80:120]  mel 方差 · log1p 压缩 · 低频半区 40 带（截断高带：共振峰动态在低频，
                高带方差≈噪声；log1p 防 dB² 极端值主导整向量）
       [120:124] F0 均值 / 标准差 / 有音比例 / 范围（均除以 600 归一；音高指纹+清浊结构）
       [124:128] 能量均值 / 标准差 / 最大 / 动态范围（均除以 100 归一；响度指纹）
       → 各统计块刻度可比（防止 Hz/dB² 量级主导余弦后跨音高 cos 被拉高）
  3. 计算量（附录 C 口径）：单帧(10ms 步) ~0.1-0.5ms CPU，远低于 10ms 帧预算

用法：
    from speech_embed import embed_audio
    vec = embed_audio(audio, sample_rate=16000)   # -> np.ndarray (128,) float32
"""
import numpy as np

EMBED_DIM = 128  # 与 J52 契约 embedding[128] 对齐，勿改
TARGET_SR = 16000
MEL_VAR_LOW = 40  # mel 方差截断：只取低频半区 40 带

try:
    # 成品内以包方式引用（实现\ 在 sys.path 上时成立）
    from speech.speech_features import extract_features
except ImportError:  # speech 子目录直接被放在 sys.path 上时的兜底
    from speech_features import extract_features


def _ensure_mono_16k(audio, sample_rate):
    """输入规整：转 float32 单声道，非 16k 线性重采样到 16k。"""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)  # 多声道 -> 单声道
    if audio.ndim != 1:
        raise ValueError(f"音频须为 1D（或 2D 多声道），实际 ndim={audio.ndim}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate 非法: {sample_rate}")
    if sample_rate != TARGET_SR:
        n_out = int(len(audio) * TARGET_SR / sample_rate)
        idx = np.linspace(0, len(audio) - 1, n_out)
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def embed_audio(audio, sample_rate=16000):
    """音频段/帧 -> 128 维 L2 归一化声音向量。

    audio: 16k float32 波形（1D 单声道，或 2D 多声道自动取均值）。
    返回: np.ndarray 形状 (128,)，float32，L2 范数 = 1。
    """
    wav = _ensure_mono_16k(audio, sample_rate)
    if wav.size < 160:  # < 10ms@16k，特征提取无意义
        raise ValueError(f"音频过短: {wav.size} 采样点（需 >=160 点 ≈10ms@16k）")

    mel, f0, energy = extract_features(wav, TARGET_SR)  # 只复用，不改接口

    # --- 池化统计 ---
    # mel 均值形状：去谱倾斜（线性去趋势：去掉各类声音共有的长泄漏尾/光滑趋势）
    # + z-score 标准化（只留带间峰谷相对结构；全局电平/整体增益由能量维承担；
    #   纯静音/全平坦谱 -> 全 0）
    mel_mean = mel.mean(axis=0)                       # (80,)
    band_idx = np.arange(mel_mean.size, dtype=np.float64)
    tilt = np.polyval(np.polyfit(band_idx, mel_mean, 1), band_idx)
    mel_shape = mel_mean - tilt
    mel_shape_std = float(mel_shape.std())
    if mel_shape_std > 1e-6:
        mel_shape = mel_shape / mel_shape_std
    else:
        mel_shape = np.zeros_like(mel_shape)          # 全平坦（纯静音）：无谱结构

    # mel 方差：低频半区 40 带，log1p 压缩动态（dB² 极端值防主导向量）
    mel_var_low = np.log1p(mel.var(axis=0)[:MEL_VAR_LOW])

    voiced_mask = f0 > 0.0
    f0v = f0[voiced_mask]
    f0_mean = float(f0v.mean()) if f0v.size else 0.0
    f0_std = float(f0v.std()) if f0v.size else 0.0
    f0_range = float(f0v.max() - f0v.min()) if f0v.size else 0.0
    f0_ratio = float(voiced_mask.mean())              # 有音帧占比（清浊结构）

    e_mean = float(energy.mean())
    e_std = float(energy.std())
    e_max = float(energy.max())
    e_range = float(energy.max() - energy.min())

    f0_scale = 600.0   # F0 上限（speech_features f0_max）
    e_scale = 100.0    # 能量 dB 量程

    vec = np.concatenate([
        mel_shape.astype(np.float32),                                           # 80
        mel_var_low.astype(np.float32),                                         # 40
        np.asarray([f0_mean / f0_scale, f0_std / f0_scale,
                    f0_ratio, f0_range / f0_scale], np.float32),                # 4
        np.asarray([e_mean / e_scale, e_std / e_scale,
                    e_max / e_scale, e_range / e_scale], np.float32),           # 4
    ])  # 80 + 40 + 4 + 4 = 128

    if vec.shape != (EMBED_DIM,):
        raise RuntimeError(f"speech_embed 内部维度错误: {vec.shape} != {EMBED_DIM}")

    # --- L2 归一化（零向量兜底：理论不可达，因为 log-mel 底噪非零） ---
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec = np.zeros(EMBED_DIM, dtype=np.float32)
        vec[0] = 1.0
    else:
        vec = vec / norm
    return vec.astype(np.float32)