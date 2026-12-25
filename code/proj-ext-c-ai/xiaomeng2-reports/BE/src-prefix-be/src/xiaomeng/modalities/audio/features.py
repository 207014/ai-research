# -*- coding: utf-8 -*-
"""
raw_acoustic_features.py —— 原始音频 → 声学特征（mel/F0/能量）。自包含，仅用于声学结构学习。
方法：短时傅里叶 → mel 三角滤波（log 幅度）；自相关法 F0；能量 = log RMS。
输出是原始声学描述，不是转写、词义或合成接口。

用法：
    from xiaomeng.modalities.audio.features import extract_features
    mel, f0, energy = extract_features(wav_np, sr)   # [T,80],[T],[T]
"""
import numpy as np

SR = 16000
N_FFT = 512
HOP = 160          # 10ms
N_MELS = 80
F_MIN = 0.0
F_MAX = 8000.0


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filter_bank(n_fft: int = N_FFT, sr: int = SR,
                    n_mels: int = N_MELS, fmin: float = F_MIN,
                    fmax: float = F_MAX) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    mel_min = _hz_to_mel(np.array([fmin]))[0]
    mel_max = _hz_to_mel(np.array([fmax]))[0]
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bin_pts = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    bank = np.zeros((n_mels, n_freqs))
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        for f in range(f_left, f_center):
            if f_center > f_left:
                bank[m - 1, f] = (f - f_left) / (f_center - f_left)
        for f in range(f_center, f_right):
            if f_right > f_center:
                bank[m - 1, f] = (f_right - f) / (f_right - f_center)
    return bank


def _stft_mag(audio: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """分帧加窗 → 幅度谱 [T, n_fft//2+1]。"""
    win = np.hanning(n_fft)
    n_frames = max(1, (len(audio) - n_fft) // hop + 1)
    frames = np.zeros((n_frames, n_fft))
    for t in range(n_frames):
        start = t * hop
        seg = audio[start:start + n_fft]
        frames[t, :len(seg)] = seg
    spec = np.abs(np.fft.rfft(frames * win, n=n_fft))
    return spec


def extract_mel(audio: np.ndarray, sr: int = SR,
                n_fft: int = N_FFT, hop: int = HOP,
                n_mels: int = N_MELS) -> np.ndarray:
    """幅度谱 → log mel 幅度 [T, n_mels]。"""
    bank = mel_filter_bank(n_fft, sr, n_mels)
    spec = _stft_mag(audio, n_fft, hop)          # [T, n_fft//2+1]
    mel = spec @ bank.T                           # [T, n_mels]
    mel = np.maximum(mel, 1e-10)
    return 20.0 * np.log10(mel)                   # log 幅度（dB）


def extract_f0(audio: np.ndarray, sr: int = SR,
               hop: int = HOP, f0_min: float = 60.0,
               f0_max: float = 600.0) -> np.ndarray:
    """自相关法基频 [T]。无声/清音段 → 0。"""
    frame_size = int(sr * 0.04)                  # 40ms 帧（基频估计更稳）
    n_frames = max(1, (len(audio) - frame_size) // hop + 1)
    f0 = np.zeros(n_frames, dtype=np.float64)
    min_lag = int(sr / f0_max)
    max_lag = int(sr / f0_min)
    for i in range(n_frames):
        start = i * hop
        frame = audio[start:start + frame_size]
        if len(frame) < frame_size:
            frame = np.pad(frame, (0, frame_size - len(frame)))
        auto = np.correlate(frame, frame, mode="same")
        mid = len(auto) // 2
        search = auto[mid + min_lag:mid + max_lag]
        if len(search) == 0:
            continue
        peak_idx = np.argmax(search)
        var = np.var(frame) + 1e-10
        conf = search[peak_idx] / var
        if conf > 0.1:                            # 阈值防噪声误判
            f0[i] = sr / (min_lag + peak_idx)
    return f0


def extract_energy(audio: np.ndarray, sr: int = SR, hop: int = HOP) -> np.ndarray:
    """帧能量（log RMS）[T]。"""
    frame_size = int(sr * 0.02)                  # 20ms
    n_frames = max(1, (len(audio) - frame_size) // hop + 1)
    e = np.zeros(n_frames)
    for i in range(n_frames):
        start = i * hop
        seg = audio[start:start + frame_size]
        if len(seg) == 0:
            continue
        rms = np.sqrt(np.mean(seg ** 2) + 1e-10)
        e[i] = 20.0 * np.log10(rms)
    return e


def extract_features(audio: np.ndarray, sr: int = SR):
    """一站式：返回 (mel, f0, energy)，帧数对齐。"""
    mel = extract_mel(audio, sr)
    f0 = extract_f0(audio, sr)
    energy = extract_energy(audio, sr)
    T = min(len(mel), len(f0), len(energy))
    return mel[:T], f0[:T], energy[:T]


def load_wav_mono(path: str, target_sr: int = SR) -> np.ndarray:
    """读 wav → 单声道 float32 [-1,1]，重采样到 target_sr。"""
    import wave
    import struct
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        n = wf.getnframes()
        sw = wf.getsampwidth()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"仅支持 16bit wav: {path} (sampwidth={sw})")
    n_samp = n * n_ch
    fmt = "<%dh" % n_samp
    data = struct.unpack(fmt, raw)
    audio = np.array(data, dtype=np.float32).reshape(-1, n_ch)
    if n_ch > 1:
        audio = audio.mean(axis=1)               # 转单声道
    audio = audio / 32768.0
    if sr != target_sr:
        # 线性重采样
        n_out = int(len(audio) * target_sr / sr)
        idx = np.linspace(0, len(audio) - 1, n_out)
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def test_features():
    """原始声学特征自测：合成 220Hz 音 → mel/F0/能量特征。"""
    t = np.arange(SR) / SR
    wav = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    mel, f0, energy = extract_features(wav)
    f0v = f0[f0 > 0]
    print(f"mel {mel.shape} f0 {f0.shape} energy {energy.shape}")
    print(f"f0 均值(有音段) = {f0v.mean():.1f} Hz (期望 ~220)")
    assert abs(f0v.mean() - 220) < 30, "F0 提取偏差过大"
    print("raw acoustic features self-test PASS")


if __name__ == "__main__":
    test_features()
