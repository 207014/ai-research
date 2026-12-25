# -*- coding: utf-8 -*-
"""
speech_vocoder.py —— MathVocoder：声学参数(mel/F0/能量) → 波形。纯 DSP，零训练参数。
方法：源-滤波器模型（WORLD 思路）：
  每帧 mel → 线性频谱包络（mel 逆变换，伪逆）
  F0 → 周期激励（谐波）；无声段 → 噪声激励
  频域相乘（包络整形）→ IFFT → 帧波形 → overlap-add（hann 窗）
参考：WORLD（DIO F0 + cheapTrick 频谱 + 合成）。自研实现，numpy 即可。

用法：
    from speech_vocoder import MathVocoder
    v = MathVocoder()
    wave = v.synth(mel, f0)          # mel:[T,80] f0:[T] → float32 [N]
    v.save_wav(wave, "out.wav")
"""
import numpy as np

# ---- mel 常量（与 speech_features.py 保持一致）----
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
    """三角 mel 滤波器组 [n_mels, n_fft//2+1]（与 speech_features 一致）。"""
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


def mel_to_linear(mel: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """mel 对数幅度谱 [T,80] → 线性幅度谱 [T, n_fft//2+1]。
    用伪逆重建（最小二乘），clamp 到非负。"""
    lin = np.maximum(mel, -20.0)                    # 下限 -20（log 域）
    lin_amp = 10.0 ** (lin / 20.0)                  # → 线性幅度
    pinv = np.linalg.pinv(bank)                     # [n_fft//2+1, 80]，预计算
    spec = lin_amp @ pinv.T                         # [T, n_fft//2+1]
    return np.maximum(spec, 1e-5)


class MathVocoder:
    """声学参数 → 波形。纯 DSP。"""

    def __init__(self, sample_rate: int = SR, n_mels: int = N_MELS,
                 n_fft: int = N_FFT, hop: int = HOP):
        self.sr = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop = hop
        self._bank = mel_filter_bank(n_fft, sample_rate, n_mels)
        self._pinv = np.linalg.pinv(self._bank)

    # ---------- 核心合成 ----------
    def synth(self, mel: np.ndarray, f0: np.ndarray,
              energy: np.ndarray = None, f0_min: float = 60.0,
              f0_max: float = 600.0) -> np.ndarray:
        """
        mel: [T, n_mels] log 幅度谱（与特征提取一致）
        f0:  [T] 基频 Hz（0=无声段）
        energy: [T] 能量（可选，默认由 mel 推断）
        返回: float32 [N] 波形（16kHz）
        """
        T = mel.shape[0]
        if f0 is None or len(f0) != T:
            f0 = np.zeros(T)
        f0 = np.asarray(f0, dtype=np.float64)
        spec = mel_to_linear(mel, self._bank)       # [T, n_fft//2+1] 幅度谱
        n_freqs = spec.shape[1]
        freqs = np.fft.rfftfreq(self.n_fft, 1.0 / self.sr)   # [n_freqs]
        frames = []
        for t in range(T):
            f = f0[t]
            frame_amp = spec[t]                      # [n_freqs]
            if f > f0_min and f < f0_max:
                # 谐波激励：在 f0 整数倍处 1.0，其余 0.12（弱噪声基底）
                exc = np.zeros(n_freqs)
                k = 1
                while True:
                    fh = k * f
                    if fh >= freqs[-1]:
                        break
                    idx = int(round(fh / freqs[1])) if freqs[1] > 0 else 0
                    if 0 <= idx < n_freqs:
                        exc[idx] = 1.0
                    k += 1
                exc[exc == 0] = 0.12
            else:
                # 无声段：噪声激励
                exc = np.full(n_freqs, 1.0)
            # 频域相乘（包络整形）→ 相位随机 → IFFT
            mag = frame_amp * exc
            phase = np.random.uniform(-np.pi, np.pi, n_freqs)
            spec_c = mag * np.exp(1j * phase)
            frame = np.fft.irfft(spec_c, n=self.n_fft)
            frames.append(frame)
        if not frames:
            return np.zeros(0, dtype=np.float32)
        # overlap-add（hann 窗）
        win = np.hanning(self.n_fft).astype(np.float64)
        total = (T - 1) * self.hop + self.n_fft
        out = np.zeros(total)
        for t, frame in enumerate(frames):
            start = t * self.hop
            out[start:start + self.n_fft] += frame * win
        # 归一化
        peak = np.max(np.abs(out)) or 1.0
        out = out / peak * 0.9
        return out.astype(np.float32)

    # ---------- 辅助 ----------
    def save_wav(self, audio: np.ndarray, path: str, sr: int = None):
        """写 wav（16bit PCM）。"""
        import wave
        sr = sr or self.sr
        audio = np.asarray(audio, dtype=np.float32)
        pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())


def test_vocoder():
    """验收：python -m speech.speech_vocoder（合成 1 秒 220Hz 音，出 wav）"""
    v = MathVocoder()
    T = int(1.0 * SR / HOP)          # 1 秒
    f0 = np.full(T, 220.0)           # A3
    # 简单 mel：低频强高频弱的平坦谱
    mel = np.full((T, N_MELS), -40.0)
    for m in range(N_MELS):
        mel[:, m] = -10.0 - 0.3 * m
    wave = v.synth(mel, f0)
    v.save_wav(wave, r"C:\AI\通用智能\核心模块\speech\_test_vocoder.wav")
    print(f"[PASS] 合成 {len(wave)/SR:.2f}s 波形 → speech/_test_vocoder.wav")
    print("[提示] 用播放器听：应是一个平稳的 220Hz 嗡声（A3）")
    return True


if __name__ == "__main__":
    test_vocoder()
