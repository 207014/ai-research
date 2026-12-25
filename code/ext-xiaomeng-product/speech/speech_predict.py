# -*- coding: utf-8 -*-
"""
speech_predict.py —— 推理封装：文本 → 波形。供 voice_express（S4）调用。
懒加载：首次调用才加载模型（不拖慢主进程启动）。
接口与 TTSManager.synthesize(text, emotion, mood) 对齐（返回 np.ndarray）。

用法：
    from speech.speech_predict import SpeechSynthesizer
    syn = SpeechSynthesizer()
    audio = syn.synthesize("你好世界", emotion="calm", mood=0.0)  # float32 [N]
"""
import os
import threading

import numpy as np

_BASE = r"C:\AI\通用智能\核心模块"
_G2P_PATH = r"C:\AI\DeepSeek harness\09_临时\chinese-xinhua\data\word.json"
_CKPT_PATH = r"C:\AI\通用智能\models\lang_model\speech_head.pt"


class SpeechSynthesizer:
    """自研语音合成器（G2P + SpeechHead + MathVocoder）。"""

    def __init__(self, ckpt_path: str = _CKPT_PATH):
        self.ckpt_path = ckpt_path
        self._lock = threading.Lock()
        self._g2p = None
        self._head = None
        self._vocoder = None
        self._phoneme_list = None
        self._ready = False

    def available(self) -> bool:
        return os.path.exists(self.ckpt_path)

    def _ensure_loaded(self):
        """懒加载（线程安全）。"""
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            import torch
            from speech.speech_g2p import TextToPhoneme
            from speech.speech_head import SpeechHead
            from speech.speech_vocoder import MathVocoder
            self._g2p = TextToPhoneme(_G2P_PATH)
            ckpt = torch.load(self.ckpt_path, map_location="cpu")
            self._phoneme_list = ckpt["phoneme_list"]
            self._head = SpeechHead(phoneme_vocab_size=len(self._phoneme_list))
            self._head.load_state_dict(ckpt["state_dict"])
            self._head.eval()
            self._vocoder = MathVocoder()
            self._ready = True

    def synthesize(self, text: str, emotion: str = "calm",
                   mood: float = 0.0) -> np.ndarray:
        """
        文本 → 波形 float32 [N]（16kHz）。
        未训练（无 ckpt）时：返回 None（调用方回退）。
        """
        if not self.available():
            return None
        self._ensure_loaded()
        import torch
        phoneme_list = self._phoneme_list
        pid = {p: i for i, p in enumerate(phoneme_list)}
        ph = self._g2p.to_phonemes(text)[:200]
        ids = [pid.get(p, pid["[UNK]"]) for p in ph]
        ids = ids + [0] * (200 - len(ids))
        ids_t = torch.tensor([ids])
        with torch.no_grad():
            out = self._head(ids_t, None)
        dur = torch.exp(out["duration"][0]).numpy()
        dur = np.maximum(dur, 1).astype(int)
        total = int(dur.sum())
        mel = np.repeat(out["mel"][0].numpy(), dur, axis=0)[:total]
        f0 = np.exp(np.repeat(out["pitch"][0].numpy(), dur, axis=0))[:total]
        f0[f0 < 60] = 0.0
        wave = self._vocoder.synth(mel, f0)
        return wave.astype(np.float32)


def test_predict():
    """验收：python -m speech.speech_predict（需先训练出 speech_head.pt）"""
    syn = SpeechSynthesizer()
    if not syn.available():
        print("[SKIP] 尚无 speech_head.pt，先跑 S2 训练")
        return True
    audio = syn.synthesize("你好世界")
    print(f"[PASS] 合成 {len(audio)} 样本 ({len(audio)/16000:.2f}s)")
    return True


if __name__ == "__main__":
    test_predict()
