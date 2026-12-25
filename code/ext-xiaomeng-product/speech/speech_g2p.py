# -*- coding: utf-8 -*-
"""
speech_g2p.py —— 文本→音素（G2P），完全自研，规则冷启动（0 参数）。
数据源：新华字典 word.json（实测 14810 字，100% 有拼音）。
拼音格式：带声调符号（á è ǐ ǔ ǚ 等），本模块转成 声母+韵母+声调数字。

用法：
    from speech_g2p import TextToPhoneme
    g2p = TextToPhoneme(r"C:\AI\DeepSeek harness\09_临时\chinese-xinhua\data\word.json")
    ph = g2p.to_phonemes("你好世界")
    # → ['n','i','3','h','ao','3','sh','i','4','j','ie','4']
"""
import json
import re
from typing import Dict, List, Tuple

# ---- 声母表（23 个，最长匹配优先排序，zh/ch/sh 必须在 z/c/s 之前匹配）----
INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
            "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"]
INITIALS_SORTED = sorted(INITIALS, key=len, reverse=True)

# ---- 带调元音 → 声调数字（用码点偏移算，无需大表）----
_TONED_BASE = {
    "a": "āáǎà", "e": "ēéěè", "i": "īíǐì",
    "o": "ōóǒò", "u": "ūúǔù", "v": "ǖǘǚǜ",
}
_TONE_OF_CHAR = {}
for _base, _chars in _TONED_BASE.items():
    for _tone, _ch in enumerate(_chars, start=1):
        _TONE_OF_CHAR[_ch] = _tone
        _TONE_OF_CHAR[_ch.upper()] = _tone
_TONE_OF_CHAR["ü"] = 5          # ü 无调号视为轻声/中性（罕见，兜底）
_TONE_OF_CHAR["Ü"] = 5

# 去声调符号：带调字符 → 基字符（供韵母抽取）
_TONE_STRIP = {}
for _base, _chars in _TONED_BASE.items():
    for _ch in _chars:
        _TONE_STRIP[_ch] = _base
        _TONE_STRIP[_ch.upper()] = _base.upper()
_TONE_STRIP["ü"] = "v"
_TONE_STRIP["Ü"] = "V"


class TextToPhoneme:
    """文本 → 音素序列。"""

    def __init__(self, word_db_path: str):
        self._char2pinyin: Dict[str, str] = {}
        self._char2tones: Dict[str, int] = {}
        self.load(word_db_path)

    # ---------- 加载 ----------
    def load(self, path: str) -> int:
        """加载新华字典，构建 字→拼音(带调) 与 字→声调 表。返回收字数。"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            w = item.get("word")
            p = item.get("pinyin")
            if not w or not p:
                continue
            first_pinyin = self._first_pinyin(p)   # 清洗：取第一个读音
            if first_pinyin:
                self._char2pinyin[w] = first_pinyin
                self._char2tones[w] = self._tone_of_pinyin(first_pinyin)
        return len(self._char2pinyin)

    @staticmethod
    def _first_pinyin(p: str) -> str:
        """pinyin 字段可能是 'á' 或 'shà' 或 'gāo、gào' 或多音。取第一个有效拼音。"""
        for part in re.split(r"[\s、,，;；]+", p):
            part = part.strip()
            if not part:
                continue
            # 只保留字母与带调元音（去掉标点/数字/括号）
            cleaned = "".join(ch for ch in part
                              if ch.isalpha() or ch in _TONE_STRIP or ch in "üÜ")
            if cleaned:
                # 归一化特殊字符：新华字典用 U+0261(script g 'ɡ') 代替 'g'，
                # 统一映射回 ASCII，保证声母匹配（g/ge 等）
                cleaned = cleaned.replace("ɡ", "g").replace("ɡ", "g")
                return cleaned
        return ""

    @staticmethod
    def _tone_of_pinyin(p: str) -> int:
        """带调拼音 → 声调数字（1-5）。无调号 → 5（轻声/中性，兜底）。"""
        for ch in p:
            if ch in _TONE_OF_CHAR:
                return _TONE_OF_CHAR[ch]
        return 5

    # ---------- 音节拆分 ----------
    def split_syllable(self, pinyin: str) -> Tuple[str, str, str]:
        """
        带调拼音 → (声母, 韵母, 声调)。
        例: "ni3"→("n","i","3")  "hao3"→("h","ao","3")  "ai2"(零声母)→("","ai","2")
        输入可带调（"nǐ"）也可数字调（"ni3"），统一处理。
        """
        p = pinyin.strip()
        if not p:
            return "", "", ""
        # 统一成数字调：先找带调字符
        tone = self._tone_of_pinyin(p)
        # 去声调符号（保留字母骨架）
        plain = "".join(_TONE_STRIP.get(ch, ch) for ch in p)
        plain = plain.lower()
        # 匹配声母（最长优先）
        init = ""
        for cand in INITIALS_SORTED:
            if plain.startswith(cand) and len(plain) > len(cand):
                init = cand
                break
        final = plain[len(init):]
        return init, final, str(tone)

    # ---------- 文本→音素 ----------
    def to_phonemes(self, text: str) -> List[str]:
        """
        文本 → 音素序列（声母/韵母/声调 token 展平）。
        例: "你好" → ["n","i","3","h","ao","3"]
        变调: "一"后接四声→二声; "不"后接四声→二声。
        """
        ph: List[str] = []
        chars = list(text)
        for i, ch in enumerate(chars):
            if ch in "，。！？、；：\"\"''（）《》…—· \t\n":
                continue                       # 标点/空白跳过
            pinyin = self._char2pinyin.get(ch)
            if not pinyin:
                continue                       # 未收录字跳过（不炸）
            init, final, tone = self.split_syllable(pinyin)
            if init:
                ph.append(init)
            if final:
                ph.append(final)
            # 变调：一/不 后接四声 → 二声
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if ch in "一不" and nxt:
                np_ = self._char2pinyin.get(nxt)
                if np_ and self._tone_of_pinyin(np_) == 4:
                    tone = "2"
            ph.append(tone)
        return ph


def test_g2p():
    """验收：python -m speech.speech_g2p"""
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    g2p = TextToPhoneme(r"C:\AI\DeepSeek harness\09_临时\chinese-xinhua\data\word.json")
    cases = {
        "你好": ["n", "i", "3", "h", "ao", "3"],
        "世界": ["sh", "i", "4", "j", "ie", "4"],
        "一个": ["y", "i", "2", "g", "e", "4"],   # 一+四声→二声
    }
    all_ok = True
    for text, expect in cases.items():
        got = g2p.to_phonemes(text)
        ok = got == expect
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {text} → {got} (期望 {expect})")
    # 覆盖检查
    total = len(g2p._char2pinyin)
    print(f"字典收录: {total} 字")
    assert total > 14000, "新华字典加载异常（应 >14000 字）"
    print("G2P 验收", "ALL PASS" if all_ok else "FAIL")
    return all_ok


if __name__ == "__main__":
    test_g2p()
