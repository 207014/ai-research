# -*- coding: utf-8 -*-
"""
build_hanzi_structure.py — M1 汉字四要素数据构建（认字层前置，中文能力全景方案）

数据源（全部本地，已就绪）:
  - word.json            : 16142 字，pinyin 100%（带调字母）、radicals 44%（简体部首）
  - Unihan_IRGSources.txt: kRSUnicode 102998 字（康熙编号.余笔）；N.0 行 = 214 康熙部首字
  - cjkvi ids（可选，未来）: 结构/声旁完整版（当前降级: 结构=SINGLE, 声旁=<PHO0>）

输出:
  - hanzi_structure.json : 每字 {char,pinyin,init,final,tone,radical,radical_kangxi,
                              radical_conf,structure,phonetic,pho_conf,strokes,confidence}
  - radical_token_list.json: 部首 token 表（257 native + Unihan 补充，去重）
  - 覆盖率报告（每要素 % + 置信度分布）

用法（纯 Python 无 torch）:
  dm_venv\Scripts\python build_hanzi_structure.py
"""
import json
import os
import re
import sys
from typing import Dict, List, Tuple

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── 路径 ──
DATA_DIR = r"C:\AI\DeepSeek harness\09_临时\chinese-xinhua\data"
WORD_JSON = os.path.join(DATA_DIR, "word.json")
UNIHAN_IRG = os.path.join(DATA_DIR, "unihan", "Unihan_IRGSources.txt")
OUT_DIR = r"C:\AI\通用智能\核心模块\speech"
OUT_STRUCT = os.path.join(OUT_DIR, "hanzi_structure.json")
OUT_RADICALS = os.path.join(OUT_DIR, "radical_token_list.json")

# ═══════════════════════════════════════════════════════════════════
# 拼音拆解（带调字母 → 声母/韵母/声调；四态归一化：带调/ASCII数字调/无调/方言）
# ═══════════════════════════════════════════════════════════════════
TONED_MAP = {}
for base, chars in {"a": "āáǎà", "e": "ēéěè", "i": "īíǐì",
                    "o": "ōóǒò", "u": "ūúǔù", "v": "ǖǘǚǜ"}.items():
    for i, ch in enumerate(chars, 1):
        TONED_MAP[ch] = (base, i)
TONED_MAP["ü"] = ("v", 5)     # ü 无调号 → 轻声兜底
TONED_MAP["ê"] = ("e", 5)
STRIP = {ch: base for base, chars in {
    "a": "āáǎà", "e": "ēéěè", "i": "īíǐì", "o": "ōóǒò", "u": "ūúǔù", "v": "ǖǘǚǜ"}.items()
    for ch in chars}
STRIP["ü"] = "v"

INITS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
         "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"]
INITS_SORTED = sorted(INITS, key=len, reverse=True)
# 零声母还原（yi→i, wu→u, yu→ü, ju/qu/xu 的 u→ü）
ZERO_INIT = {"yi": "i", "yin": "in", "ying": "ing", "yu": "v", "yue": "ve",
             "yuan": "van", "yun": "vn", "ye": "ie", "ya": "ia", "yan": "ian",
             "yang": "iang", "yao": "iao", "you": "iou", "yong": "iong",
             "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "uei",
             "wan": "uan", "wen": "uen", "wang": "uang", "weng": "ueng"}
JQX_U = {"ju": "jv", "qu": "qv", "xu": "xv", "jue": "jve", "que": "qve",
         "xue": "xve", "juan": "jvan", "quan": "qvan", "xuan": "xvan",
         "jun": "jvn", "qun": "qvn", "xun": "xvn"}
# 标准普通话韵母白名单（《汉语拼音方案》39 韵母；方言/域外注音一律降级空位）
STANDARD_FINALS = {
    "a", "o", "e", "i", "u", "v",
    "ai", "ei", "ui", "ao", "ou", "iu", "ie", "ve", "er",
    "an", "en", "in", "un", "vn",
    "ang", "eng", "ing", "ong",
    "ia", "ua", "uo", "ian", "uan", "iang", "uang", "iong",
    "iao", "uai", "van", "uen", "ve",
}


def split_pinyin(pinyin: str) -> Tuple[str, str, int]:
    """带调/数字调/无调拼音 → (声母, 韵母, 声调)。
    返回空串表示该位缺失（方言/异常注音，由调用方降级）。"""
    p = pinyin.strip()
    if not p:
        return "", "", 0
    # 四态归一化 → (plain, tone)
    tone = 0
    plain_chars = []
    for ch in p:
        if ch in TONED_MAP:
            base, t = TONED_MAP[ch]
            plain_chars.append(base)
            tone = t if tone == 0 else tone
        elif ch.isalpha():
            plain_chars.append(ch)
    plain = "".join(plain_chars).lower()
    plain = plain.replace("ɡ", "g")      # U+0261 script g → ASCII g（字典脏数据归一）
    # ASCII 数字调（bei0/lou0/diu1 等）
    m = re.search(r"(\d)$", p)
    if m and not tone:
        tone = int(m.group(1))
        if tone == 0:
            tone = 5          # 0 调号 → 轻声
    if not tone:
        tone = 5              # 无调 → 轻声兜底
    if not plain:
        return "", "", 0
    # 零声母还原（ju/qu/xu → jv/qv/xv）
    for k, v in JQX_U.items():
        if plain.startswith(k):
            plain = v + plain[len(k):]
            break
    if plain in ZERO_INIT:
        return "", ZERO_INIT[plain], tone
    # 声母最长匹配
    init = ""
    for cand in INITS_SORTED:
        if plain.startswith(cand) and len(plain) > len(cand):
            init = cand
            break
    final = plain[len(init):]
    if not final:
        return "", "", 0        # 无韵母（异常）
    # 韵母白名单：只保留标准普通话韵母（方言/域外注音 → 空位降级）
    if final not in STANDARD_FINALS:
        return "", "", 0
    return init, final, tone


# ═══════════════════════════════════════════════════════════════════
# 部首：word.json native + Unihan kRSUnicode 补全
# ═══════════════════════════════════════════════════════════════════
def load_unihan_krs(path: str) -> Dict[int, str]:
    """解析 Unihan_IRGSources.txt 的 kRSUnicode 字段 → {codepoint: "编号.余笔"}"""
    krs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"U\+([0-9A-F]+)\s+kRSUnicode\s+(\S+)", line)
            if m:
                krs[int(m.group(1), 16)] = m.group(2)
    return krs


def build_kangxi_chars(krs: Dict[int, str]) -> Dict[int, str]:
    """kRSUnicode 值 = N.0 的行 → {康熙编号: 部首字}（214 个，整字即部首）"""
    mapping = {}
    for cp, v in krs.items():
        m = re.match(r"^(\d+)\.0$", v)
        if m:
            mapping.setdefault(int(m.group(1)), chr(cp))
    return mapping


def normalize_radical(rad: str) -> str:
    """部首归一化：全角/变体 → 常用简体（保守：原样返回，扩展时加表）"""
    return rad.strip()


# ═══════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════
def build_all() -> dict:
    # 1. 加载 word.json
    words = json.load(open(WORD_JSON, encoding="utf-8"))
    print(f"word.json 条目: {len(words)}")

    # 2. 加载 Unihan
    krs = load_unihan_krs(UNIHAN_IRG)
    kangxi_chars = build_kangxi_chars(krs)
    print(f"Unihan kRSUnicode: {len(krs)} 字 | 康熙部首字: {len(kangxi_chars)}/214")

    # 3. 逐字构建
    records = []
    stats = {"pinyin": 0, "radical": 0, "structure": 0, "phonetic": 0}
    rad_set = set()          # 全部部首（简体）
    for w in words:
        ch = w["word"]
        if len(ch) != 1:
            continue          # 跳过多字符脏数据
        # 拼音
        pinyin = w.get("pinyin", "")
        init, final, tone = split_pinyin(pinyin)
        has_py = bool(init or final)
        if has_py:
            stats["pinyin"] += 1
        # 部首：native 优先，Unihan 补缺
        native_rad = w.get("radicals", "").strip()
        radical = normalize_radical(native_rad) if native_rad else ""
        rad_conf = "native" if radical else ""
        rad_kangxi = 0
        if not radical and ord(ch) in krs:
            val = krs[ord(ch)]
            m = re.match(r"^(\d+)", val)
            if m:
                n = int(m.group(1))
                rad_kangxi = n
                if n in kangxi_chars:
                    radical = kangxi_chars[n]
                    rad_conf = "unihan"
                else:
                    radical = ""
                    rad_conf = "unihan_missing_char"
        if radical:
            stats["radical"] += 1
            rad_set.add(radical)
        # 结构：降级 SINGLE（cjkvi ids 到位后补全）
        structure = "SI"
        if structure:
            stats["structure"] += 1
        # 声旁：降级 <PHO0>（cjkvi ids 到位后补全）
        phonetic = "<PHO0>"
        pho_conf = "none"
        if phonetic != "<PHO0>":
            stats["phonetic"] += 1
        # 笔画
        strokes = 0
        try:
            strokes = int(w.get("strokes", 0) or 0)
        except (ValueError, TypeError):
            strokes = 0
        records.append({
            "char": ch,
            "pinyin": pinyin,
            "init": init,
            "final": final,
            "tone": tone,
            "radical": radical,
            "radical_kangxi": rad_kangxi,
            "radical_conf": rad_conf,
            "structure": structure,
            "phonetic": phonetic,
            "pho_conf": pho_conf,
            "strokes": strokes,
            "confidence": "high" if (has_py and radical) else "low",
        })

    # 4. 落盘
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_STRUCT, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    rad_list = sorted(rad_set)
    with open(OUT_RADICALS, "w", encoding="utf-8") as f:
        json.dump({"radicals": rad_list, "count": len(rad_list)}, f,
                  ensure_ascii=False, indent=1)

    # 5. 覆盖率报告
    n = len(records)
    print(f"\n=== M1 覆盖率报告 ===")
    print(f"有效记录: {n}")
    for k, v in stats.items():
        print(f"  {k}: {v}/{n} ({v/n*100:.1f}%)")
    print(f"  部首 token 表: {len(rad_list)} 类")
    print(f"  拼音拆分: 声母 {len(set(r['init'] for r in records if r['init']))} 类, "
          f"韵母 {len(set(r['final'] for r in records if r['final']))} 类, "
          f"声调 {len(set(r['tone'] for r in records if r['tone']))} 类")
    print(f"  结构: {len(set(r['structure'] for r in records))} 类（降级 SINGLE）")
    print(f"  声旁: {len(set(r['phonetic'] for r in records if r['phonetic'] != '<PHO0>'))} 类（降级空位）")
    print(f"\n输出: {OUT_STRUCT} + {OUT_RADICALS}")
    return {"records": n, "stats": stats, "radicals": len(rad_list)}


if __name__ == "__main__":
    build_all()
    print("DONE")
