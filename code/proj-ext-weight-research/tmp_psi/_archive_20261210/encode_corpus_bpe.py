"""预编码中文语料 → BPE token ids bin（供 Rust GPU 训练）。
按训练白名单 approved_main_sources 读 jsonl，BPE 编码，存 int32 bin。
"""
import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab

ROOT = Path(r"D:\语料\四类预训练语料_最终整理\01_中文语料")
OUT = Path(r"C:\权重研究\reverse_35b\pretrain_ids.bin")
MAX_TOKENS = 200_000_000

voc = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
print("BPE vocab", voc.size, flush=True)

sources = [
    "01_基础语言主料/01_手写高质量中文",
    "01_基础语言主料/02_DeepSeek-V4.1-Flash中文语言",
    "01_基础语言主料/03_Qwen2中文表达",
    "01_基础语言主料/04_GPT-4中文指令表达",
    "01_基础语言主料/04_Qwen3-235B中文语言写作",
    "01_基础语言主料/05_GPT4o-Magpie中文语言表达",
    "01_基础语言主料/06_Qwen3-235B_中文指令表达",
    "01_基础语言主料/06_SmolTalk-Chinese自然语言",
    "01_基础语言主料/07_COIG-Writer人工校验中文创作",
    "01_基础语言主料/07_Qwen3-235B-Instruct-2507中文Chat",
    "01_基础语言主料/08_DeepSeek-V3.2-Exp中文语言",
    "01_基础语言主料/10_DeepSeek-V3-0324_GX中文语言",
    "01_基础语言主料/11_顶级模型中文写作锚点_Zhiyin",
    "01_基础语言主料/12_Chinese-Instruct_Firefly强教师中文",
    "01_基础语言主料/13_Kimi-K2.5_SmolTalkCN",
    "01_基础语言主料/14_GPT4o_LongWriter中文超长写作",
    "01_基础语言主料/15_COIG-Writer-2.0长文",
    "01_基础语言主料/18_CNewSum_原生现代中文长文",
    "01_基础语言主料/19_NaturalConv_原生中文多轮",
    "01_基础语言主料/20_人工中文核心增强_20261016/01_train",
    "01_基础语言主料/21_LCCC_自然社交多轮_强过滤/01_train",
    "01_基础语言主料/22_KdConv_知识驱动长多轮/01_train",
    "01_基础语言主料/23_FineWeb2-HQ_中文严格精选/01_train",
    "01_基础语言主料/24_ChineseWebText2.0-HQ_原生中文严格精选/01_train",
]

ids = []
total_chars = 0
for src in sources:
    d = ROOT / src
    if not d.exists():
        print("skip missing", src, flush=True)
        continue
    for f in sorted(d.glob("*.jsonl")):
        with f.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    text = json.loads(line)["text"]
                except Exception:
                    continue
                if not text:
                    continue
                ids.extend(voc.encode(text))
                total_chars += len(text)
        if len(ids) >= MAX_TOKENS:
            break
    print(src, "-> tokens", len(ids), flush=True)
    if len(ids) >= MAX_TOKENS:
        break

arr = np.array(ids[:MAX_TOKENS], dtype=np.int32)
arr.tofile(OUT)
print("saved", OUT, "tokens", len(arr), "chars", total_chars, flush=True)
