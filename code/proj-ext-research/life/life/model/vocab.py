"""词表与流格式。

一拍两格：外界格（类型 token + 内容 + <止>，若干项）→ <自> → 自己格（模式 token + 内容 + <止>）。
单位（句）在 。！？；换行 <止> <自> 或满 unit_cap 处结束；来源 = 当前类型/模式 token。
"""
import collections
import json
import re
from pathlib import Path

SPECIALS = (["<pad>", "<unk>", "<外>", "<体>", "<果>", "<时>", "<空>", "<自>", "<说>", "<静>", "<想>", "<动>",
             "<睡>", "<止>"] + [f"<等{k}>" for k in range(8)] + [f"<Δ{k}>" for k in range(8)])
N_SPECIAL = len(SPECIALS)
SPECIAL_ID = {s: i for i, s in enumerate(SPECIALS)}
PAD, UNK = 0, 1

# 来源编码（存进库的 source 字节）
SRC_WORLD, SRC_SAID, SRC_THOUGHT, SRC_BODY, SRC_RESULT, SRC_ACT, SRC_TIME, SRC_EMPTY, SRC_SILENT, SRC_SLEEP, SRC_WAIT = range(11)
_SRC_OF = {"<外>": SRC_WORLD, "<体>": SRC_BODY, "<果>": SRC_RESULT, "<时>": SRC_TIME, "<空>": SRC_EMPTY,
           "<说>": SRC_SAID, "<想>": SRC_THOUGHT, "<动>": SRC_ACT, "<静>": SRC_SILENT, "<睡>": SRC_SLEEP}
for _k in range(8):
    _SRC_OF[f"<等{_k}>"] = SRC_WAIT
SRC_OF_ID = {SPECIAL_ID[k]: v for k, v in _SRC_OF.items()}

TYPE_IDS = [SPECIAL_ID[k] for k in ("<外>", "<体>", "<果>", "<时>", "<空>")]
MODE_IDS = [SPECIAL_ID[k] for k in ("<说>", "<静>", "<想>", "<动>", "<睡>")] + [SPECIAL_ID[f"<等{k}>"] for k in range(8)]
STOP, SELF = SPECIAL_ID["<止>"], SPECIAL_ID["<自>"]
LOW_WEIGHT = {SPECIAL_ID[k] for k in ("<静>", "<空>", "<止>", "<自>")} | {SPECIAL_ID[f"<等{k}>"] for k in range(8)}
END_CHARS = "。！？；\n"
BYTE0 = N_SPECIAL                      # 256 个字节回退 token 紧跟特殊 token
FIRST_CHAR = N_SPECIAL + 256


class Vocab:
    def __init__(self, chars):
        self.chars = list(chars)
        self.c2i = {c: FIRST_CHAR + i for i, c in enumerate(self.chars)}
        self.size = FIRST_CHAR + len(self.chars)
        self.end_ids = {self.c2i[c] for c in END_CHARS if c in self.c2i} | {STOP, SELF}

    @classmethod
    def build(cls, text, size):
        cnt = collections.Counter(text)
        keep = [c for c, _ in cnt.most_common(size - FIRST_CHAR)]
        for c in END_CHARS:               # 句末符号必须在表里
            if c not in keep:
                keep.append(c)
        return cls(keep[: max(size - FIRST_CHAR, len(END_CHARS))])

    def encode(self, text):
        out = []
        for ch in text:
            i = self.c2i.get(ch)
            if i is None:
                out.extend(BYTE0 + b for b in ch.encode("utf-8"))
            else:
                out.append(i)
        return out

    def decode(self, ids):
        out, buf = [], bytearray()

        def flush():
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()
        for i in ids:
            i = int(i)
            if BYTE0 <= i < FIRST_CHAR:
                buf.append(i - BYTE0)
                continue
            flush()
            out.append(SPECIALS[i] if i < N_SPECIAL else (self.chars[i - FIRST_CHAR] if i - FIRST_CHAR < len(self.chars) else "�"))
        flush()
        return "".join(out)

    def spec(self, name):
        return SPECIAL_ID[name]


def is_content(i):
    return i >= N_SPECIAL


class BPEVocab:
    """BPE 词表（中文，1.58 字/token），与 Vocab 同接口：encode/decode/size/end_ids。
    特殊 token 与 256 个字节回退的 id 位置与 Vocab 完全相同（模型层零改动）；BPE token 从 FIRST_CHAR 起编号。
    句末符号在分词器预切分时保证永远单独成 token，所以 end_ids 仍然精确。表外的字走字节回退，永不吞字。
    encode：先按特殊 token 字面量（<外>、<止>…）切段，段内用分词器，特殊 token 单独成 id。"""

    _SPECIAL_RE = re.compile("(" + "|".join(re.escape(s) for s in sorted(SPECIALS, key=len, reverse=True)) + ")")

    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.t2i = {t: FIRST_CHAR + i for i, t in enumerate(self.tokens)}
        self.size = FIRST_CHAR + len(self.tokens)
        self.end_ids = {self.t2i[c] for c in END_CHARS if c in self.t2i} | {STOP, SELF}
        self.chars = self.tokens                           # save_vocab/load_vocab 走 chars 字段
        self.tk = None                                      # 惰性：load 时注入 tokenizers.Tokenizer

    @classmethod
    def from_file(cls, path):
        from tokenizers import Tokenizer                      # 惰性：只有用 BPE 词表时才需要这个依赖
        d = json.load(open(path, encoding="utf-8"))
        v = cls(d["tokens"])
        v.tk = Tokenizer.from_file(str(Path(path).with_name("bpe.json")))
        return v

    def spec(self, name):
        return SPECIAL_ID[name]

    def encode(self, text):
        """先按特殊 token 切段；段内：逐 token 走分词器，分词器给出 <unk> 的（GB2312 外的字）用原始文本对应位置字节回退。
        tokenizers 的 BPE 对表外字只给 <unk>、丢原字——所以用 offset_tracking 拿回原文。"""
        assert self.tk is not None, "BPEVocab 需要注入分词器（from_file 或手动设 .tk）"
        out = []
        for seg in self._SPECIAL_RE.split(text):
            if not seg:
                continue
            sid = SPECIAL_ID.get(seg)
            if sid is not None:
                out.append(sid)
                continue
            enc = self.tk.encode(seg)
            for t, (a, b) in zip(enc.tokens, enc.offsets):
                i = self.t2i.get(t)
                if i is not None:
                    out.append(i)
                else:                                      # <unk>：原字不在 GB2312 → 按原文的字节回退
                    out.extend(BYTE0 + c for c in seg[a:b].encode("utf-8"))
        return out

    def decode(self, ids):
        out, buf = [], bytearray()

        def flush():
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()
        for i in ids:
            i = int(i)
            if BYTE0 <= i < FIRST_CHAR:
                buf.append(i - BYTE0)
                continue
            flush()
            out.append(SPECIALS[i] if i < N_SPECIAL else (self.tokens[i - FIRST_CHAR] if i - FIRST_CHAR < len(self.tokens) else "�"))
        flush()
        return "".join(out)
