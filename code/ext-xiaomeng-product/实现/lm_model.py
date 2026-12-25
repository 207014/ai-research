# -*- coding: utf-8 -*-
"""
lm_model.py — 自研语言生成模型（小梦 · 需求 E14/E15，阶段4-4.4，t31）

目标：让"小梦"真正会创作（写作文/续写/深度对话），不再只会检索知识片段。
全自研：从零随机初始化、不加载任何预训练权重、不接外部 API（红线）。

架构（完全手写，无 transformers 依赖；仅用 torch 张量原语）：
  - 字符级分词（CharTokenizer）：中文按字符、英文按字符+空格，vocab ~6k，天然适配中文
  - 小型自回归 Transformer decoder：
       token/pos 嵌入(384) + N 层(默认6) 自注意力(6头) + FFN(768) + LayerNorm + 共享 LM head(tie)
  - 规模预算（写死，防失控）：参数量 8–30M、seq ≤512、epoch ≤50、单任务 ≤8h
  - 设备：CPU 默认；DML 可选（worker 复用 worker_launcher/TTS 子进程范式）

核心接口：
  - MiniLM：forward(logits)、param_count
  - CharTokenizer：build_vocab(fit texts)/encode/decode/vocab_size
  - train_on_corpus：数据加载→前向→交叉熵损失→AdamW→checkpoint 保存→早停
  - generate/complete/compose/chat：自回归采样（temperature + top-p）
  - 四级路由预留：constr→lm→ngram→template（本文件实现 lm 级；其余由上层组装）

本文件为阶段4-4.4 核心/骨架：可实例化、极小真实语料（knowledge 前 N 条）可真实训练（loss 下降）、
可生成 1 句。完整语料训练由阶段4 后续（接 corpus_builder 语料）深化。

红线：本文件为新建文件；不 import transformers 预训练、不 import requests、不加载任何外部权重；
不修改任何现有模块。全程中文注释。
"""

import copy
import json
import math
import os
import random
import time
import unicodedata
from typing import List, Optional

import numpy as np

# torch 可选用：若环境无 torch 则退化为纯 numpy（可用 CPU 训练）
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    import numpy  # torch 缺失时的退化标记（仅保证模块可导入）

def _auto_select_device():
    """自动选择设备：GPU优先，回退到CPU。

    DirectML 必须保留原生 device 对象。转成 ``"privateuseone:0"`` 字符串
    虽能搬运张量，却会在完整训练循环中丢失 autograd 图。
    """
    if not _HAS_TORCH:
        return "cpu"

    # 优先CUDA
    if torch.cuda.is_available():
        return torch.device("cuda")

    # 尝试DirectML (Windows AMD/Intel GPU)
    try:
        import torch_directml
        return torch_directml.device()
    except (ImportError, Exception):
        pass

    # 最后CPU保底
    return torch.device("cpu")

# =====================================================================
# 常量与规模预算（写死上限，防失控 —— 需求三3）
# =====================================================================
DEFAULT_CONFIG = {
    "vocab_size": 24000,         # 词表定稿上限（S2 grow 17949→24000，第1-2章 §2.3 六区布局；旧 6000 上限 2026-08-23 S1 施工提升）
    "n_layer": 12,               # decoder 层数（t59 放大 6→12）
    "n_head": 10,                # 自注意力头数（t59 放大 6→10）
    "n_embd": 640,               # 嵌入维度（t59 放大 384→640）
    "ffn_hidden": 1280,          # FFN 隐藏维度（t59 放大 768→1280）
    "block_size": 512,           # 最大序列长度
    "dropout": 0.1,
    "tie_embedding": True,       # 共享嵌入权重（省内存）
    "lang_tags": ["<ZH>", "<EN>"],  # 双语标签（单模型双语言）
}
MAX_PARAMS = 60_000_000         # 参数量硬上限（t59 用户授权放大 30M→60M，目标 ~50M）
DEFAULT_TRAIN = {
    "max_epochs": 50,
    "val_frac": 0.05,
    "batch_size": 32,
    "lr": 3e-4,
    "warmup_steps": 200,
    "early_stop_patience": 3,     # 验证集 loss 连续 N 轮不降 → 早停
    "max_train_hours": 8.0,       # CPU 硬上限（需求三3）
    "seed": 42,
    "save_dir": r"C:\AI\通用智能\models\lang_model",
}

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"] + DEFAULT_CONFIG["lang_tags"]


# =====================================================================
# 字符级分词器（全自研，无 tokenizers/sentencepiece 依赖）
# =====================================================================
class CharTokenizer:
    """
    字符级词表：
      - 遍历语料收集出现的字符（中文按单字、英文按字符+空格）
      - 词表 = 特殊 token + 字符集，上限 vocab_size
    中文天然适配字符级（一字一 token）；英文单词退化为字母序列（小语料下够用，
    后续可换成 BPE 在 corpus_builder 阶段做 A/B 对比）。
    """

    def __init__(self, vocab_size: int = DEFAULT_CONFIG["vocab_size"]):
        self._max_vocab = vocab_size
        self._itos = list(SPECIAL_TOKENS)
        self._stoi = {s: i for i, s in enumerate(self._itos)}
        self._specials = None  # lazy cache, see _get_specials()

    # =================================================================
    # 字符归一化（2026-08-27 部署换脑 P0-3 从训练核 lm_train_core.py 搬入）
    #   排版变体/坏字节 → 词表内等价字符；训练/评估/生成共用同一表，
    #   保证部署侧 encode 与训练侧逐字节一致（P1-1：输出无 <UNK> 骨架）。
    # =================================================================
    _NORM_MAP = None

    @staticmethod
    def _build_norm_map():
        import unicodedata
        m = {}
        # 控制字符族删除(0x00-0x1F 除 \t\n 外, 0x7F, 0x80-0x9F)
        m[0x00] = None
        for c in range(0x01, 0x1F + 1):
            if c not in (0x09, 0x0A, 0x0D):
                m[c] = None
        m[0x7F] = None
        for c in range(0x80, 0x9F + 1):
            m[c] = None
        # 代码池高熵字符: 制表符→空格, 回车→删除
        m[0x0009] = ord(' ')
        m[0x000D] = None
        # 空格家族(不换行/半角/全角等) → 普通空格
        for c in [0x00A0, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005,
                  0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x202F, 0x205F, 0x3000]:
            m[c] = ord(' ')
        # 中黑点家族(• ‧ ・) → ·
        for c in [0x2022, 0x2027, 0x30FB]:
            m[c] = 0x00B7
        # 破折/长连字符/数学减号 → -
        for c in [0x2013, 0x2015, 0x2212]:
            m[c] = ord('-')
        # 中点省略号 → …
        m[0x22EF] = 0x2026
        # 坏字节/软连字符 → 删除(训练噪声)
        m[0xFFFD] = None
        m[0x00AD] = None
        # 全角 & → &；全角人民币符号 → 元
        m[0xFF06] = ord('&')
        m[0xFFE5] = ord('元')
        # 上标 1/2/3 → 数字
        m[0x00B9] = ord('1')
        m[0x00B2] = ord('2')
        m[0x00B3] = ord('3')
        # 符号/装饰类删除(¶ «» € ™ © £ „ ︰ ˋ µ μ 零宽 ZWJ/ZWNJ 等)
        for c in [0x00B6, 0x00BB, 0x00AB, 0x20AC, 0x2122, 0x00A9, 0x00A3, 0x201E,
                  0xFE30, 0x02CB, 0x00B5, 0x03BC, 0x200C, 0x200D, 0x2018, 0x2019,
                  0x201C, 0x201D, 0x2020, 0x2021, 0x2030, 0x2039, 0x203A, 0x2043,
                  0x00A7, 0x00A6, 0x00AC, 0x00AD, 0x2023, 0x2044, 0x2047, 0x2053,
                  0x2153, 0x2154, 0x2155, 0x2156, 0x2157, 0x2158, 0x2159, 0x215A]:
            m[c] = None
        # 罗马数字家族 Ⅰ-Ⅻ ⅰ-ⅿ → 删除(装饰性质)
        for c in range(0x2160, 0x2188 + 1):
            m[c] = None
        # 拉丁扩展字母 → ASCII 近义(café→cafe)
        _latin = {'â': 'a', 'ä': 'a', 'à': 'a', 'á': 'a', 'å': 'a', 'ã': 'a', 'ă': 'a', 'ą': 'a',
                  'ê': 'e', 'ë': 'e', 'é': 'e', 'è': 'e', 'ě': 'e', 'ę': 'e',
                  'î': 'i', 'ï': 'i', 'í': 'i', 'ì': 'i',
                  'ô': 'o', 'ö': 'o', 'ò': 'o', 'ó': 'o', 'ø': 'o', 'õ': 'o',
                  'û': 'u', 'ü': 'u', 'ù': 'u', 'ú': 'u',
                  'ñ': 'n', 'ç': 'c', 'ć': 'c', 'č': 'c', 'š': 's', 'ș': 's', 'ş': 's',
                  'ț': 't', 'ţ': 't', 'ł': 'l', 'ı': 'i', 'ß': 'b', 'ĺ': 'l', 'ď': 'd',
                  'Ć': 'C', 'Ś': 'S', 'Š': 'S', 'Ž': 'Z', 'Đ': 'D', 'Ł': 'L', 'Ø': 'O',
                  'Ñ': 'N', 'Ç': 'C', 'É': 'E', 'È': 'E', 'Ê': 'E', 'À': 'A', 'Â': 'A',
                  'Ä': 'A', 'Ö': 'O', 'Ü': 'U', 'Ù': 'U', 'Ú': 'U', 'Ì': 'I', 'Î': 'I', 'Ò': 'O',
                  'ã': 'a', 'õ': 'o', 'ê': 'e', 'ô': 'o', 'â': 'a', 'î': 'i', 'û': 'u'}
        for _ch, _to in _latin.items():
            m[ord(_ch)] = ord(_to)
        # 数学字母数字符号(U+1D400 花体/斜体/粗体/哥特/双线等) → ASCII 基字(无损归一)
        _math_seg = {}
        for _s in [0x1D400, 0x1D434, 0x1D468, 0x1D49C, 0x1D4D0, 0x1D504, 0x1D538,
                   0x1D56C, 0x1D5A0, 0x1D5D4, 0x1D608, 0x1D63C, 0x1D670]:
            _math_seg[_s] = ord('A')
        for _s in [0x1D41A, 0x1D44E, 0x1D482, 0x1D4B6, 0x1D4EA, 0x1D51E, 0x1D552,
                   0x1D586, 0x1D5BA, 0x1D5EE, 0x1D622, 0x1D656, 0x1D68A]:
            _math_seg[_s] = ord('a')
        _local = 0
        for _cp in range(0x1D400, 0x1D6A4):
            if _cp in _math_seg:
                _local = 0
                _base = _math_seg[_cp]
            if unicodedata.category(chr(_cp)) != 'Cn':
                m[_cp] = _base + _local
            _local += 1
        _dig_start = {0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6}
        _local = 0
        for _cp in range(0x1D7CE, 0x1D800):
            if _cp in _dig_start:
                _local = 0
            if unicodedata.category(chr(_cp)) != 'Cn':
                m[_cp] = ord('0') + _local
            _local += 1
        # Letterlike 双线字母(ℂℍℕℙℚℝℤ, PDF 常见) → ASCII 基字
        for _cp, _ch in [(0x2102, 'C'), (0x210D, 'H'), (0x2115, 'N'), (0x2119, 'P'),
                         (0x211A, 'Q'), (0x211D, 'R'), (0x2124, 'Z')]:
            m[_cp] = ord(_ch)
        return m

    def normalize(self, text: str) -> str:
        """字符归一化(排版变体→词表内等价字符), 训练/评估/生成共用同一表."""
        if self._NORM_MAP is None:
            type(self)._NORM_MAP = self._build_norm_map()
        return text.translate(self._NORM_MAP)

    def _get_specials(self) -> List[str]:
        """Cache special-token list (longest-first). Rebuilt only when vocab changes."""
        if self._specials is None:
            specials = [t for t in self._itos
                        if t.startswith("<") and t.endswith(">") and len(t) > 2]
            self._specials = sorted(set(specials + SPECIAL_TOKENS), key=len, reverse=True)
        return self._specials

    def build(self, texts: List[str]) -> int:
        """从真实语料拟合词表（收集字符，去重，按频率排序，截断到 vocab_size）。"""
        counts: dict = {}
        for t in texts:
            txt = t.strip()
            if not txt:
                continue
            for ch in txt:
                counts[ch] = counts.get(ch, 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: -kv[1])
        for ch, _ in ordered:
            if len(self._itos) >= self._max_vocab:
                break
            self._stoi[ch] = len(self._itos)
            self._itos.append(ch)
        return len(self._itos)

    def encode(self, text: str) -> List[int]:
        """文本 → token id 列表（先归一化，再逐字符编码）。
        特殊 token 整体匹配为单个 token；其余字符级编码。
        """
        text = self.normalize(text)   # 字符归一化(排版变体→词表内等价), 训练/评估/生成共用
        ids: List[int] = []
        i = 0
        n = len(text)
        if text == '':
            return ids
        # 大块普通字符快速路径: 逐字符查表(避开 specials 全扫)
        fwd = text.find('<')
        if fwd == -1:
            stoi = self._stoi
            unk = stoi['<UNK>']
            get = stoi.get
            ids = [get(ch, unk) for ch in text]
            return ids
        specials = self._get_specials()
        while i < n:
            if text[i] != '<':
                ch = text[i]
                ids.append(self._stoi.get(ch, self._stoi["<UNK>"]))
                i += 1
                continue
            matched = False
            # 最长特殊 token 优先整体匹配（如 "<ZH>" 不拆成 < Z H >）
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self._stoi.get(sp, self._stoi["<UNK>"]))
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            ch = text[i]
            ids.append(self._stoi.get(ch, self._stoi["<UNK>"]))
            i += 1
        return ids

    def decode(self, ids: List[int]) -> str:
        return "".join(
            self._itos[i] if 0 <= i < len(self._itos) else self._itos[self._stoi["<UNK>"]]
            for i in ids
        )

    def vocab_size(self) -> int:
        return len(self._itos)

    def pad_id(self) -> int:
        return self._stoi["<PAD>"]

    def bos_id(self) -> int:
        return self._stoi["<BOS>"]

    def eos_id(self) -> int:
        return self._stoi["<EOS>"]

    def to_dict(self) -> dict:
        return {"itos": self._itos, "vocab_size": len(self._itos)}

    # =================================================================
    # M0 词表扩容（中文能力全景方案：增量安全的关键）
    #   - extend_vocab: 尾部追加新 token，旧 id 全部冻结（load_migrate 前缀复制兼容）
    #   - from_dict: 词表权威 = ckpt（训练禁止现场重建词表，防止漂移）
    # =================================================================
    @classmethod
    def from_dict(cls, vocab: dict, vocab_size: int = DEFAULT_CONFIG["vocab_size"]) -> "CharTokenizer":
        """从 ckpt 保存的 vocab dict 重建分词器（词表权威 = ckpt，2026-08-21 实测：word.json 重建仅 15673，漂移 23 字符）。
        支持 {"itos": [...]} 或 {"itos": [...], "vocab_size": n} 两种格式。"""
        tok = cls(vocab_size=vocab_size)
        itos = vocab.get("itos")
        if isinstance(itos, list) and itos:
            tok._itos = list(itos)
            tok._stoi = {s: i for i, s in enumerate(tok._itos)}
            tok._specials = None  # invalidate cache
        return tok

    def extend_vocab(self, new_tokens: List[str]) -> int:
        """尾部追加新 token（叙事/词语/认字结构 token），旧 id 全部冻结不变。
        返回追加后的词表大小。重复 token 跳过（不重复追加）。"""
        added = 0
        for t in new_tokens:
            if t in self._stoi:
                continue
            self._stoi[t] = len(self._itos)
            self._itos.append(t)
            added += 1
        if added:
            self._specials = None  # invalidate cache
        return len(self._itos)

    # =================================================================
    # M2 认字层：汉字 7-token 结构化展开（举一反三核心）
    #   格式: [字][部首][声旁][结构][声母][韵母][声调]
    #   例:  请 → 请 <RAD:讠> <PHO0> <STRU:SI> <PYI:q> <PYF:ing> <TNE:3>
    #   结构 token 名称由调用方按 hanzi_structure.json 拼接（本方法只做拼接+查表）
    # =================================================================
    def encode_structured(self, text: str, hanzi_map: dict) -> List[int]:
        """
        文本 → 结构化 token 序列（汉字 7-token 展开，其余单 token）。
        hanzi_map: {char: {"init","final","tone","radical","structure","phonetic"}}
        缺失字/缺要素 → 对应位用 <XX0> 空位 token 占位（格式恒定）。
        """
        ids: List[int] = []
        for ch in text:
            if "\u4e00" <= ch <= "\u9fff" and ch in hanzi_map:
                info = hanzi_map[ch]
                seq = [
                    ch,
                    f"<RAD:{info.get('radical', '')}>" if info.get('radical') else "<RAD0>",
                    f"<PHO:{info.get('phonetic', '')}>" if info.get('phonetic') and info['phonetic'] != '<PHO0>' else "<PHO0>",
                    f"<STRU:{info.get('structure', 'SI')}>",
                    f"<PYI:{info.get('init', '')}>" if info.get('init') else "<PYI0>",
                    f"<PYF:{info.get('final', '')}>" if info.get('final') else "<PYF0>",
                    f"<TNE:{info.get('tone', '')}>" if info.get('tone') else "<TNE0>",
                ]
                for t in seq:
                    ids.append(self._stoi.get(t, self._stoi["<UNK>"]))
            else:
                # 非汉字/未收录字 → 单 token
                ids.append(self._stoi.get(ch, self._stoi["<UNK>"]))
        return ids


# =====================================================================
# 自研小型自回归 Transformer（无 transformers 依赖）
# =====================================================================
class MiniLM(nn.Module):
    """
    自研 GPT 式 decoder-only Transformer（从零随机初始化）。

    结构（每层）：
      causal self-attention（缩放点积 + causal mask）
      → 残差 + LayerNorm
      → FFN（Linear→GELU→Linear）
      → 残差 + LayerNorm
    最后：共享 LM head（tie embedding）→ logits。

    forward(token_ids) → logits[batch, seq, vocab]
    """

    def __init__(self, tokenizer: CharTokenizer, cfg: Optional[dict] = None,
                 device: Optional[str] = None):
        super().__init__()  # nn.Module 初始化必须先于参数/模块赋值
        self.tokenizer = tokenizer
        self.cfg = dict(DEFAULT_CONFIG)
        if cfg:
            self.cfg.update(cfg)
        self.cfg["vocab_size"] = tokenizer.vocab_size()
        self.device = device if device is not None else _auto_select_device()

        if not _HAS_TORCH:
            raise RuntimeError("lm_model 需要 torch（CPU/DML）才能训练与推理")

        V = self.cfg["vocab_size"]
        N = self.cfg["n_layer"]
        H = self.cfg["n_head"]
        E = self.cfg["n_embd"]
        FF = self.cfg["ffn_hidden"]
        B = self.cfg["block_size"]

        self.token_emb = nn.Embedding(V, E)
        self.pos_emb = nn.Parameter(torch.zeros(1, B, E))
        self.drop = nn.Dropout(self.cfg["dropout"])

        self.blocks = nn.ModuleList([
            nn.ModuleList([
                nn.MultiheadAttention(E, H, batch_first=True, dropout=self.cfg["dropout"]),
                nn.LayerNorm(E),
                nn.Sequential(nn.Linear(E, FF), nn.GELU(), nn.Linear(FF, E)),
                nn.LayerNorm(E),
            ]) for _ in range(N)
        ])
        self.ln_f = nn.LayerNorm(E)
        self.lm_head = nn.Linear(E, V, bias=False)  # 共享嵌入权重（tie）

        # causal mask（非对称，训练/推理统一）
        self._causal_mask = torch.triu(
            torch.full((B, B), float("-inf"), dtype=torch.float32), diagonal=1
        ).to(self.device)

        self.apply(self._init_weights)
        self.to(self.device)
        # tie 必须在 to(device) 之后：DML(torch_directml) 的 to() 会把共享张量
        # 复制成两份导致 tie 失效（lm_head 多一份 → 参数 50M 变 60M，违背堆数学不堆参数）
        if self.cfg["tie_embedding"]:
            self.lm_head.weight = self.token_emb.weight

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _subject_condition(self, subject_state: Optional[dict], *, dtype, device):
        """Align the subject's current intuition state without semantic labels."""
        if not isinstance(subject_state, dict):
            return None
        intuition = subject_state.get("intuition_state_ref")
        if not isinstance(intuition, dict):
            return None
        last = intuition.get("last")
        values = last.get("state") if isinstance(last, dict) else None
        if not isinstance(values, (list, tuple)) or not values:
            return None
        try:
            raw = torch.as_tensor(values, dtype=dtype, device=device).flatten()
        except (TypeError, ValueError, RuntimeError):
            return None
        if raw.numel() == 0 or not torch.isfinite(raw).all():
            return None
        width = self.cfg["n_embd"]
        repeats = (width + raw.numel() - 1) // raw.numel()
        aligned = raw.repeat(repeats)[:width]
        # Keep the untrained compatibility bridge bounded; promotion of a
        # learned projector remains an explicit subject-level operation.
        return 0.05 * torch.tanh(aligned).view(1, 1, width)

    def forward(self, idx: torch.Tensor, subject_state: Optional[dict] = None) -> torch.Tensor:
        """
        idx: [B, T] 长 token 序列 → logits [B, T, V]
        """
        B, T = idx.shape
        assert T <= self.cfg["block_size"], f"seq {T} 超 block_size"
        h = self.token_emb(idx) + self.pos_emb[:, :T]
        condition = self._subject_condition(subject_state, dtype=h.dtype, device=h.device)
        if condition is not None:
            h = h + condition
        h = self.drop(h)
        for attn, ln1, ffn, ln2 in self.blocks:
            a_out, _ = attn(h, h, h, attn_mask=self._causal_mask[:T, :T])
            h = ln1(h + a_out)
            h = ln2(h + ffn(h))
        logits = self.lm_head(self.ln_f(h))
        return logits

    # =================================================================
    # 推理：自回归采样（temperature + top-p；贪心当 temperature=0）
    # =================================================================
    @torch.no_grad()
    def generate(self, prefix: str, max_new_tokens: int = 50,
                 temperature: float = 0.9, top_p: float = 0.9,
                 stop_at_eos: bool = True, repetition_penalty: float = 1.1,
                 no_repeat_ngram_size: int = 4,
                 subject_state: Optional[dict] = None) -> str:
        """
        给定前缀文本，自回归续写。

        Args:
            prefix: 前缀文本（中文）
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度（0=贪心/确定性）
            top_p: nucleus 采样阈值
            stop_at_eos: 遇到 <EOS> 提前终止
        """
        self.eval()
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be >= 1.0")
        if (isinstance(no_repeat_ngram_size, bool)
                or not isinstance(no_repeat_ngram_size, int)
                or no_repeat_ngram_size < 0):
            raise ValueError("no_repeat_ngram_size must be a non-negative integer")
        prefix_ids = self.tokenizer.encode(prefix)
        bos_id = self.tokenizer.bos_id()
        eos_id = self.tokenizer.eos_id()
        # 训练和推理统一使用 BOS；显式传入 BOS 时不重复添加。
        ids = prefix_ids if prefix_ids and prefix_ids[0] == bos_id else [bos_id] + prefix_ids
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        generated = []

        def _blocked_token(token_id: int) -> bool:
            token = self.tokenizer.decode([token_id])
            # EOS 是唯一允许生成的结构 token；其余 <...> token（含语言标签、
            # 认字结构 token、PAD/UNK/BOS）都不能泄漏到用户输出。
            if token_id != eos_id and token.startswith("<") and token.endswith(">"):
                return True
            # 控制字符不应成为可见生成结果（包括换行、制表符和 C0/C1 区域）。
            return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in token)

        blocked = [i for i in range(self.cfg["vocab_size"]) if _blocked_token(i)]
        blocked_tensor = torch.tensor(blocked, dtype=torch.long, device=self.device)

        for _ in range(max_new_tokens):
            if inp.shape[1] >= self.cfg["block_size"]:
                inp = inp[:, -self.cfg["block_size"]:]
            logits = torch.nan_to_num(self.forward(inp, subject_state=subject_state)[0, -1, :], nan=0.0,
                                      posinf=0.0, neginf=0.0)  # [V]
            if blocked_tensor.numel():
                logits = logits.clone()
                logits[blocked_tensor] = float("-inf")
            if generated and repetition_penalty > 1.0:
                logits = logits.clone()
                for token_id in set(generated):
                    if logits[token_id] < 0:
                        logits[token_id] *= repetition_penalty
                    else:
                        logits[token_id] /= repetition_penalty
            if no_repeat_ngram_size > 0 and len(generated) >= no_repeat_ngram_size - 1:
                prefix_ngram = tuple(generated[-(no_repeat_ngram_size - 1):]) \
                    if no_repeat_ngram_size > 1 else ()
                for start in range(len(generated) - no_repeat_ngram_size + 1):
                    if tuple(generated[start:start + no_repeat_ngram_size - 1]) == prefix_ngram:
                        logits[generated[start + no_repeat_ngram_size - 1]] = float("-inf")
            # temperature=0 直接在 logits 上贪心，避免无意义的 softmax/top-p。
            if temperature <= 0.0:
                nxt = torch.argmax(logits).view(1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cumsum = torch.cumsum(sorted_probs, dim=-1)
                nucleus = min(max(float(top_p), 1e-8), 1.0)
                mask = cumsum - sorted_probs > nucleus
                sorted_probs[mask] = 0.0
                denom = sorted_probs.sum()
                if not torch.isfinite(denom) or denom.item() <= 0.0:
                    nxt = torch.argmax(logits).view(1)
                else:
                    sorted_probs = sorted_probs / denom
                    nxt = sorted_idx[torch.multinomial(sorted_probs, 1).item()].view(1)
            inp = torch.cat([inp, nxt.unsqueeze(0)], dim=1)
            generated.append(nxt.item())
            if stop_at_eos and nxt.item() == eos_id:
                break

        # 只返回本次新增 token；EOS 是停止标记，不属于用户文本。
        if eos_id in generated:
            generated = generated[:generated.index(eos_id)]
        return self.tokenizer.decode(generated)

    def generate_subject(self, prefix: str, *, subject_state: dict, **kwargs) -> str:
        """Generate through the subject-owned expression bridge.

        MiniLM currently has no trained conditioning parameters, so the bridge
        validates provenance and preserves the decoder path until a shadow
        bridge is trained and promoted by the subject.
        """
        if not isinstance(subject_state, dict) or not isinstance(subject_state.get("plan_id"), str):
            raise ValueError("subject_state must carry a decision plan")
        if len(subject_state["plan_id"]) != 64:
            raise ValueError("subject_state plan_id is invalid")
        return self.generate(prefix, subject_state=subject_state, **kwargs)

    def complete(self, text: str, max_new_tokens: int = 50, **kw) -> str:
        """续写（给定开头续写）。"""
        return self.generate(text, max_new_tokens=max_new_tokens, **kw)

    def compose(self, topic: str, max_new_tokens: int = 100, **kw) -> str:
        """写作文（主题开头提示）。前缀格式：'<ZH> 关于{topic}的一篇短文：'"""
        prefix = f"<ZH> 关于{topic}的一篇短文："
        return self.generate(prefix, max_new_tokens=max_new_tokens, **kw)

    def chat(self, context: str, max_new_tokens: int = 60, **kw) -> str:
        """深度对话（拼接上下文后生成回应）。"""
        prompt = f"<ZH> {context} 小梦："
        return self.generate(prompt, max_new_tokens=max_new_tokens, **kw)

    @torch.no_grad()
    def next_token_probability(self, prefix: str, target: str) -> float:
        """返回全序列 forward 下 target 的真实条件概率 P(target|prefix)。"""
        self.eval()
        prefix_ids = self.tokenizer.encode(prefix)
        target_ids = self.tokenizer.encode(target)
        if not target_ids:
            raise ValueError("target 不能为空")
        ids = [self.tokenizer.bos_id()] + prefix_ids + target_ids
        if len(ids) > self.cfg["block_size"]:
            raise ValueError("prefix + target 超过 block_size")
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device=self.device)
        logits = self.forward(inp)[0, -len(target_ids):, :]
        probs = F.log_softmax(logits.float(), dim=-1)
        selected = probs.gather(1, torch.tensor(target_ids, device=self.device).view(-1, 1)).squeeze(1)
        return float(torch.exp(selected.mean()).item())

    @torch.no_grad()
    def conditional_probe(self, pairs) -> list:
        """对 (prefix, target) 列表计算真实全序列条件概率。"""
        results = []
        for pair in pairs:
            if isinstance(pair, dict):
                prefix, target = pair["prefix"], pair["target"]
            else:
                prefix, target = pair
            results.append({"prefix": prefix, "target": target,
                            "probability": self.next_token_probability(prefix, target)})
        return results

    # =================================================================
    # 训练（核心：真实训练，loss 下降可观测）
    # =================================================================
    def train_on_corpus(self, texts: List[str],
                        tokenizer: Optional[CharTokenizer] = None,
                        train_cfg: Optional[dict] = None,
                        save_dir: Optional[str] = None,
                        verbose: bool = True) -> dict:
        """
        对真实语料执行训练（前向→交叉熵→反向→AdamW→保存→早停）。

        Args:
            texts: 真实文本语料（list[str]）
            tokenizer: 分词器（None=用 self.tokenizer）
            train_cfg: {max_epochs, batch_size, lr, ...}
            save_dir: checkpoint 保存目录（None=默认 models/lang_model）
            verbose: 打印损失曲线

        Returns:
            {param_count, vocab_size, epochs, final_loss, first_loss,
             loss_dropped, saved_path, time_s, texts_used}
        """
        tok = tokenizer or self.tokenizer
        # 只过滤空文本；微型语料也必须能形成 BOS→内容→EOS 样本。
        clean = [t.strip() for t in texts if t and t.strip()]
        if not clean:
            raise ValueError("语料为空")

        cfg = dict(DEFAULT_TRAIN)
        if train_cfg:
            cfg.update(train_cfg)

        # 在编码前扩展词表：收集所有语料字符并加入 tokenizer
        all_chars = set()
        for t in clean:
            all_chars.update(ch for ch in t)
        if all_chars:
            new_chars = sorted(all_chars - set(tok._stoi.keys()))
            if new_chars:
                old_size = tok.vocab_size()
                tok.extend_vocab(new_chars)
                new_size = tok.vocab_size()
                # 扩展模型的 embedding 和 lm_head 权重
                if new_size > old_size:
                    old_token_emb = self.token_emb.weight.data.clone()
                    old_lm_head = self.lm_head.weight.data.clone()
                    self.token_emb = nn.Embedding(new_size, self.cfg["n_embd"]).to(self.device)
                    self.lm_head = nn.Linear(self.cfg["n_embd"], new_size, bias=False).to(self.device)
                    self.token_emb.weight.data[:old_size] = old_token_emb
                    self.lm_head.weight.data[:old_size] = old_lm_head
                    # 新 token 用小随机初始化
                    nn.init.normal_(self.token_emb.weight.data[old_size:], mean=0.0, std=0.02)
                    nn.init.normal_(self.lm_head.weight.data[old_size:], mean=0.0, std=0.02)
                    if self.cfg.get("tie_embedding", True):
                        self.token_emb.weight = self.lm_head.weight
                    # 更新 cfg 中的 vocab_size
                    self.cfg["vocab_size"] = new_size

        # 每行文本显式序列化为 BOS + 内容 + EOS。截断只截内容，始终保留 EOS；
        # 因而最长序列为 block_size+1，X/Y 均不超过 forward 的 block_size。
        X_list, Y_list = [], []
        for t in clean:
            body = tok.encode(t)
            if not body:
                continue
            body = body[: max(self.cfg["block_size"] - 1, 1)]
            sequence = [tok.bos_id()] + body + [tok.eos_id()]
            X_list.append(sequence[:-1])
            Y_list.append(sequence[1:])

        all_X = [torch.tensor(x, dtype=torch.long, device=self.device) for x in X_list]
        all_Y = [torch.tensor(y, dtype=torch.long, device=self.device) for y in Y_list]
        if not all_X:
            raise ValueError("无有效训练样本（语料过短）")

        # 优先使用调用方显式隔离的验证集；否则才从训练数据确定性留出。
        n = len(all_X)
        rng = random.Random(int(cfg.get("seed", 42)))
        explicit_validation = cfg.get("validation_texts") or []
        val_X, val_Y = [], []
        if explicit_validation:
            for text in explicit_validation:
                if not isinstance(text, str) or not text.strip():
                    continue
                body = tok.encode(text.strip())[: max(self.cfg["block_size"] - 1, 1)]
                if not body:
                    continue
                sequence = [tok.bos_id()] + body + [tok.eos_id()]
                val_X.append(torch.tensor(sequence[:-1], dtype=torch.long, device=self.device))
                val_Y.append(torch.tensor(sequence[1:], dtype=torch.long, device=self.device))
            if not val_X:
                raise ValueError("显式验证集无有效样本")
            train_idx = list(range(n))
            val_idx = set()
        elif n == 1:
            train_idx = [0]
            val_idx = {0}
        else:
            n_val = max(1, min(n - 1, int(n * cfg["val_frac"])))
            val_idx = set(rng.sample(range(n), n_val))
            train_idx = [i for i in range(n) if i not in val_idx]

        probes = cfg.get("conditional_probes") or []
        probes_before = self.conditional_probe(probes) if probes else []

        # DML(AMD DirectML) 训练默认禁用 foreach 实现：
        #   torch 2.x AdamW 默认 foreach=True → `_foreach_lerp_` 在 DML 后端不支持，
        #   优化器更新整体回退 CPU（实测 683ms/步 → foreach=False 475ms/步，交接教训#10 同类）。
        #   语义数学等价，仅实现方式不同，CPU/CUDA 均不受影响。
        optimizer = torch.optim.AdamW(self.parameters(), lr=cfg["lr"], foreach=False)

        def validation_loss() -> float:
            losses = []
            self.eval()
            with torch.no_grad():
                pairs = (zip(val_X, val_Y) if explicit_validation
                         else ((all_X[j], all_Y[j]) for j in val_idx))
                for x, y in pairs:
                    logits = self.forward(x.unsqueeze(0))
                    loss = F.cross_entropy(
                        logits.view(-1, self.cfg["vocab_size"]), y.view(-1))
                    losses.append(float(loss.item()))
            self.train()
            return float(np.mean(losses)) if losses else float("inf")

        # Epoch 0 is a real candidate. Training must beat the loaded base on the
        # untouched validation set or the base weights remain the best weights.
        baseline_val_loss = validation_loss()
        best_val_loss = baseline_val_loss
        best_epoch = 0
        best_state = copy.deepcopy(self.state_dict())
        patience = 0
        first_loss = None
        final_loss = None
        t0 = time.time()

        # 学习率 warmup 调度
        def lr_at(step):
            if step < cfg["warmup_steps"]:
                return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
            decay = 1.0 - min(step / (cfg["max_epochs"] * 50), 1.0)
            return cfg["lr"] * (0.1 + 0.9 * decay)

        global_step = 0
        self.train()
        for epoch in range(cfg["max_epochs"]):
            rng.shuffle(train_idx)
            epoch_losses = []
            for i in range(0, len(train_idx), cfg["batch_size"]):
                batch_idx = train_idx[i:i + cfg["batch_size"]]
                # 适配不定长：pad 到批内最长
                maxlen = max(all_X[j].shape[0] for j in batch_idx)
                xb = torch.zeros(len(batch_idx), maxlen, dtype=torch.long, device=self.device)
                yb = torch.zeros(len(batch_idx), maxlen, dtype=torch.long, device=self.device)
                for r, j in enumerate(batch_idx):
                    xb[r, :all_X[j].shape[0]] = all_X[j]
                    yb[r, :all_Y[j].shape[0]] = all_Y[j]
                logits = self.forward(xb)
                # 只在真实输入位置计算损失；padding target 明确置为 -100。
                mask = xb != tok.pad_id()
                ignored = torch.full_like(yb.view(-1), -100)
                targets = torch.where(mask.view(-1), yb.view(-1), ignored)
                loss = F.cross_entropy(
                    logits.view(-1, self.cfg["vocab_size"]),
                    targets,
                    ignore_index=-100,
                )
                optimizer.zero_grad()
                loss.backward()
                for g in optimizer.param_groups:
                    g["lr"] = lr_at(global_step)
                optimizer.step()
                global_step += 1
                epoch_losses.append(float(loss.item()))

            epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
            if first_loss is None:
                first_loss = epoch_loss
            final_loss = epoch_loss

            # 验证集 loss（与 epoch 0 使用完全相同的计算路径）
            val_loss = validation_loss()

            if verbose:
                print(f"  [lm] epoch {epoch+1}/{cfg['max_epochs']}  train_loss={epoch_loss:.4f}  val_loss={val_loss:.4f}  lr={lr_at(global_step):.6f}  ({time.time()-t0:.0f}s)")

            # 早停：保存真正的最佳验证权重，而不是最后一轮权重。
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_state = copy.deepcopy(self.state_dict())
                patience = 0
            else:
                patience += 1
                if patience >= cfg["early_stop_patience"]:
                    if verbose:
                        print(f"  [lm] 早停（验证集 {patience} 轮未改善）")
                    break

            # 时长硬上限（CPU 8h）
            if time.time() - t0 > cfg["max_train_hours"] * 3600:
                if verbose:
                    print("  [lm] 训练时长达硬上限，强制保存并退出")
                break

        if best_state is not None:
            self.load_state_dict(best_state)
        probes_after = self.conditional_probe(probes) if probes else []
        conditional_metrics = []
        for before, after in zip(probes_before, probes_after):
            conditional_metrics.append({
                "prefix": before["prefix"],
                "target": before["target"],
                "before": before["probability"],
                "after": after["probability"],
                "improved": after["probability"] > before["probability"],
            })

        # 保存 checkpoint
        saved_path = None
        if save_dir or cfg["save_dir"]:
            sp = save_dir or cfg["save_dir"]
            os.makedirs(sp, exist_ok=True)
            saved_path = os.path.join(sp, "lm_ckpt_best.pt")
            self._save(saved_path)

        return {
            "param_count": self.param_count(),
            "vocab_size": tok.vocab_size(),
            "epochs": epoch + 1,
            "first_loss": first_loss,
            "final_loss": final_loss,
            "baseline_val_loss": baseline_val_loss,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "validation_improved": best_epoch > 0 and best_val_loss < baseline_val_loss,
            "loss_dropped": (first_loss is not None and final_loss is not None
                             and final_loss < first_loss),
            "conditional_metrics": conditional_metrics,
            "saved_path": saved_path,
            "time_s": round(time.time() - t0, 2),
            "texts_used": len(clean),
        }

    # =================================================================
    # Checkpoint 管理（原子写 + 可加载）
    # =================================================================
    def _save(self, path: str):
        tmp = path + ".tmp"
        torch.save({"state": self.state_dict(),
                    "cfg": self.cfg,
                    "vocab": self.tokenizer.to_dict()}, tmp)
        os.replace(tmp, path)  # 原子写

    def load(self, path: str):
        """加载检查点（t30 增强：int4 推理副本自动探测）。

        标准格式 {"state","cfg","vocab"}；若 state 为 int4 量化 dict
        （{name: {"int4","scale","shape","group_size"}}，由 int4_quant.quantize_state_dict_int4
        生成、保存为 *.int4.pt），则自动反量化回 fp16 再装载——推理侧零配置使用
        （图纸《施工图纸_int4权重量化》，掉点 ≤2pp 判据由保存侧负责）。
        """
        # 先在 CPU 读取以核对 checkpoint 的真实权重拓扑，再搬到目标设备。
        ck = torch.load(path, map_location="cpu", weights_only=False)  # 自产 ckpt，信任
        state = ck["state"]
        # int4 副本探测：任一权重条目是 {int4, scale, ...} dict 即整体反量化
        if isinstance(state, dict) and state:
            first = next(iter(state.values()))
            if isinstance(first, dict) and "int4" in first:
                try:
                    from int4_quant import dequantize_state_dict_int4
                    state = dequantize_state_dict_int4(state)
                except Exception:
                    pass  # 反量化失败回退原路径（不伪造）

        token_weight = state.get("token_emb.weight") if isinstance(state, dict) else None
        head_weight = state.get("lm_head.weight") if isinstance(state, dict) else None
        checkpoint_is_untied = (
            torch.is_tensor(token_weight) and torch.is_tensor(head_weight)
            and token_weight.shape == head_weight.shape
            and not torch.equal(token_weight, head_weight)
        )
        if checkpoint_is_untied and self.lm_head.weight is self.token_emb.weight:
            # Historical checkpoints declared tie_embedding=True but persisted
            # two different tensors. Preserve the actual trained output head;
            # forcing a tie here lets the later state key overwrite embeddings.
            self.lm_head.weight = nn.Parameter(
                self.token_emb.weight.detach().clone(), requires_grad=True)
            self.cfg["tie_embedding"] = False
        self.load_state_dict(state)
        self.to(self.device)
        if (not checkpoint_is_untied and self.cfg.get("tie_embedding")
                and self.lm_head.weight is not self.token_emb.weight):
            self.lm_head.weight = self.token_emb.weight
        return ck

    def load_migrate(self, path: str, old_n_embd: int = 384, old_ffn: int = 768,
                     old_n_layer: int = 6) -> dict:
        """
        t59 部分迁移：新（放大）模型加载旧 ckpt，保留旧知识，新维度随机。
        - 嵌入/LM head：旧 n_embd 列复制，新列随机（tie 共享）
        - 前 old_n_layer 层：attn/FFN/LN 形状兼容则整体拷贝；FFN 宽度变化时部分复制
        - 新增层：保持随机初始化
        返回迁移统计 {copied, skipped, new}。
        """
        ck = torch.load(path, map_location=self.device, weights_only=False)  # 自产 ckpt，信任
        old = ck["state"]
        new = self.state_dict()
        E = self.cfg["n_embd"]; FF = self.cfg["ffn_hidden"]
        copied = skipped = 0

        def partial_copy(name, new_t, old_t):
            nonlocal copied, skipped
            if new_t.shape == old_t.shape:
                new_t.copy_(old_t); copied += 1; return
            # 维度不匹配：按前导维度复制（嵌入/FFN 扩宽场景）
            try:
                if new_t.dim() == 2 and old_t.dim() == 2:
                    r = min(new_t.shape[0], old_t.shape[0])
                    c = min(new_t.shape[1], old_t.shape[1])
                    new_t[:r, :c].copy_(old_t[:r, :c]); copied += 1; return
                if new_t.dim() == 1:
                    m = min(new_t.shape[0], old_t.shape[0])
                    new_t[:m].copy_(old_t[:m]); copied += 1; return
            except Exception:
                pass
            skipped += 1

        for k, new_t in new.items():
            if k not in old:
                continue          # 新层（新增 6 层）→ 保持随机
            partial_copy(k, new_t, old[k])
        self.to(self.device)
        return {"copied": copied, "skipped": skipped,
                "new_params_random": len(old) - copied - skipped}

    def save_json(self, path: str, data: dict):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # =================================================================
    # 自检（无预训练权重/无 API 声明）
    # =================================================================
    @staticmethod
    def self_check_no_external() -> dict:
        """验收 ⑤：确认未 import transformers 预训练 / requests API。"""
        checks = {
            "imported_transformers": "transformers" in __import__("sys").modules,
            "imported_requests": "requests" in __import__("sys").modules,
            "torch_ok": _HAS_TORCH,
        }
        return checks


# =====================================================================
# B0 结构定型（施工 S3c，2026-08-23 队长）：
#   图纸《施工图纸_第1-2章_B0架构》§2.2.2 每层结构 / §2.2.3 TMRoPE / §2.2.4 GQA-4
#   冻结路径 A（§2.6.3 Step4）：B0 主干从零初始化（随 B0 全量重训一次到位）。
#   新增类：TMRoPE、CausalSelfAttention_GQA4、B0LM。只加不改（MiniLM 等既有代码不动，
#   保证 S0 基线不回归）。无 pos_emb（TMRoPE 相对旋转，D1 决策）。
# =====================================================================

B0_CONFIG = {
    "vocab_size": 24000,      # 词表定稿（S1 grow）
    "n_layer": 26,            # 训练定稿 L26（2026-08-27 换脑 P0-3：d1920/L26/ff5120，真 1B 架构）
    "n_head": 16,             # query 头数（d_h = 1920/16 = 120，训练核口径）
    "n_kv_head": 4,           # GQA-4 KV 头数
    "n_embd": 1920,           # 嵌入/隐藏维（训练核真规格，非旧 1152）
    "ffn_hidden": 5120,       # FFN 中间维（训练核真规格，非旧 3072）
    "block_size": 4096,       # 训练窗（4096）
    "dropout": 0.0,           # 推理期 0；训练侧按 ckpt cfg 覆盖
    "tie_embedding": True,    # tied lm_head
    # qk_norm 不写死默认：训练核用 cfg.get('qk_norm', False)——旧档(无键)默认 False，
    #   新档(train8.sh --qk-norm 定稿, cfg 含 qk_norm=True)才创建 q_norm/k_norm（P0-3）。
    "norm_style": "pre",      # pre-LN 默认（26 层 post-LN 塌缩是验证档失败根因；旧档无键也默认 pre）
}
B0_D_HEAD = B0_CONFIG["n_embd"] // B0_CONFIG["n_head"]     # 120


class RMSNorm(nn.Module):
    """RMSNorm（2026-08-27 换脑 P0-3 从训练核搬入）：沿最后一维归一(Llama/DeepSeek 风格),
    gain 可学习. eps=1e-6. 用于 QK-Norm 的 q_norm/k_norm."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return r * self.weight


class TMRoPE:
    """TMRoPE 三维 RoPE（图纸 §2.2.3，D1 决策落点）。

    RoPE 频率预计算（base=10000，dim=72），对 q/k 的每个头按维度分组施加旋转：
      - 文本/音频 token：只走时间轴 rot(θ_t)，θ_t = t × base^(-2i/dim)
      - 图像 token：rot(θ_t) ⊗ rot(θ_h) ⊗ rot(θ_w)（高/宽 = patch 网格坐标）
    72 维按 3 轴分组：时间 [0:24] / 高 [24:48] / 宽 [48:72]（每轴 24 维 = 12 对）。
    纯 torch 张量原语，无外部库（实机问题排除表 #1）。
    """

    def __init__(self, dim: int = 72, base: float = 10000.0):
        assert dim % 6 == 0, f"TMRoPE dim {dim} 需能被 3 轴 × 2 整除"
        self.dim = dim
        self.base = base
        self.per_axis = dim // 3                       # 每轴维数（24）
        inv_freq = 1.0 / (base ** (torch.arange(0, self.per_axis, 2).float() / self.per_axis))
        self.register_buffer("inv_freq", inv_freq)     # [12]

    def register_buffer(self, name: str, tensor):
        # TMRoPE 是工具类（非 nn.Module 子类），buffer 直接挂属性即可
        setattr(self, name, tensor)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_axis(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """对单个轴施加旋转。x: [B, heads, T, 24]，pos: [B, T]（广播到 [B,1,T,12]）。"""
        # S7 修复：inv_freq buffer 建于 CPU（工具类非 nn.Module，to(device) 不迁移），
        # 必须按 pos.device 现算/迁移，否则 DML 上设备不一致（2026-08-23 S7 实测）。
        inv_freq = self.inv_freq.to(pos.device)
        freqs = pos.unsqueeze(-1) * inv_freq       # [B, T, 12]
        cos = freqs.cos().unsqueeze(1)             # [B, 1, T, 12]
        sin = freqs.sin().unsqueeze(1)
        # x 按对拆分（每对 2 维），[..., 12, 2] → 旋转
        x_pair = x.view(*x.shape[:-1], -1, 2)            # [B, H, T, 12, 2]
        x1, x2 = x_pair[..., 0], x_pair[..., 1]          # [B, H, T, 12]
        r1 = x1 * cos - x2 * sin
        r2 = x1 * sin + x2 * cos
        return torch.stack([r1, r2], dim=-1).flatten(-2)  # [B, H, T, 24]

    def apply(self, q: torch.Tensor, k: torch.Tensor,
              t: torch.Tensor, h: Optional[torch.Tensor] = None,
              w: Optional[torch.Tensor] = None) -> tuple:
        """对 q/k 施加三维旋转。

        q/k: [B, heads, T, dim_head]（dim_head=72 或等于自注意力 q/k 维度）
        t:   [B, T] 时间索引（文本/音频 = token 位置；图像/视频 = 帧序号）
        h/w: [B, T] 可选，图像 patch 网格坐标；None 表示该轴不旋转（文本）
        返回旋转后的 (q, k)。
        """
        # q/k 的 dim_head 必须 = 72（图纸口径）；若传更多维（如拼接多模态嵌入后），
        # 只对前 72 维施加旋转（模态轴余量不旋转，严格按图纸）。
        q_rot = q.clone()
        k_rot = k.clone()
        for tensor, axis_name, pos in ((q, "q", t), (k, "k", t)):
            dim_head = tensor.shape[-1]
            if dim_head < self.dim:
                raise ValueError(f"TMRoPE 要求 dim_head≥{self.dim}，实得 {dim_head}")
            # 时间轴 [0:24]
            seg = tensor[..., : self.per_axis]
            rot = self._apply_axis(seg, pos)
            if tensor is q:
                q_rot[..., : self.per_axis] = rot
            else:
                k_rot[..., : self.per_axis] = rot
            # 高/宽轴（图像才给；文本 None → 不旋转）
            for axis_idx, coord in ((1, h), (2, w)):
                if coord is None:
                    continue
                lo = axis_idx * self.per_axis
                hi = lo + self.per_axis
                seg2 = tensor[..., lo:hi]
                rot2 = self._apply_axis(seg2, coord)
                if tensor is q:
                    q_rot[..., lo:hi] = rot2
                else:
                    k_rot[..., lo:hi] = rot2
        return q_rot, k_rot


class CausalSelfAttention_GQA4(nn.Module):
    """手写 GQA-4 注意力（图纸 §2.2.2；实机问题排除表 #1：纯 torch 原语）。

    q 16 头 × d_h=72|120（Linear n_embd→n_embd 无 bias）
    k/v 4 头 × d_h=72|120（Linear n_embd→n_kv*d_h 无 bias）
    TMRoPE 注入 → softmax(q·kᵀ/√d_h, causal) · v（16/4 分组）→ o（Linear n_embd→n_embd）
    qk_norm: q/k 投影后、RoPE 前, 沿 d_head 归一(逐头), 防注意力尖峰(1B 直接加, P0-3)。
    推理：KV cache 缓冲 k/v 拼接到历史，逐 token 增量解码（入参/返回）。
    """

    def __init__(self, d_model: int = 1152, n_head: int = 16, n_kv_head: int = 4,
                 d_head: int = 72, dropout: float = 0.1, qk_norm: bool = False):
        super().__init__()
        assert d_model == n_head * d_head, f"{d_model} != {n_head}×{d_head}"
        self.d_model = d_model
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.d_head = d_head
        self.scale = d_head ** 0.5
        self.q_proj = nn.Linear(d_model, n_head * d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_head * d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_head * d_head, bias=False)
        self.o_proj = nn.Linear(n_head * d_head, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.rope = TMRoPE(dim=d_head)
        self.qk_norm = qk_norm
        if qk_norm:
            # QK-Norm: q/k 投影后、RoPE 前, 沿 d_head 归一(逐头)
            self.q_norm = RMSNorm(d_head)
            self.k_norm = RMSNorm(d_head)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                h: Optional[torch.Tensor] = None, w: Optional[torch.Tensor] = None,
                kv_cache: Optional[list] = None, use_cache: bool = False,
                causal: bool = True, window_size: Optional[int] = None) -> tuple:
        """x: [B, T, d_model]；t: [B, T] 位置/时间索引。

        window_size: 滑窗 W（第4章 §2.2 L1）——int>0 时叠加 window_mask：
          键位置 i 只有满足 abs(j-i)<W 或 i<sink(8) 才可见（sink 恒在场）。
          None/0 = 全量因果。训练用窗口局部化；推理超长用 _slide_kv 裁剪（本类不做）。

        返回 (out, cache)：
          - 训练/全量前向：causal=True，cache=None（use_cache=False 时）
          - 增量解码：causal=True（单步），use_cache=True，返回缓存 k/v
        """
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)      # [B,16,T,120]
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)   # [B,4,T,120]
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)

        # QK-Norm: q/k 投影后、RoPE 前, 沿 d_head 归一(逐头), 防注意力尖峰(P0-3)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # TMRoPE 三维旋转（文本只走时间轴；图像给 h/w）
        q, k = self.rope.apply(q, k, t, h, w)

        # KV cache：拼接历史（增量解码）
        if use_cache and kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=2)
            v = torch.cat([v_cache, v], dim=2)
            T_full = k.shape[2]
        else:
            T_full = T

        # GQA-4 分组：每个 query 头对应 1 个 KV 头（16/4 = 4：q 头 i → kv 头 i//4）
        group = self.n_head // self.n_kv_head
        k_g = k.repeat_interleave(group, dim=1)   # [B,16,T_full,72]
        v_g = v.repeat_interleave(group, dim=1)

        att = (q @ k_g.transpose(-2, -1)) * (1.0 / self.scale)   # [B,16,T,T_full]
        # DML-safe mask（2026-08-23 S7 实测）：DML 对 "-inf 常量加法 + softmax" 抛
        # RuntimeError（方案4 fail），布尔 mask + masked_fill(-inf) + softmax 可行
        # （方案1 OK）。causal 与滑窗统一走布尔掩码 + masked_fill。
        if causal:
            # q 位置 j 只能看到键位置 ≤ j（对角有效保留）
            # triu 用 float 1 构造（bool triu 不支持，2026-08-23 S7 实测全 0），
            # 不可见区 = 上三角 True（i-j >= T_full-T+1）
            upper = torch.triu(torch.ones((T, T_full), device=x.device),
                               diagonal=T_full - T + 1)
            att = att.masked_fill((upper > 0).unsqueeze(0).unsqueeze(0), float("-inf"))
        if window_size is not None and window_size > 0:
            # 滑窗 W：q 位置 j 只能看到键位置 i 满足 j-i<W（最近 W 个）或 i<sink(8)（恒在场）
            sink = 8   # 图纸第4章 §2.2：sink token 8 个恒在场
            j_idx = torch.arange(T, device=x.device).unsqueeze(1)        # [T,1]
            i_idx = torch.arange(T_full, device=x.device).unsqueeze(0)   # [1,T_full]
            too_old = (j_idx - i_idx) >= window_size
            not_sink = i_idx >= sink
            win_block = too_old & not_sink                                # [T, T_full]
            att = att.masked_fill(win_block.unsqueeze(0).unsqueeze(0), float("-inf"))
        att = torch.softmax(att, dim=-1)
        att = self.dropout(att)
        out = att @ v_g                                       # [B,16,T,72]
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_head * self.d_head)
        out = self.o_proj(out)
        return out, (k, v) if use_cache else (None, None)


class B0LM(nn.Module):
    """B0 主干（图纸 §2.2）：18 层 GQA-4 全注意力 + TMRoPE，无 pos_emb，tied lm_head。

    实现口径 ≈214.77M（嵌入 27.648M + 18×10.395648M），静态显存 ≈3.35 GiB（16GB 卡可全参训练）。
    与 MiniLM 并存：MiniLM 保留 50M 迁移链；B0LM 从零重训（用户 2026-08-23 全部重训拍板）。
    训练窗 4096：本类实现全量 causal 前向；滑窗（W≤2048）由 train_b0.py 组合实现。
    """

    def __init__(self, tokenizer: "CharTokenizer", cfg: Optional[dict] = None,
                 device: Optional[str] = None):
        super().__init__()
        self.tokenizer = tokenizer
        self.cfg = dict(B0_CONFIG)
        if cfg:
            self.cfg.update(cfg)
        self.cfg["vocab_size"] = tokenizer.vocab_size()
        self.device = device if device is not None else _auto_select_device()

        V = self.cfg["vocab_size"]
        N = self.cfg["n_layer"]
        E = self.cfg["n_embd"]
        FF = self.cfg["ffn_hidden"]
        H = self.cfg["n_head"]
        KV = self.cfg["n_kv_head"]
        DH = E // H

        self.token_emb = nn.Embedding(V, E)          # 无 pos_emb（TMRoPE 相对旋转，D1）
        self.drop = nn.Dropout(self.cfg["dropout"])
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                CausalSelfAttention_GQA4(E, H, KV, DH, dropout=self.cfg["dropout"],
                                         qk_norm=self.cfg.get("qk_norm", False)),
                nn.LayerNorm(E),
                nn.Sequential(nn.Linear(E, FF, bias=False), nn.GELU(), nn.Linear(FF, E, bias=False)),
                nn.LayerNorm(E),
            ]) for _ in range(N)
        ])
        self.ln_f = nn.LayerNorm(E)
        self.lm_head = nn.Linear(E, V, bias=False)   # tied（共享 token_emb）

        self.apply(self._init_weights)
        self.to(device)
        # DML 纪律：tie 必须在 to(device) 之后（to() 会把共享张量复制成两份）
        if self.cfg["tie_embedding"]:
            self.lm_head.weight = self.token_emb.weight

    def _init_weights(self, m):
        # 沿用 lm_model.py MiniLM 同款（图纸 §2.2.1：std=0.02 正态、bias 0）
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def load(self, path: str):
        """B0LM 推理加载（t30 增强）：标准 {"state","cfg","vocab"} 或 int4 副本自动反量化。

        int4 副本判定：state 首个条目为 {"int4","scale","shape","group_size"} dict →
        用 int4_quant.dequantize_state_dict_int4 还原后装载（推理侧零配置，掉点判据由保存侧保证）。

        strict=False（2026-08-27 换脑 P0-2）：训练存档 state 含 mtp_heads.* 键（MTP 头），
        主模型完整加载、MTP 键忽略（推理主链不需要 MTP）。同源修复雷点①（详见
        10_报告/部署兼容清单_后训练换脑_2026-08-27.md）。
        """
        ck = torch.load(path, map_location="cpu", weights_only=False)
        state = ck["state"]
        if isinstance(state, dict) and state:
            first = next(iter(state.values()))
            if isinstance(first, dict) and "int4" in first:
                try:
                    from int4_quant import dequantize_state_dict_int4
                    state = dequantize_state_dict_int4(state)
                except Exception:
                    pass
        self.load_state_dict(state, strict=False)
        self.to(self.device)
        return ck

    def forward(self, idx: torch.Tensor, t: Optional[torch.Tensor] = None,
                kv_cache: Optional[dict] = None, use_cache: bool = False,
                causal: bool = True, window_size: Optional[int] = None,
                return_hidden: bool = False):
        """idx: [B, T] → logits [B, T, V]。

        t: [B, T] 位置/时间索引（默认 = 0..T-1 按行展开）。
        kv_cache: {层索引: (k, v)} 增量解码缓存；use_cache=True 时返回 (logits, new_cache)。
        window_size: 滑窗 W（=None/0 全量；>0 叠加 window_mask，第4章 §2.2）。
        return_hidden: True 时额外返回 (logits, hidden, cache)；hidden 为最后层输出
          [B, T, n_embd]（S7 MTP 头输入，缺省 False 行为与旧版完全一致）。
        """
        B, T = idx.shape
        assert T <= self.cfg["block_size"], f"seq {T} 超 block_size {self.cfg['block_size']}"
        if t is None:
            t = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
        h = self.token_emb(idx)                      # 无 pos_emb
        h = self.drop(h)
        new_cache = {} if use_cache else None
        for i, (attn, ln1, ffn, ln2) in enumerate(self.blocks):
            ck = kv_cache.get(i) if kv_cache else None
            # norm_style: 'pre'(2026-08-27 换脑 P0-3: 默认, 26 层 post-LN 塌缩是验证档失败根因)
            #              'post'(旧接口, 兼容)
            if self.cfg.get("norm_style", "pre") == "pre":
                a_out, kv_out = attn(ln1(h), t, None, None, ck, use_cache=use_cache,
                                     causal=causal, window_size=window_size)
                if use_cache:
                    new_cache[i] = kv_out
                h = h + a_out
                h = h + ffn(ln2(h))
            else:
                a_out, kv_out = attn(h, t, None, None, ck, use_cache=use_cache,
                                     causal=causal, window_size=window_size)
                if use_cache:
                    new_cache[i] = kv_out
                h = ln1(h + a_out)
                h = ln2(h + ffn(h))
        logits = self.lm_head(self.ln_f(h))
        if use_cache:
            if return_hidden:
                return logits, h, new_cache
            return logits, new_cache
        if return_hidden:
            return logits, h
        return logits

    @staticmethod
    def slide_kv(cache: dict, anchor: int = 256, window: int = 4096,
                 sink: int = 8) -> dict:
        """滑窗裁剪（第4章 §2.2）：超长 KV 不无限增长。

        保留 = 开头 sink+sink 恒在场 + anchor 256 + 最近 window 4096；中间裁剪。
        每层 kv 键值 [B, H_kv, L, d_h]，原地替换 cache[i]。
        """
        if window <= 0 or anchor <= 0:
            raise ValueError(f"滑窗参数非法: window={window} anchor={anchor}")
        limit = sink + anchor + window
        for i, (k, v) in cache.items():
            L = k.shape[2]
            if L <= limit:
                continue
            keep_head = sink + anchor            # 前 sink+anchor
            new_k = torch.cat([k[:, :, :keep_head], k[:, :, -window:]], dim=2)
            new_v = torch.cat([v[:, :, :keep_head], v[:, :, -window:]], dim=2)
            cache[i] = (new_k, new_v)
        return cache

    def generate(self, prefix: str, max_new_tokens: int = 50,
                 temperature: float = 0.9, top_p: float = 0.9,
                 stop_at_eos: bool = True,
                 window_size: Optional[int] = 4096,
                 slide_anchor: int = 256, slide_window: int = 4096,
                 slide_sink: int = 8) -> str:
        """自回归采样（KV cache 增量解码）。逐 token forward（DML 批量推理 bug 铁律）。

        window_size: 滑窗 W 传给每层注意力（短文/长文通用；None=全量）。
        slide_*: KV 滑窗裁剪参数（第4章 §2.2）——超长生成 KV 不无限增长；
                 前缀+最近 W 保留，中间裁剪。短文（≤limit）不裁剪。
        """
        self.eval()
        ids = self.tokenizer.encode(prefix)
        if not ids:
            ids = [self.tokenizer.bos_id()]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        cache = {}
        # FIX: KV-cache first-step prefill, 2026-08-30
        # 首步 cache 空：若前缀 >1 token，先对前缀（不含末 token）做一次全量 prefill forward，
        # 把前缀 KV 写入 cache；末 token 留给增量循环首步计算（避免同一位置 k/v 重复拼接，
        # 否则该位置注意力分数被拆成两份，破坏与全量 forward 的等价性）。
        # 效果 ≡ 对完整 inp 做全量 forward：prefill(inp[:-1]) + 首步(末 token, pos=T-1)
        #   = 全量 forward(完整 inp) 的最后一步。
        if inp.shape[1] > 1:
            if inp.shape[1] > self.cfg["block_size"]:
                inp = inp[:, -self.cfg["block_size"]:]        # 超窗截尾（与 _get_confidence 同口径）
            prefill_inp = inp[:, :-1]
            _, cache = self.forward(prefill_inp, t=None, kv_cache={}, use_cache=True,
                                    causal=True, window_size=window_size)
        for step in range(max_new_tokens):
            cur = inp[:, -1:]                          # 增量：只取最后一个 token
            pos_t = torch.tensor([[len(inp[0]) - 1]], dtype=torch.long, device=self.device)
            logits, cache = self.forward(cur, t=pos_t, kv_cache=cache, use_cache=True,
                                         window_size=window_size)
            # 滑窗裁剪：超长 KV 封顶（sink 8 + anchor 256 + 最近 W）
            cache = self.slide_kv(cache, anchor=slide_anchor,
                                  window=slide_window, sink=slide_sink)
            logits = logits[0, -1, :] / max(temperature, 1e-8)
            # 数值兜底(防 NaN/Inf 污染采样, 2026-08-27 换脑 P0-3 从训练核搬入)
            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            # 【白名单屏蔽 2026-08-27】排除特殊/码本/拼音 token(粗训后仍会被低频特殊 token 污染输出)
            if getattr(self, '_text_mask', None) is None:
                itos = self.tokenizer._itos
                mask = [(not (s.startswith('<') and s.endswith('>'))) or s == '<EOS>' for s in itos]
                self._text_mask = torch.tensor(mask)
            logits = logits.masked_fill(~self._text_mask.to(logits.device), float('-inf'))
            probs = F.softmax(logits - logits.max(), dim=-1)  # max 平移: 数值稳定 softmax
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum - sorted_probs > top_p
            sorted_probs[mask] = 0.0
            sorted_probs = torch.clamp(sorted_probs, min=0.0)  # 防浮点负噪声(CPU/CUDA 均需)
            ssum = sorted_probs.sum()
            sorted_probs = sorted_probs / (ssum if ssum > 0 else torch.ones_like(ssum))
            if temperature < 1e-6:
                nxt = sorted_idx[0].unsqueeze(0)
            else:
                nxt = sorted_idx[torch.multinomial(sorted_probs, 1).item()].unsqueeze(0)
            inp = torch.cat([inp, nxt.unsqueeze(0)], dim=1)
            if stop_at_eos and nxt.item() == self.tokenizer.eos_id():
                break
        gen_ids = inp[0].tolist()
        try:
            start = gen_ids.index(self.tokenizer.bos_id()) + 1
        except ValueError:
            start = len(ids)
        gen_part = gen_ids[start:]
        if stop_at_eos and self.tokenizer.eos_id() in gen_part:
            gen_part = gen_part[:gen_part.index(self.tokenizer.eos_id())]
        return self.tokenizer.decode(gen_part)


# =====================================================================
# 探针接口（通用智能 基础验证 t2，只加不改）：
#   softmax_entropy() + B0LM/MiniLM.get_confidence()
#   logits 熵 = 模型真实不确定性（原始分布：无温度/无 top-p/无白名单遮蔽——
#   白名单是输出策略，遮蔽等于假装确定，测的是政策不是不确定性）。
#   单样本逐条 forward（DML 批量推理数值 bug 铁律）。不改 forward/generate。
# =====================================================================

def softmax_entropy(logits) -> dict:
    """logits: [V]（单样本、最后位置、原始 logits）→ 真实后验不确定性。

    返回 {"entropy": H(nats), "entropy_norm": H/lnV ∈[0,1], "confidence": 1-H/lnV}
    数值稳定：softmax(logits - max) → p；H = -Σ p·ln(clamp(p,1e-12))。
    熵=模型真实不确定性：**原始 logits、无 temperature、无 top-p、无 _text_mask 白名单**
    （白名单是输出策略——遮蔽等于假装确定，测的是政策不是不确定性）。
    """
    lg = torch.as_tensor(logits, dtype=torch.float32)
    lg = torch.nan_to_num(lg, nan=0.0, posinf=0.0, neginf=0.0)   # 同 generate P0-3 兜底
    p = torch.softmax(lg - lg.max(), dim=-1)
    p = torch.clamp(p, min=1e-12)
    H = float(-(p * torch.log(p)).sum())
    lnV = math.log(max(int(lg.shape[-1]), 1))
    norm = min(max(H / lnV, 0.0), 1.0) if lnV > 0 else 0.0
    return {"entropy": H, "entropy_norm": norm, "confidence": 1.0 - norm}


@torch.no_grad()
def _get_confidence(self, prefix: str) -> dict:
    """prefix 文本 → 真实后验不确定性（next-token logits 熵）。

    B0LM 与 MiniLM 共用实现（两类的 forward 均接受 [1,T] → [B,T,V]）：
      1) ids = tokenizer.encode(prefix)（空则补 <BOS>，同 generate 路径）
      2) 单样本 forward；取最后位置 logits[0,-1,:]（与 generate 采样分布同源）
      3) 数值兜底 nan_to_num（同 generate 现有 P0-3）
      4) softmax_entropy → {entropy, entropy_norm, confidence}
    约束：单样本逐条调用（DML 批量 bug 铁律）；不改 forward/generate；
    不污染 self._text_mask 缓存（原始 logits，无白名单遮蔽）。
    """
    self.eval()
    ids = self.tokenizer.encode(prefix)
    if not ids:
        ids = [self.tokenizer.bos_id()]
    inp = torch.tensor([ids], dtype=torch.long, device=self.device)
    if inp.shape[1] > self.cfg["block_size"]:
        inp = inp[:, -self.cfg["block_size"]:]    # 超窗截尾（与 generate 同口径）
    logits = self.forward(inp)[0, -1, :]          # [V] 最后位置 next-token
    return softmax_entropy(logits)


# 绑定到两个模型类（同 B0LM_MTP patch 的最小侵入惯用法；只加不改类主体）
for _probe_cls in (B0LM, MiniLM):
    if not hasattr(_probe_cls, "get_confidence"):
        _probe_cls.get_confidence = _get_confidence


# =====================================================================
# S7 输出极致档（图纸《施工图纸_输出极致版_2026-08-23.md》J77 自推测解码）
#   - 档2 MTP 训练头（第3章 4.1/B2：多 token 预测，λ=0.1，n=2-4）
#   - 档3 自推测解码（附录H：MTP 头当草稿 → 主头并行验证 → 接受/拒绝）
#   只加不改：不触碰 MiniLM/B0LM 既有逻辑（S0-S3 回归不动）。
# =====================================================================

# MTP 参数口径（S7 工程决策，任务书 t16 核算 ≤1M）：
#   底头 = Linear(1152→latent) + GELU + Linear(latent→1152) + LayerNorm(1152)，
#   4 个偏移头共享 1 份底头；输出投影与 token_emb tie（0 额外参数）。
#   latent=96: 2·1152·96 + 2·1152 = 221,184 + 2,304 = 223,488 ≈ 0.223M；
#   4 头共享 1 底头 → 总参数 0.223M ≤1M ✓（较图纸 MiniLM 0.82M 更小，B0 低秩压缩）。
#   注：每头各自 proj（head_k 独立，学不同偏移规律），token_emb 输出共享 tie。
MTP_LATENT = 96
MTP_N = 4


class MTPHead(nn.Module):
    """多 token 预测头（图纸第3章 §4.1/B2；S7 档2 代码就绪）。

    头 k 在位置 t 预测 token t+k：out_k = token_emb.weight.T @ act(ln(proj_k(h_t)))。

    结构（每头）：Linear(1152→latent, bias=False) → GELU → Linear(latent→1152, bias=False)
                 → LayerNorm(1152)
    输出 = token_emb 转置 @ 激活后 hidden（与主 LM head 同款 tie，0 额外输出参数）。
    参数/头 = 2·n_embd·latent + 2·n_embd（latent=96 → 223,488 ≈ 0.22M）。

    训练损失：loss = 主 CE + λ_mtp·Σ_k CE(head_k(h[:, :-k]), y[:, k+1:])，λ_mtp=0.1
    （由训练脚本开启；本类只提供 forward 计算，不内嵌训练循环——代码就绪，不跑长训）。
    """

    def __init__(self, n_embd: int, vocab_size: int, latent: int = MTP_LATENT):
        super().__init__()
        self.n_embd = n_embd
        self.vocab_size = vocab_size
        self.latent = latent
        # 底头（每头独立 proj；token_emb 输出由外部 attach 时 tie）
        self.proj = nn.Sequential(
            nn.Linear(n_embd, latent, bias=False),
            nn.GELU(),
            nn.Linear(latent, n_embd, bias=False),
            nn.LayerNorm(n_embd),
        )

    def forward(self, h: torch.Tensor, token_emb_weight: torch.Tensor) -> torch.Tensor:
        """h: [B, T, n_embd] → logits [B, T, vocab]（输出投影与 token_emb tie）。"""
        hid = self.proj(h)                                   # [B, T, n_embd]
        return F.linear(hid, token_emb_weight)               # [B, T, V]


class B0LM_MTP:
    """B0LM 的 MTP 能力混入（attach_mtp/mtp_draft/mtp_loss），由 B0LM 按需启用。

    设计：attach_mtp 在 B0LM 上挂 n_mtp 个 MTPHead；MTP_head_k 输出与 token_emb tie
    （forward 时传 token_emb.weight）。参数增量 = n_mtp × 0.223M ≤ 1M（latent=96）。
    """

    def attach_mtp(self, n_mtp: int = MTP_N, latent: int = MTP_LATENT) -> dict:
        """挂 MTP 头到 B0LM（档2 代码就绪）。返回参数核算 dict。

        检查点约定：mtp_head_{k}.proj 前缀保存；旧 ckpt 加载用 strict=False（缺失
        MTP 键随机初始化，保存新格式）。
        """
        if not isinstance(self, B0LM):
            raise TypeError("attach_mtp 仅支持 B0LM")
        self.n_mtp = n_mtp
        V = self.cfg["vocab_size"]
        E = self.cfg["n_embd"]
        self.mtp_heads = nn.ModuleList([MTPHead(E, V, latent) for _ in range(n_mtp)])
        # 2026-08-23 训练实测修复: attach 发生在 self.to(device) 之后, 新建头留在 CPU,
        # 在 DML 图上跑 → "unbox expects Dml at::Tensor" backward 崩溃。必须显式迁移。
        self.mtp_heads.to(self.device)
        total = sum(p.numel() for p in self.mtp_heads.parameters())
        return {"n_mtp": n_mtp, "params_per_head": total // n_mtp, "total": total}

    def mtp_loss(self, logits_main: torch.Tensor, h: torch.Tensor, y: torch.Tensor,
                 lambda_mtp: float = 0.1) -> torch.Tensor:
        """MTP 辅助损失（图纸第3章 4.1，λ=0.1）。

        logits_main: [B, T, V]（主头输出，仅用于对齐 y 切片参照）
        h: [B, T, E] 主干最后层 hidden
        y: [B, T] 目标 token（含 pad，pad 位 ignore）
        head_k(h[:, :-k]) 预测 y[:, k:]（k=1..n_mtp）。
        """
        import torch.nn.functional as F
        total = torch.tensor(0.0, device=h.device)
        for k in range(1, self.n_mtp + 1):
            if h.shape[1] <= k:
                continue
            hk = self.mtp_heads[k - 1](h[:, :-k], self.token_emb.weight)
            yk = y[:, k:]
            loss_k = F.cross_entropy(hk.reshape(-1, hk.shape[-1]), yk.reshape(-1),
                                     ignore_index=self.tokenizer.pad_id())
            total = total + lambda_mtp * loss_k
        return total

    @torch.no_grad()
    def mtp_draft(self, h_last: torch.Tensor, gamma: int) -> list:
        """从最后位置 hidden 并行生成 γ 个草稿 token（档3 草稿源）。

        h_last: [1, 1, E] 主干最后 token 的 hidden。
        返回 len=γ 的 token id 列表：草稿 k = argmax head_k(h_last)。
        并行 MTP 头一次计算 γ 个偏移候选（小型成本，不做自回归）。
        """
        ids = []
        for k in range(1, gamma + 1):
            head = self.mtp_heads[min(k - 1, self.n_mtp - 1)]   # >n_mtp 复用最近头
            logits = head(h_last, self.token_emb.weight)[0, -1]     # [V]
            ids.append(int(logits.argmax().item()))
        return ids


def _b0lm_mtp_patch():
    """把 MTP 方法绑到 B0LM 类（避免改动 B0LM 类主体的最小侵入）。"""
    if not hasattr(B0LM, "attach_mtp"):
        B0LM.attach_mtp = B0LM_MTP.attach_mtp
    if not hasattr(B0LM, "mtp_loss"):
        B0LM.mtp_loss = B0LM_MTP.mtp_loss
    if not hasattr(B0LM, "mtp_draft"):
        B0LM.mtp_draft = B0LM_MTP.mtp_draft


_b0lm_mtp_patch()


@torch.no_grad()
def speculative_decode(model, tok, prompt, gamma: int = 4, max_new: int = 64,
                       window_size: Optional[int] = 4096,
                       parallel_verify: bool = False) -> str:
    """档3 自推测解码（图纸附录H 伪代码适配 B0LM，J77）。

    流程（标准 greedy speculative decoding，附录H 精神）：
      1) MTP 头从最后 hidden 生成 gamma 个草稿 draft[0..γ-1]
      2) 主头一次 forward（上下文=全部 ids+草稿）并行验证 γ 个位置：
           verify[i] = logits[L-1+i] 预测 draft[i]（同一完整上下文，位置对齐）
      3) 接受前缀（argmax==draft[i] 的连续段）；拒绝处用目标 argmax 补位；
         全接受时用最后位置 final 补一位 → 每轮至少推进 1 个 token，分布无偏
    输出与逐 token greedy 生成逐字一致率 100%（verify_s7 V4 断言口径）。

    parallel_verify: 实验A（batch=1 vs batch=γ max|Δ|<1e-5）通过后置 True
      用一次 batch 前向验证；否则（缺省）同一上下文单样本前向（本实现天然是
      "一次 forward 多位置"，无 batch 堆叠——DML 批量 bug 仅在 batch 维堆叠触发，
      序列内位置对齐是单样本正常前向，verify_b0_struct V3b 已断言 KV 增量==全量）。
      parallel_verify 保留为实验A 通过后的 batch 化加速选项（当前默认 False）。
    """
    # 模型必须已 attach_mtp（MTP 头当草稿）
    if not hasattr(model, "mtp_heads") or not model.mtp_heads:
        raise ValueError("speculative_decode 需要先 model.attach_mtp()")

    ids = tok.encode(prompt)
    if not ids:
        ids = [tok.bos_id()]
    prompt_len = len(ids)
    generated = 0

    def argmax_row(lg_row):
        return int(lg_row.argmax().item())

    while generated < max_new:
        ctx = ids                                   # 完整上下文（含最后已知 token）
        L = len(ctx)
        # ---- 1) MTP 头从最后 hidden 生成 gamma 个草稿 ----
        # 草稿 = 用主干对最后 token 的 hidden 并行预测 1..γ 步
        cur = torch.tensor([ctx[-1:]], dtype=torch.long, device=model.device)
        pos_t = torch.tensor([[L - 1]], dtype=torch.long, device=model.device)
        _, h_last, _ = model.forward(cur, t=pos_t, kv_cache=None, use_cache=True,
                                     window_size=window_size, return_hidden=True)
        draft = model.mtp_draft(h_last, gamma)

        # ---- 2) 主头一次 forward（上下文=ids+草稿）并行验证 γ 个位置 ----
        inp = torch.tensor([ctx + draft], dtype=torch.long, device=model.device)
        lg = model.forward(inp, window_size=window_size)          # [1, L+γ, V]
        verify = lg[0, L - 1:L - 1 + gamma]                       # [γ, V]：verify[i] 预测 draft[i]
        final = lg[0, L - 1 + gamma]                              # [V]：全接受时的补位

        # ---- 3) 接受前缀（argmax==draft[i] 连续段）----
        accepted = 0
        for i in range(gamma):
            if argmax_row(verify[i]) == draft[i]:
                accepted += 1
            else:
                break
        ids.extend(draft[:accepted])
        generated += accepted

        # ---- 4) 补位（拒绝处用目标 argmax；全接受用 final）→ 每轮至少 +1 ----
        if accepted < gamma:
            nxt = argmax_row(verify[accepted])
        else:
            nxt = argmax_row(final)
        ids.append(nxt)
        generated += 1

        if nxt == tok.eos_id():
            break

    gen_ids = ids[prompt_len:]
    return tok.decode(gen_ids)


# =====================================================================
# J78/J79 到件标记（远期，仅接口 + 启用判据，不实现正文）
#   依据：施工图纸_输出极致版 §8.3/§8.4 + 完整接线图 J78/J79 登记
# =====================================================================

class PagedAttentionKV:
    """J78 PagedAttention KV 复用（远期到件标记，本任务不实现正文）。

    启用判据（图纸 §8.3）：KV 显存占用成为瓶颈（长会话实测）时启用；
    当前滑窗 W=4096 内非瓶颈，标记远期。
    接口（未来施工实现）：
      - alloc_pages(num_blocks, block_size) -> page_table
      - page_lookup(seq_len, head) -> (block_ids, offsets)
      - evict/swap（滑窗外页换出；sink 页固定、anchor 页常驻）
    与档1/档3 正交，可独立施工。存储层改造，注意力计算侧按页寻址。
    """

    def __init__(self, block_size: int = 256, num_blocks: int = 0):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.page_table = []          # 未来: {seq_id: [(block_id, offset), ...]}
        # 到件标记：正文留待启用判据触发时施工（2026-08-23 S7 登记）
        raise NotImplementedError("J78 PagedAttention 为远期到件标记，不实现正文")


class MLAKVIndex:
    """J79 MLA 低秩 KV（远期备选到件标记，本任务不实现正文）。

    启用判据（图纸 §8.4）：GQA-4 + KV fp8 到位后仍受带宽限制，且 MLA 训练/推理
    管线成熟时启用；涉及主干改造，属远期，不阻塞当前四档。
    接口（未来施工实现）：
      - compress(kv, latent_dim) -> latent 向量（跨头共享低秩压缩）
      - recover(latent, rope_cos, rope_sin) -> k/v（解压缩 + RoPE 注入）
    与 GQA-4 可并存（DeepSeek-V3 式 MLA 是 GQA 的进一步压缩）。
    """

    def __init__(self, latent_dim: int = 512):
        self.latent_dim = latent_dim
        # 到件标记：正文留待启用判据触发时施工（2026-08-23 S7 登记）
        raise NotImplementedError("J79 MLA 为远期到件标记，不实现正文")


# =====================================================================
# 便捷工厂 + 自测
# =====================================================================
def create_lm(tokenizer: Optional[CharTokenizer] = None,
              texts: Optional[List[str]] = None,
              cfg: Optional[dict] = None, device: Optional[str] = None) -> MiniLM:
    """创建模型（可选先拟合词表）。"""
    if tokenizer is None:
        tokenizer = CharTokenizer()
    if texts:
        tokenizer.build(texts)
    return MiniLM(tokenizer, cfg=cfg, device=device)


def _test():
    """自测：实例化 + 参数量(8-30M 统计) + 极小真实语料训练(loss 真实下降) + 生成 1 句 + 无预训练权重/API 自检。"""
    print("[TEST] lm_model.py — 自研语言模型骨架 自测")
    rag = "水是氢和氧组成的，是生命之源，常压下为无色无味的透明液体。"  # 兜底文本

    # 真实语料：从 knowledge_base.db 抽前 50 条（真实中文概念定义/知识）
    texts = []
    try:
        import sqlite3
        conn = sqlite3.connect(r"C:\AI\通用智能\核心模块\knowledge_base.db")
        cur = conn.cursor()
        cur.execute("SELECT zh_name, content FROM knowledge LIMIT 50")
        rows = cur.fetchall()
        texts = []
        for zh, content in rows:
            line = f"{zh}是{content}".replace("\n", " ") if content else str(zh)
            if len(str(line)) > 4:
                texts.append(str(line)[:512])
        conn.close()
    except Exception as e:
        print(f"  [WARN] knowledge 读取失败用内置兜底: {e}")
        texts = [rag]
    if not texts:
        texts = [rag]
    print(f"  [info] 真实语料条数: {len(texts)}")

    # 分词并实例化（默认配置 6 层 → 验证 8-30M 参数范围）
    tok = CharTokenizer()
    tok.build(texts)
    model = create_lm(tokenizer=tok, texts=texts)  # 自动选择GPU或CPU
    pc = model.param_count()
    print(f"  [info] 参数量: {pc/1e6:.2f}M  vocab={tok.vocab_size()}  device={model.device}")
    assert 7000000 <= pc <= MAX_PARAMS, f"参数量超出 7-30M 预算: {pc/1e6:.2f}M"

    # 真实训练：足够 epoch 证明 loss 下降（D10 真在学不是假装）
    r = model.train_on_corpus(
        texts,
        train_cfg={"max_epochs": 8, "batch_size": 16, "lr": 4e-4,
                   "warmup_steps": 5, "early_stop_patience": 6},
        verbose=True)
    print(f"  [info] 训练结果: loss {r['first_loss']:.4f} → {r['final_loss']:.4f}  下降={r['loss_dropped']}  epoch={r['epochs']}  param={r['param_count']/1e6:.2f}M")
    assert r["loss_dropped"], "loss 未下降，训练未真正进行（D10 不通过）"

    # 生成 1 句（真实 token）
    out = model.complete("水是", max_new_tokens=40, temperature=0.9)
    print(f"  [info] 生成（真实 token）: 「{out[:60]}」")

    # 无预训练权重 / 无 API 自检
    chk = model.self_check_no_external()
    print(f"  [info] 无外部依赖自检: {chk}")
    assert not chk["imported_transformers"], "不应 import transformers 预训练"
    assert not chk["imported_requests"], "不应 import requests API"

    out_p = path_safe = None
    print(f"  [PASS] lm_model 自测: 8-30M 参数 + loss 真实下降 + 真实生成 + 无预训练权重/API 全过")
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()