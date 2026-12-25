"""Engram_PLE 注入原语（50 号 D14）：n-gram 模式记忆 → 相关性门 → 注入残差。

我们架构的扩展：内容寻址的统计模式记忆（外存 160M 表 mmap 只读），
每 token 查 n-gram 哈希得 emb，key/value 投影，分流 RMS，符号 sqrt 门，膨胀因果卷积，注入四流残差。
参数（key/value/norm/conv）由写律编入；表是只读知识底座。
哈希在 host（整数运算），表查 mmap，投影/门/卷积在计算设备。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from life.gpu.dml_fix import sigmoid as _sigmoid

PLE_MULT = [23703573157769, 20109073645365, 8052911324071]
PLE_OFF = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
           80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
PLE_VOC = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
           10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
PLE_EOS = 248044
_M64 = (1 << 64) - 1
NGRAM, PER_GRAM, HEADS, HEAD_DIM, CONV_K, DIL = 3, 8, 16, 128, 4, 3


def ple_emb(prev_ids, new_ids, tab):
    """n-gram 哈希 → 16 头×128 维 emb [T,2048]。tab 是 mmap fp16 表。"""
    ids = list(prev_ids) + list(new_ids)
    off = len(prev_ids)
    emb = np.zeros((len(new_ids), HEADS * HEAD_DIM), dtype=np.float32)
    for ii in range(len(new_ids)):
        i = off + ii
        ctx = [ids[i]]
        cut = False
        for s in range(1, NGRAM):
            t = -1 if i - s < 0 else int(ids[i - s])
            cut = cut or t < 0 or t == PLE_EOS
            ctx.append(PLE_EOS if cut else t)
        for n in range(2, NGRAM + 1):
            mixed = (ctx[0] * PLE_MULT[0]) & _M64
            for j in range(1, n):
                mixed ^= (ctx[j] * PLE_MULT[j]) & _M64
            base = (n - 2) * PER_GRAM
            for g in range(PER_GRAM):
                h = base + g
                row = mixed % PLE_VOC[h] + PLE_OFF[h]
                emb[ii, h * HEAD_DIM:(h + 1) * HEAD_DIM] = tab[row].astype(np.float32)
    return emb


class EngramPLE(nn.Module):
    def __init__(self, d=2048, streams=4):
        super().__init__()
        self.d, self.s = d, streams
        self.key = nn.Linear(d, streams * d, bias=False)
        self.value = nn.Linear(d, d, bias=False)       # value 单流，广播四流（源语义）
        self.norm_key = nn.Parameter(torch.ones(streams, d))
        self.norm_query = nn.Parameter(torch.ones(streams, d))
        self.norm_conv = nn.Parameter(torch.ones(streams, d))
        self.conv = nn.Parameter(torch.zeros(streams * d, CONV_K))
        self.hist = (CONV_K - 1) * DIL

    def _gnorm(self, x, g):
        B, T, _ = x.shape
        r = x.view(B, T, self.s, self.d)
        return (r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6) * g).reshape(B, T, self.s * self.d)

    def forward(self, R, emb, conv_hist):
        """R [B,T,s·d]，emb [B,T,d]，conv_hist [B,hist,s·d] → 新 R。"""
        B, T, _ = R.shape
        key = self.key(emb)
        val = self.value(emb)
        kn = self._gnorm(key, self.norm_key)
        qn = self._gnorm(R, self.norm_query)
        s = (kn.view(B, T, self.s, self.d) * qn.view(B, T, self.s, self.d)).sum(-1) / np.sqrt(self.d)
        gate = _sigmoid(torch.sign(s) * torch.sqrt(s.abs().clamp(min=1e-6)))
        gated = val[:, :, None, :] * gate[..., None]      # val 单流广播四流 × 逐流门
        gated_flat = gated.reshape(B, T, self.s * self.d)
        normed = self._gnorm(gated_flat, self.norm_conv)
        padded = torch.cat([conv_hist, normed], 1)
        co = torch.zeros_like(normed)
        for k in range(CONV_K):
            lag = (CONV_K - 1 - k) * DIL
            co = co + padded[:, self.hist - lag: self.hist - lag + T] * self.conv[:, k]
        new_hist = padded[:, -self.hist:]
        return R + gated_flat + F.silu(co), new_hist