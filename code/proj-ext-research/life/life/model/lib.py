"""库的接口。一条 = 一句（0 层）或一组的整体（1、2 层）：卡（检索用）+ 内容（存下来的第 2 层激活，按行 int8·2^e 量化）。
检索取回的就是内容本身，不取原文、不重新编码。

TorchLibrary 在内存里，训练和测试用，窗口内新存的卡和内容带梯度；RustLibrary（life/run/rustlib.py，同一接口）
走 store/ 的 Rust 库，运行时用。候选 = 按“钥匙·卡”的点积取前 M 个（可检索的 = end_pos <= cut，总是一个前缀）。
"""
import bisect
import torch


def row_exp(x):
    """每行的 2 的幂指数 e：|x| 的最大值落在 [64, 128)·2^e。对已量化的行再算一次得到同一个 e（frexp 精确）。"""
    return torch.frexp(x.detach().abs().amax(-1)).exponent - 7


class TorchLibrary:
    """内存里的库。base 只会被“整体替换”，不会原地改写（否则会破坏已记录的反向图）。"""

    def __init__(self, card_dim=256, dtype=torch.float32, device=None):
        self.D, self.dtype = card_dim, dtype
        self.tokens, self.end_pos, self.source, self.sal, self.ptr = [], [], [], [], []
        self.level, self.nxt, self.content = [], [], []
        self.base = torch.zeros(0, card_dim, dtype=dtype, device=device)
        self.pend = []
        self._last = {}
        self.co_counts = {}                     # (小id, 大id) → 同一个查询里一起被借回的次数（做梦的取材依据）

    @property
    def n(self):
        return len(self.tokens)

    @property
    def n_base(self):
        return self.base.shape[0]

    def append(self, tokens, card, content, end_pos, source, sal=0, ptr=-1, level=0):
        assert not self.end_pos or end_pos >= self.end_pos[-1], "end_pos 必须不减"
        i = self.n
        self.pend.append(card)
        self.tokens.append(list(tokens)); self.end_pos.append(int(end_pos)); self.source.append(int(source))
        self.sal.append(int(sal)); self.ptr.append(int(ptr)); self.level.append(int(level))
        self.content.append(content); self.nxt.append(-1)
        if level in self._last:
            self.nxt[self._last[level]] = i                     # 同一层的下一条
        self._last[level] = i
        return i

    def detach(self):
        if self.pend:
            a = self.n_base
            new = torch.stack([c.detach() for c in self.pend]).to(self.dtype)
            self.base = new if self.base.shape[0] == 0 else torch.cat([self.base, new])
            for j in range(a, self.n):
                self.content[j] = self.content[j].detach()
            self.pend = []

    def set_sal(self, i, byte):
        self.sal[i] = int(byte)

    def bump_calls(self, i):
        """sal 字节分工：高 3 位 = 重要度（检索偏置 sal>>5 用），低 5 位 = 调用计数（0..31 饱和）。
        真被借回一次 +1；重要度位原样保留。Rust 库同一字节同一分工，两库一致。"""
        self.sal[i] = (self.sal[i] & 0xE0) | min(31, (self.sal[i] & 31) + 1)

    def prefix_len(self, cut):
        return bisect.bisect_right(self.end_pos, int(cut))

    def meta(self, ids):
        """ids: LongTensor（-1 = 无）→ (end_pos, sal, level, ptr) 四个 LongTensor。
        ptr >= 0 = 派生条目（段/原型/想，带父指针）；真实外界句 ptr 恒为 -1——检索靠它排除自己造的东西。"""
        flat = ids.reshape(-1).tolist()
        e = torch.tensor([self.end_pos[i] if i >= 0 else 0 for i in flat], dtype=torch.long, device=ids.device)
        s = torch.tensor([self.sal[i] if i >= 0 else 0 for i in flat], dtype=torch.long, device=ids.device)
        lv = torch.tensor([self.level[i] if i >= 0 else 0 for i in flat], dtype=torch.long, device=ids.device)
        p = torch.tensor([self.ptr[i] if i >= 0 else 0 for i in flat], dtype=torch.long, device=ids.device)
        return e.view(ids.shape), s.view(ids.shape), lv.view(ids.shape), p.view(ids.shape)

    def _all_cards(self):
        parts = ([self.base] if self.base.shape[0] else []) + ([torch.stack(self.pend)] if self.pend else [])
        if not parts:
            return self.base
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts)

    def _eligible(self, cut):
        m = torch.tensor([self.prefix_len(c) for c in cut.tolist()], device=cut.device)
        return torch.arange(self.n, device=cut.device)[None] < m[:, None]

    def scores_all(self, q, cut):
        """全部可检索条目的点积（可求导）。不可检索处为 -inf。"""
        return (q @ self._all_cards().T).masked_fill(~self._eligible(cut), float("-inf"))

    def candidates(self, q, cut, M):
        """q [Nq,D]（已量化的浮点）；cut [Nq] long。返回 ids [Nq,M]（-1 补位）、dots [Nq,M]（可求导）。"""
        Nq = q.shape[0]
        if self.n == 0:
            return torch.full((Nq, M), -1, dtype=torch.long, device=q.device), q.new_zeros(Nq, M)
        dots = self.scores_all(q, cut)
        Mk = min(M, self.n)
        val, idx = dots.sort(dim=1, descending=True, stable=True)      # 同分取下标小的，和 Rust 库一致
        val, idx = val[:, :Mk], idx[:, :Mk]
        bad = torch.isinf(val)
        idx, val = idx.masked_fill(bad, -1), val.masked_fill(bad, 0.0)
        if Mk < M:
            idx = torch.cat([idx, torch.full((Nq, M - Mk), -1, dtype=torch.long, device=idx.device)], 1)
            val = torch.cat([val, val.new_zeros(Nq, M - Mk)], 1)
        return idx, val

    def cards(self, ids):
        """ids 任意形状（-1 处为 0）→ [*ids.shape, D]，可求导。"""
        if self.n == 0:
            return self.base.new_zeros((*ids.shape, self.D))
        cards = self._all_cards()
        return cards[ids.clamp(min=0)] * (ids >= 0)[..., None].to(cards.dtype)

    def fetch(self, ids, p):
        """ids：整数列表；p：查询句末的绝对位置。返回内容列表（-1 处 None）。
        0 层的句子带同一层的下一句，但只有下一句严格早于 p 才带（与怎么切块无关）。"""
        out = []
        for j in ids:
            if j < 0:
                out.append(None)
                continue
            c, k = self.content[j], self.nxt[j]
            if self.level[j] == 0 and k >= 0 and self.end_pos[k] <= p - 1:
                c = torch.cat([c, self.content[k]])
            out.append(c)
        return out
