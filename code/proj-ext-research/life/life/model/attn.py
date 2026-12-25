"""A 层的两样注意力：滑窗注意力（钉住的锚点、RoPE、跨段缓存）与读记忆（GCA 式：每个借回的条目单独做注意力，再按检索权重融合）。

读记忆不并进滑窗的 softmax：一个段（两个查询之间）里的 token 共用同一批借回的条目，所以按段成批算，每个 token 只和自己这一段的
条目打分；并进一个 softmax 的话，每个 token 要和窗口里所有借回的行打分，S0 上多算约 17 倍。条目内容就是库里存下的第 2 层激活，
这里只做 K/V 投影，不重新编码。
"""
import torch
from life.gpu.dml_fix import sigmoid as _sigmoid
import torch.nn as nn
import torch.nn.functional as F


def rope(x, pos, base=10000.0, dims=0, half_split=True):
    """x [B,T,H,dh]，pos [B,T]。角度精度随 x.dtype：float64 模型用 float64（一生位置会很大），
    float32 模型用 float32（短序列足够，且 DirectML GPU 不支持 float64）。旋转数学不变。
    dims=0：全维旋转，(i, i+dh/2) 配对（旧行为，half_split 无关）。
    dims>0：部分 RoPE——只旋转每头前 dims 维，配对 (i, i+dims/2)（NeoX 式；非旋转维保内容匹配）。"""
    dh = x.shape[-1]
    nd = dims if dims > 0 else dh
    half = nd // 2
    cdt = torch.float64 if x.dtype == torch.float64 else torch.float32
    freqs = base ** (-torch.arange(half, device=x.device, dtype=cdt) / half)
    ang = pos[..., None].to(cdt) * freqs
    cos, sin = ang.cos()[:, :, None, :].to(x.dtype), ang.sin()[:, :, None, :].to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:nd]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return rot if nd == dh else torch.cat([rot, x[..., nd:]], -1)


class SWA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D, H, dh = cfg.d, cfg.heads, cfg.dk
        self.cfg, self.H, self.dh = cfg, H, dh
        self.Hkv = cfg.kv_heads or H
        assert H % self.Hkv == 0, "q 头数必须是 kv 头数的整数倍（GQA h//(H/Hkv)）"
        self.wq = nn.Linear(D, H * dh, bias=False)
        self.wk = nn.Linear(D, self.Hkv * dh, bias=False)
        self.wv = nn.Linear(D, self.Hkv * dh, bias=False)
        self.wo = nn.Linear(H * dh, D, bias=False)
        if cfg.attn_gate:
            self.wg = nn.Linear(D, H * dh, bias=False)     # 输出门：out·sigmoid(wg x)（源注意力原语）
        if cfg.kv_heads:                                    # GQA 模式配 q/k RMSNorm（源语义，γ 可写律编入）
            self.qn = nn.RMSNorm(dh, eps=1e-6)
            self.kn = nn.RMSNorm(dh, eps=1e-6)
        self.sink_k = nn.Parameter(torch.randn(self.Hkv, cfg.n_sink, dh) * 0.02)   # 永远不被挤出窗口的学出来的锚点
        self.sink_v = nn.Parameter(torch.randn(self.Hkv, cfg.n_sink, dh) * 0.02)

    def forward(self, x, pos, window, cache):
        B, T, _ = x.shape
        H, Hkv, dh = self.H, self.Hkv, self.dh
        cfg = self.cfg
        q = self.wq(x).view(B, T, H, dh)
        k = self.wk(x).view(B, T, Hkv, dh)
        if cfg.kv_heads:
            q, k = self.qn(q), self.kn(k)
        q = rope(q, pos, cfg.rope_base, cfg.rope_dims)
        k = rope(k, pos, cfg.rope_base, cfg.rope_dims)
        v = self.wv(x).view(B, T, Hkv, dh)
        if cache is not None:
            K, V, P = torch.cat([cache["k"], k], 1), torch.cat([cache["v"], v], 1), torch.cat([cache["pos"], pos], 1)
        else:
            K, V, P = k, v, pos
        cap = cfg.window_max if cfg.window_max > 0 else K.shape[1]     # 0 = 不设上限（长上下文）
        a = max(0, K.shape[1] - (cap - 1))          # 只留最近 cap-1 个
        new_cache = {"k": K[:, a:].detach(), "v": V[:, a:].detach(), "pos": P[:, a:]}
        diff = pos[:, :, None] - P[:, None, :]
        mask = (diff >= 0) & (diff < window)
        ns = cfg.n_sink
        if ns:
            sk = self.sink_k.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)
            sv = self.sink_v.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)
            K, V = torch.cat([sk, K], 1), torch.cat([sv, V], 1)
            mask = torch.cat([torch.ones(B, T, ns, dtype=torch.bool, device=x.device), mask], 2)
        if Hkv != H:                                # GQA：kv 头平铺到 q 头（h // (H/Hkv)）；[B,T,Hkv,dh]→[B,T,H,dh]
            rep = H // Hkv
            K, V = K.repeat_interleave(rep, 2), V.repeat_interleave(rep, 2)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2), attn_mask=mask[:, None])
        o = o.transpose(1, 2).reshape(B, T, H * dh)
        if cfg.attn_gate:
            o = o * torch.sigmoid(self.wg(x))
        return self.wo(o), new_cache


class MemKV(nn.Module):
    """记忆条目（存下来的第 2 层激活 [L, D]）→ K/V。全模型一份，两个 A 层共用。
    dim：条目宽度（默认 cfg.d；宽残差编译身体 = cfg.d_res）。"""

    def __init__(self, cfg, dim=None):
        super().__init__()
        D = dim or cfg.d
        self.H, self.dh = cfg.heads, D // cfg.heads
        self.norm = nn.RMSNorm(D)
        self.pk = nn.Embedding(2 * cfg.unit_cap + 2, D)        # 条目内的位置 1..L（句子带下一句最长 2·unit_cap）
        nn.init.normal_(self.pk.weight, std=0.02)
        self.wK, self.wV = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)

    def forward(self, h):
        NI, L, _ = h.shape
        hn = self.norm(h + self.pk(torch.arange(1, L + 1, device=h.device))[None])
        return self.wK(hn).view(NI, L, self.H, self.dh), self.wV(hn).view(NI, L, self.H, self.dh)


class MemRead(nn.Module):
    """每个借回的条目单独做注意力，再按检索分数的 softmax 加权融合；身份槽按学出来的门加进来。
    每个条目里有一个“空 key”（softmax-off-by-one），可以无视借回的内容；输出投影零初始化，起步等于没有这一层。
    dim：残差宽度（默认 cfg.d；宽残差编译身体 = cfg.d_res）。"""

    def __init__(self, cfg, dim=None):
        super().__init__()
        D = dim or cfg.d
        self.H, self.dh = cfg.heads, D // cfg.heads
        self.wq = nn.Linear(D, D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        nn.init.zeros_(self.wo.weight)
        self.id_gate = nn.Parameter(torch.zeros(cfg.n_ident))

    def forward(self, x, plan, kv, qadd):
        """x [B,T,D]（已归一化）；qadd [B,T,D] 句内位置嵌入，只加在 query 上（让“第 j 个字”对上条目里的“第 o 个字”）；
        plan：grp [NS,G]（每段的 token 平铺下标，-1 补位）、seg_i [NS,m]（每段借了哪几条，-1 = 没有）、
        seg_w [NS,m]（检索权重；身份槽的位置是 1，在这里乘门）、mask [NI,L]（条目里的真 token）。"""
        B, T, D = x.shape
        gi, si = plan["grp"], plan["seg_i"]
        NS, G = gi.shape
        valid, bv = gi >= 0, si >= 0
        q = self.wq((x + qadd).reshape(B * T, D)[gi.clamp(min=0)]).view(NS, G, self.H, self.dh)
        K, V = kv
        s0 = si.clamp(min=0)
        Ks, Vs = K[s0], V[s0]                                   # [NS,m,L,H,dh]
        km = plan["mask"][s0] & bv[..., None]
        sc = torch.einsum("nghd,nmlhd->nhgml", q, Ks) * self.dh ** -0.5
        sc = sc.masked_fill(~km[:, None, None], float("-inf"))
        sc = torch.cat([sc, sc.new_zeros(*sc.shape[:-1], 1)], -1)
        p = torch.softmax(sc, -1)[..., :-1]
        o = torch.einsum("nhgml,nmlhd->nhgmd", p, Vs)
        w = plan["seg_w"] * torch.cat([x.new_ones(si.shape[1] - len(self.id_gate)), _sigmoid(self.id_gate)]) * bv.to(x.dtype)
        o = self.wo(torch.einsum("nhgmd,nm->nghd", o, w.to(o.dtype)).reshape(NS, G, D))
        out = x.new_zeros(B * T, D)
        return out.index_add_(0, gi[valid], o[valid]).view(B, T, D)
