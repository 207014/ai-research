"""在真实前向里被动取量：钩子不改任何输出；所有中间量按 (层, 名字) 落进 cur。
取到的量再按模型同式重算少数中间量（SWA 的注意力权重），自检里与真实前向逐项对拍。"""
import torch
import torch.nn.functional as F

from life.model.attn import rope
from life.model.gdn import gdn_chunk, gdn_recurrent
from life.model.lib import TorchLibrary
from life.model.model import FFN


class Capture:
    def __init__(self, model):
        self.model, self.cur, self.handles = model, {}, []
        cfg = model.cfg

        def out_hook(l, name):
            def f(mod, inp, out):
                self.cur[(l, name)] = out.detach() if torch.is_tensor(out) else out
            return f

        def in_hook(l, name):
            def f(mod, inp, kwargs=None):
                self.cur[(l, name)] = inp[0].detach()
            return f

        def args_hook(l, name):
            def f(mod, inp, kwargs):
                self.cur[(l, name)] = tuple(inp)
            return f

        def add(mod, f, pre=False):
            self.handles.append(mod.register_forward_pre_hook(f, with_kwargs=True) if pre else mod.register_forward_hook(f))

        for l, blk in enumerate(model.blocks):
            add(blk.n1, in_hook(l, "x"), pre=True)      # 块的输入
            add(blk.n1, out_hook(l, "xn"))               # 归一化后的混合器输入
            if blk.kind == "G":
                g = blk.mix
                add(g.wv, in_hook(l, "xn_raw"), pre=True)   # 进 wv 的量（= 归一化输入）
                add(g.onorm, in_hook(l, "o"), pre=True)     # 预归一的头输出 [B,T,H,dv]
                add(g.wo, in_hook(l, "u"), pre=True)        # 进门 wo 的量
            else:
                a = blk.mix
                add(a, args_hook(l, "swa"), pre=True)       # (xn, pos, window, cache)
                add(a.wq, out_hook(l, "q"))                 # 查询投影输出（重算注意力权重用）
                add(a.wk, out_hook(l, "k"))
                add(a.wv, out_hook(l, "v"))                 # 值投影输出 [B,T,Hkv·dh]
                add(a.wo, in_hook(l, "o"), pre=True)        # 进门 wo 的量
                add(blk.cross, args_hook(l, "cross"), pre=True)   # (x, plan, kv, qadd)
                add(blk.cross.wo, in_hook(l, "mkey"), pre=True)   # MemRead 进门 wo 的量 [NS,G,D]
            if isinstance(blk.ffn, FFN):
                add(blk.ffn.w1, in_hook(l, "xf"), pre=True)
            else:
                add(blk.ffn, in_hook(l, "xf"), pre=True)
        add(model.fnorm, out_hook("top", "n"))

    def begin(self):
        self.cur = {}

    def end(self):
        rec = {l: {} for l in range(self.model.cfg.n_layers)}
        for (l, name), t in self.cur.items():
            if l != "top":
                rec[l][name] = t
        rec["n"] = self.cur[("top", "n")]
        self.cur = {}
        return rec

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def gdn_run(g, xn, st):
    """GDN.forward 的同式重算（逐式照抄）：返回预归一输出 o [B,T,H,dv]、进门 wo 的量 u [B,T,H·dv]、
    q/k/β/g、输出门，以及新状态。st 为 None 时从零状态起。"""
    B, T, _ = xn.shape
    H, Hk, dk, dv = g.H, g.Hk, g.dk, g.dv
    st = st or g.init_state(B, xn.device, xn.dtype)
    qkv = torch.cat([g.wq(xn), g.wk(xn), g.wv(xn)], -1)
    cin = torch.cat([st["conv"].to(qkv.dtype), qkv], 1)
    z = F.silu(g.conv(cin.transpose(1, 2)).transpose(1, 2))
    q, k, v = z.split([Hk * dk, Hk * dk, H * dv], -1)
    q = g._norm_qk(q, (B, T)) * dk ** -0.5
    k = g._norm_qk(k, (B, T))
    v = v.view(B, T, H, dv).transpose(1, 2)
    if Hk != H:
        rep = H // Hk
        q, k = q.repeat(1, rep, 1, 1), k.repeat(1, rep, 1, 1)
    beta = torch.sigmoid(g.wb(xn)).transpose(1, 2)
    gg = (-g._decay_scale() * g.A_log.exp() * F.softplus(g.wa(xn) + g.dt_bias)).transpose(1, 2)
    # 与 GDN.forward 的 impl="auto" 同一条件：小窗口或 DML 上走逐步递推（全程在设备上，不回 CPU）
    if T <= 4 or xn.device.type == "privateuseone":
        o, S = gdn_recurrent(q, k, v, gg, beta, st["S"])
    else:
        o, S = gdn_chunk(q, k, v, gg, beta, st["S"], C=g.cfg.chunk)
    gate = torch.sigmoid(g.wg(xn)).view(B, T, H, dv)
    u = (g.onorm(o.transpose(1, 2)) * gate).reshape(B, T, H * dv)
    return {"o": o, "u": u, "q": q, "k": k, "v": v, "beta": beta, "gg": gg, "gate": gate,
            "p": z[..., -H * dv:].view(B, T, H, dv).transpose(1, 2),          # 值通道的预激活（对拍用）
            "S": S, "conv": cin[:, -(g.cfg.conv_k - 1):]}


def gdn_mix_matrix(q, k, gg, beta):
    """GDN 的混合矩阵 A[b,h,t,s] = c(t,s)·(q_t·k_s)：窗口内 o(t) = Σ_{s≤t} A(t,s)·v(s) + e^{Σg}·S0ᵀq_t，对 v 严格线性。

    delta 递推 S_t = g_t·S_{t-1} + k_t·(β_t(v_t − g_t·S_{t-1}ᵀk_t))ᵀ 展开成 S_t = e^{Σ_{r≤t} g_r}·S0 + Σ_s c(t,s)·k_s·v_sᵀ：
    c(t,t) = β_t，c(t,s) = g_t·c(t−1,s)·(1 − β_t·k_t·k_s) —— c 只含 q,k,β,g，**不含 v**。
    训练器用「拿任意 X 当值跑一遍 delta 递推」来算 Σ_s a(t,s)·X(s)（见 solvers._wv_gdn）；本函数只用于自检对拍。"""
    T = q.shape[-2]
    i = torch.arange(T, device=q.device)
    lower, upper, diag = (i[:, None] >= i[None, :]).to(q.dtype), (i[:, None] <= i[None, :]).to(q.dtype), i[:, None] == i[None, :]
    kk = q @ k.transpose(-1, -2)
    L = torch.log1p(-(beta[..., :, None] * (k @ k.transpose(-1, -2))).clamp(max=1 - 1e-6)) * (~diag)   # log(1 − β_r·k_r·k_s)，r=s 不算
    C = lower @ L                                                            # Σ_{r≤t} L[r,s]
    Cs = (C * diag).sum(-1)                                                  # Σ_{r≤s} L[r,s]（要扣掉的那一段）
    Gc = gg @ upper                                                           # Σ_{r≤t} g_r
    logc = Gc[..., :, None] - Gc[..., None, :] + C - Cs[..., None, :] + torch.log(beta.clamp(min=1e-12))[..., None, :]
    return (kk * logc.exp()) * lower


def gdn_state_matrix(q, k, gg, beta):
    """继承状态对 o 的贡献的系数：o(t) 里来自窗口开头快权重 S0 的部分是 Σ_{r≤t} Ā(t,r)·(S0ᵀk_r)，
    Ā(t,r) = e^{Σ_{s≤t}g_s − Σ_{s≤r}g_s}·β_r·(q_t·k_r)。与 A 的差别：没有 (1 − β·k·k) 那串乘子。"""
    T = q.shape[-2]
    i = torch.arange(T, device=q.device)
    lower, upper = (i[:, None] >= i[None, :]).to(q.dtype), (i[:, None] <= i[None, :]).to(q.dtype)
    Gc = gg @ upper
    return (q @ k.transpose(-1, -2)) * beta[..., None, :] * (Gc[..., :, None] - Gc[..., None, :]).exp() * lower


def swa_from_capture(a, rec):
    """按 SWA.forward 同式重算注意力权重。返回 p_real [B,H,T,S]（真实位置）、p_sink [B,H,T,ns]、
    真实位置对应的输入 X [B,S,D]（前 Tc 行是缓存位置：它们的内容也由当前 wv 算出，wv 一改就要重算）。"""
    cfg = a.cfg
    xn, pos, window, cache = rec["swa"]
    B, T, _ = xn.shape
    H, Hkv, dh = a.H, a.Hkv, a.dh
    q = rope(rec["q"].view(B, T, H, dh), pos, cfg.rope_base, cfg.rope_dims).transpose(1, 2)
    k = rope(rec["k"].view(B, T, Hkv, dh), pos, cfg.rope_base, cfg.rope_dims)
    has = cache is not None and cache["k"].shape[1] > 0
    K = torch.cat([cache["k"], k], 1) if has else k
    P = torch.cat([cache["pos"], pos], 1) if has else pos
    Tc = K.shape[1] - T
    diff = pos[:, :, None] - P[:, None, :]
    mask = (diff >= 0) & (diff < window)
    Kh = K.transpose(1, 2)
    if Hkv != H:
        Kh = Kh.repeat_interleave(H // Hkv, 1)
    sc = (q @ Kh.transpose(-1, -2)) * dh ** -0.5
    ns = cfg.n_sink
    if ns:
        sk = a.sink_k.unsqueeze(0)
        if Hkv != H:
            sk = sk.repeat_interleave(H // Hkv, 1)
        sc = torch.cat([(q @ sk.transpose(-1, -2)) * dh ** -0.5, sc], -1)
        mask = torch.cat([torch.ones(B, T, ns, dtype=torch.bool, device=xn.device), mask], 2)
    p = torch.softmax(sc.masked_fill(~mask[:, None], float("-inf")), -1)
    X = torch.cat([rec["hist_xn"][:, -Tc:], xn], 1) if has else xn
    return {"p": p[..., ns:], "psink": p[..., :ns], "X": X, "xn": xn, "has": has, "v_cache": cache["v"] if has else None}


def _zero_hist(model, B, device):
    """每个 chunk 开一座新库，所以卷积历史与注意力缓存都从零起。"""
    cfg = model.cfg
    out = {}
    for l, blk in enumerate(model.blocks):
        keep = cfg.conv_k - 1 if blk.kind == "G" else max(cfg.window_max - 1, 1)
        out[l] = {"xn": torch.zeros(B, keep, cfg.d, device=device)}
    return out


@torch.no_grad()
def collect_chunk(model, cap, source, T, windows, device):
    """跑 len(windows) 个窗口的真实前向（eval 模式：检索不加 Gumbel 噪声、PKM 不探索）。
    返回 (各窗口的量, 训练损失)。每个窗口记下它开始时混合器的状态（st0/kv0）与它用到的历史输入。"""
    cfg = model.cfg
    B = source.B
    ctx = model.new_ctx(B, [TorchLibrary(cfg.card_dim, device=device) for _ in range(B)])
    hist = _zero_hist(model, B, device)
    recs, tot, n = [], 0.0, 0
    for w in windows:
        x, y, _ = source.next(T)
        st0 = {l: {k: v.detach() for k, v in ctx.gdn[l].items()} for l in ctx.gdn}
        kv0 = {l: {k: v.detach() for k, v in ctx.kv[l].items()} for l in ctx.kv}
        cap.begin()
        out = model(x.to(device), ctx, targets=y.to(device), window=w, opt={})
        rec = cap.end()
        rec["ids"], rec["y"], rec["xl"] = x.to(device), y.to(device), out["h"]
        rec["st0"], rec["kv0"] = st0, kv0
        new_hist = {}
        for l, blk in enumerate(model.blocks):
            keep = cfg.conv_k - 1 if blk.kind == "G" else max(cfg.window_max - 1, 1)
            rec[l]["hist_xn"] = hist[l]["xn"]                 # 这个窗口用到的历史输入（缓存位置 / 卷积尾巴）
            new_hist[l] = {"xn": torch.cat([hist[l]["xn"], rec[l]["xn"][:, -keep:]], 1)[:, -keep:]}
        hist = new_hist
        tot += float(out["nll"].sum())
        n += out["nll"].numel()
        recs.append(rec)
    return recs, tot / n
