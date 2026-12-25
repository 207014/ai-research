"""门控 delta 层（GDN）：S_t = g_t S_{t-1} + k_t (β_t (v_t − (g_t S_{t-1})ᵀ k_t))ᵀ。S 就是快权重：每读一个 token 写一次，不用反向传播。

两种算法：逐步递推（T 小时）和分块并行（训练）。两者数学上相同，测试里逐位对照。
"""
import math
import torch
from life.gpu.dml_fix import sigmoid as _sigmoid, softplus as _softplus
import torch.nn as nn
import torch.nn.functional as F


def gdn_recurrent(q, k, v, g, beta, S):
    """q,k [B,H,T,dk]（q 已缩放）；v [B,H,T,dv]；g,beta [B,H,T]；S [B,H,dk,dv]。"""
    outs = []
    for t in range(q.shape[2]):
        S = S * g[:, :, t].exp()[..., None, None]
        kv = (S * k[:, :, t, :, None]).sum(-2)
        delta = (v[:, :, t] - kv) * beta[:, :, t, None]
        S = S + k[:, :, t, :, None] * delta[:, :, None, :]
        outs.append((S * q[:, :, t, :, None]).sum(-2))
    return torch.stack(outs, 2), S


def _tril(x, diagonal=0):
    """DML 的 tril 崩（无消息）；非 CPU 用下三角 mask 乘替代（数值等价）。CPU 原样。"""
    if x.device.type == "cpu":
        return x.tril(diagonal)
    n, m = x.shape[-2], x.shape[-1]
    mask = (torch.arange(n, device=x.device)[:, None] + diagonal >= torch.arange(m, device=x.device)[None, :])
    return x * mask.to(x.dtype)


class _CpuSolveTri(torch.autograd.Function):
    """DML 的 solve_triangular CPU回退反向崩（空消息）⇒ 显式 CPU 岛：
    前向搬 CPU 解，反向用 dA=tril(Tᵀ dT Tᵀ, -1)（T=(I-A)^{-1}）。CPU 不走此路。"""
    @staticmethod
    def forward(ctx, A):
        Ac = A.detach().cpu()
        eyeC = torch.eye(A.shape[-1], dtype=Ac.dtype)
        T = torch.linalg.solve_triangular(eyeC - Ac, eyeC.expand_as(Ac), upper=False, unitriangular=True)
        ctx.save_for_backward(T.to(A.device))
        return T.to(A.device)

    @staticmethod
    def backward(ctx, dT):
        T, = ctx.saved_tensors
        dA = T.transpose(-1, -2) @ dT @ T.transpose(-1, -2)
        return _tril(dA, -1)


def _solve_tri(eye_minus_A, eye):
    if eye_minus_A.device.type == "cpu":
        return torch.linalg.solve_triangular(eye_minus_A, eye, upper=False, unitriangular=True)
    # eye_minus_A = I - A ⇒ A = I - eye_minus_A
    A = eye - eye_minus_A
    return _CpuSolveTri.apply(A)


def _cumsum_last(x):
    """DML 的 cumsum 反向硬崩；非 CPU 用上三角 ones matmul 替代（gc=g@U, U[j,i]=1 if j<=i）。
    CPU 原样 cumsum。"""
    if x.device.type == "cpu":
        return x.cumsum(-1)
    n = x.shape[-1]
    U = torch.triu(torch.ones(n, n, dtype=x.dtype)).to(x.device)
    return x @ U


def gdn_chunk(q, k, v, g, beta, S, C=64):
    B, H, T, dk = q.shape
    pad = (-T) % C
    if pad:   # g=0、beta=0 的补位步是空操作
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))
    N = q.shape[2] // C
    q, k, v = (x.reshape(B, H, N, C, -1) for x in (q, k, v))
    g, beta = g.reshape(B, H, N, C), beta.reshape(B, H, N, C)
    vb, kb = v * beta[..., None], k * beta[..., None]
    gc = _cumsum_last(g)
    decay = _tril(_tril(gc[..., :, None] - gc[..., None, :]).exp())
    A = -_tril((kb @ k.transpose(-1, -2)) * decay, -1)
    eye = torch.eye(C, dtype=q.dtype)   # DML 的 eye 直造异常（0维）；CPU 造再搬
    eye = eye.to(q.device)
    Tm = _solve_tri(eye - A, eye.expand_as(A))
    u = Tm @ vb
    w = Tm @ (kb * gc.exp()[..., None])
    outs = []
    for n in range(N):
        qn, kn = q[:, :, n], k[:, :, n]
        attn = _tril((qn @ kn.transpose(-1, -2)) * decay[:, :, n])
        v_new = u[:, :, n] - w[:, :, n] @ S
        outs.append((qn * gc[:, :, n, :, None].exp()) @ S + attn @ v_new)
        last = gc[:, :, n, -1]
        S = S * last.exp()[..., None, None] + (kn * (last[..., None] - gc[:, :, n]).exp()[..., None]).transpose(-1, -2) @ v_new
    o = torch.stack(outs, 2).reshape(B, H, N * C, -1)
    return o[:, :, :T], S


class GDN(nn.Module):
    def __init__(self, cfg, band=(1.4, 140.0)):
        """band：本层各头的初始半衰期范围（token）。逐层变长，下层记字词，上层记很长一段时间（生命状态）。
        接口扩展（50 号）：gdn_kv_heads>0 时 q/k 头数 = kv_heads、v 头 = heads（k 头 h%kv_heads 广播，GQA 式）；
        gdn_zero_decay=True 时每头一个可学开关 a_scale∈[0,1]（sigmoid 参数化），0 = 永不衰减头。"""
        super().__init__()
        D = cfg.d
        H = cfg.gdn_heads or cfg.heads
        dk = cfg.gdn_dk or cfg.dk
        dv = cfg.gdn_dv or cfg.dv
        self.cfg, self.H, self.dk, self.dv = cfg, H, dk, dv
        self.Hk = cfg.gdn_kv_heads or H
        assert H % self.Hk == 0, "v 头数必须是 k 头数的整数倍（h%Hk 广播）"
        self.wq = nn.Linear(D, self.Hk * dk, bias=False)
        self.wk = nn.Linear(D, self.Hk * dk, bias=False)
        self.wv = nn.Linear(D, H * dv, bias=False)
        self.C = self.Hk * 2 * dk + H * dv
        self.conv = nn.Conv1d(self.C, self.C, cfg.conv_k, groups=self.C, bias=False)
        self.wb = nn.Linear(D, H)
        self.wa = nn.Linear(D, H)
        hl = torch.empty(H).uniform_(math.log(band[0]), math.log(band[1])).exp()     # 半衰期在范围内对数均匀
        self.A_log = nn.Parameter((math.log(2.0) / hl).log())                         # softplus(dt_bias)=1 ⇒ 每拍衰减 2^(-1/hl)
        self.dt_bias = nn.Parameter(torch.full((H,), 0.5413))                          # softplus(0.5413) = 1
        if cfg.gdn_zero_decay:
            self.a_logit = nn.Parameter(torch.full((H,), 30.0))                       # sigmoid(30)=1（fp32）＝旧行为；编译可置 -30 精确关（sigmoid(-30)≈9e-14）
        else:
            self.a_logit = None
        self.wg = nn.Linear(D, H * dv, bias=False)
        self.onorm = nn.RMSNorm(dv, eps=cfg.gdn_eps)
        self.wo = nn.Linear(H * dv, D, bias=False)
        self.wo.weight.data.mul_(0.3)    # q、k 归一化 + onorm 使本层输出与输入尺度无关；小初始化让残差流里的词身份留得住
        # 52 号机制1（GDN 侧）：β_eff = β·σ(键方向写入累积)。默认关 = 旧行为逐位不变。
        # 成熟度按键方向算：每头维护键方向的写入累积范数 m_h（‖S_h‖ 的代理），σ=1/(1+(m/u0)^p)。
        self.maturity = cfg.gdn_maturity
        self.maturity_u0 = cfg.gdn_maturity_u0
        self.maturity_p = cfg.gdn_maturity_p

    def _decay_scale(self):
        return torch.sigmoid(self.a_logit) if self.a_logit is not None else 1.0

    def rest_rate(self):
        """没有输入时每拍的对数衰减（各头）：x=0 ⇒ g = -a_scale·exp(A_log)·softplus(wa.bias + dt_bias)。"""
        return -self._decay_scale() * self.A_log.exp() * _softplus(self.wa.bias + self.dt_bias)

    def init_state(self, B, device=None, dtype=torch.float32):
        return {"S": torch.zeros(B, self.H, self.dk, self.dv, device=device, dtype=dtype),
                "conv": torch.zeros(B, self.cfg.conv_k - 1, self.C, device=device, dtype=dtype)}

    def _norm_qk(self, x, shape):
        """L2 归一。默认 eps=1e-6 加在范数上（旧 F.normalize 语义，S0/S1 数值不变到 1e-7）；
        cfg.gdn_eps_in_sqrt=True 时 eps 加在平方和内（源语义，编译用）。"""
        B, T = shape
        v = x.view(B, T, self.Hk, self.dk)
        if self.cfg.gdn_eps_in_sqrt:
            n = torch.rsqrt(v.pow(2).sum(-1, keepdim=True) + self.cfg.gdn_eps)
        else:
            n = v.pow(2).sum(-1, keepdim=True).sqrt().clamp(min=self.cfg.gdn_eps).reciprocal()
        return (v * n).transpose(1, 2)

    def forward(self, x, st=None, impl="auto"):
        B, T, _ = x.shape
        st = st or self.init_state(B, x.device, x.dtype)
        qkv = torch.cat([self.wq(x), self.wk(x), self.wv(x)], -1)
        cin = torch.cat([st["conv"].to(qkv.dtype), qkv], 1)
        new_conv = cin[:, -(self.cfg.conv_k - 1):]
        qkv = F.silu(self.conv(cin.transpose(1, 2)).transpose(1, 2))
        H, Hk, dk, dv = self.H, self.Hk, self.dk, self.dv
        q, k, v = qkv.split([Hk * dk, Hk * dk, H * dv], -1)
        q = self._norm_qk(q, (B, T)) * dk ** -0.5
        k = self._norm_qk(k, (B, T))
        v = v.view(B, T, H, dv).transpose(1, 2)
        if Hk != H:                                   # k/q 头广播到 v 头（h % Hk ⇒ 平铺 [0..Hk-1, 0..Hk-1, …]）
            rep = H // Hk
            q = q.repeat(1, rep, 1, 1)
            k = k.repeat(1, rep, 1, 1)
        beta = _sigmoid(self.wb(x)).transpose(1, 2)
        if self.maturity:
            # 52 号：β_eff = β·σ(键方向写入累积)。成熟度 = 该头当前 S 的范数（写入累积-衰减平衡），
            # 按方向（每头）压成熟不压新：S 范数大（写过很多）⇒ σ 小 ⇒ 挤不动；新头 S≈0 ⇒ σ≈1 正常学。
            # 乘在 β 上（delta 的写入增益），非 loss，无外挂步骤。
            with torch.no_grad():
                m = st["S"].flatten(2).norm(dim=-1)              # [B,H] 每头写入累积范数
                sigma = 1.0 / (1.0 + (m / self.maturity_u0) ** self.maturity_p)
            beta = beta * sigma[..., None]
        g = (-self._decay_scale() * self.A_log.exp() * _softplus(self.wa(x) + self.dt_bias)).transpose(1, 2)
        use_rec = impl == "recurrent" or (impl == "auto" and (T <= 4 or x.device.type == "privateuseone"))
        o, S = (gdn_recurrent if use_rec else lambda *a: gdn_chunk(*a, C=self.cfg.chunk))(q, k, v, g, beta, st["S"])
        o = self.onorm(o.transpose(1, 2)) * _sigmoid(self.wg(x)).view(B, T, H, dv)
        return self.wo(o.reshape(B, T, H * dv)), {"S": S, "conv": new_conv}
