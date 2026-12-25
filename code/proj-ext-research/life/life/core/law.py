"""统一联想律层（Gated DeltaNet 族，30号 §6.1 / 33号 Grazzi 修正）。
一个写律统一记忆/检索/学习/遗忘：S_t = exp(g_t)·S_{t-1} + k_t ⊗ β_t·(v_t − S_{t-1}ᵀk_t)。
读 Sᵀq = 检索/预测；误差 (v−Sᵀk) 驱动写 = 学习；exp(g) 衰减 = 遗忘。β∈[0,2] 负特征值解锁 state-tracking。
递推与分块并行数学相同（移植 life 已验 gdn 算法，自包含）。"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def delta_recurrent(q, k, v, g, beta, S):
    """q,k [B,H,T,dk]（q 已缩放）；v [B,H,T,dv]；g,beta [B,H,T]；S [B,H,dk,dv]。
    误差驱动写：e=v−Sᵀk，S+=k⊗βe。读 Sᵀq=检索/预测，exp(g)衰减=遗忘。"""
    outs = []
    for t in range(q.shape[2]):
        S = S * g[:, :, t].exp()[..., None, None]
        kv = (S * k[:, :, t, :, None]).sum(-2)
        e = v[:, :, t] - kv
        delta = e * beta[:, :, t, None]
        S = S + k[:, :, t, :, None] * delta[:, :, None, :]
        outs.append((S * q[:, :, t, :, None]).sum(-2))
    return torch.stack(outs, 2), S


def delta_chunk(q, k, v, g, beta, S, C=64):
    B, H, T, dk = q.shape
    pad = (-T) % C
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))
    N = q.shape[2] // C
    q, k, v = (x.reshape(B, H, N, C, -1) for x in (q, k, v))
    g, beta = g.reshape(B, H, N, C), beta.reshape(B, H, N, C)
    vb, kb = v * beta[..., None], k * beta[..., None]
    gc = g.cumsum(-1)
    decay = (gc[..., :, None] - gc[..., None, :]).tril().exp().tril()
    A = -((kb @ k.transpose(-1, -2)) * decay).tril(-1)
    eye = torch.eye(C, dtype=q.dtype, device=q.device)
    Tm = torch.linalg.solve_triangular(eye - A, eye.expand_as(A), upper=False, unitriangular=True)
    u = Tm @ vb
    w = Tm @ (kb * gc.exp()[..., None])
    outs = []
    for n in range(N):
        qn, kn = q[:, :, n], k[:, :, n]
        attn = ((qn @ kn.transpose(-1, -2)) * decay[:, :, n]).tril()
        v_new = u[:, :, n] - w[:, :, n] @ S
        outs.append((qn * gc[:, :, n, :, None].exp()) @ S + attn @ v_new)
        last = gc[:, :, n, -1]
        S = S * last.exp()[..., None, None] + (kn * (last[..., None] - gc[:, :, n]).exp()[..., None]).transpose(-1, -2) @ v_new
    o = torch.stack(outs, 2).reshape(B, H, N * C, -1)
    return o[:, :, :T], S


class DeltaLayer(nn.Module):
    """一层统一联想律。慢网投影（wq/wk/wv/wb/wa/wg/wo）由外层梯度元学；S 前向写（记忆=可写梯度）。"""

    def __init__(self, cfg, band=(1.4, 140.0)):
        super().__init__()
        D, H, dk, dv = cfg.d, cfg.heads, cfg.dk, cfg.dv
        self.cfg, self.H, self.dk, self.dv = cfg, H, dk, dv
        self.beta_max = cfg.beta_max
        self.wq = nn.Linear(D, H * dk, bias=False)
        self.wk = nn.Linear(D, H * dk, bias=False)
        self.wv = nn.Linear(D, H * dv, bias=False)
        self.C = H * (2 * dk + dv)
        self.conv = nn.Conv1d(self.C, self.C, cfg.conv_k, groups=self.C, bias=False)
        self.wb = nn.Linear(D, H)
        self.wa = nn.Linear(D, H)
        hl = torch.empty(H).uniform_(math.log(band[0]), math.log(band[1])).exp()
        self.A_log = nn.Parameter((math.log(2.0) / hl).log())
        self.dt_bias = nn.Parameter(torch.full((H,), 0.5413))
        self.wg = nn.Linear(D, H * dv, bias=False)
        self.wo = nn.Linear(H * dv, D, bias=False)
        self.wo.weight.data.mul_(0.3)

    def init_state(self, B, device=None, dtype=torch.float32):
        return {"S": torch.zeros(B, self.H, self.dk, self.dv, device=device, dtype=dtype),
                "conv": torch.zeros(B, self.cfg.conv_k - 1, self.C, device=device, dtype=dtype)}

    def forward(self, x, st=None, impl="auto"):
        B, T, _ = x.shape
        st = st or self.init_state(B, x.device, x.dtype)
        qkv = torch.cat([self.wq(x), self.wk(x), self.wv(x)], -1)
        cin = torch.cat([st["conv"].to(qkv.dtype), qkv], 1)
        new_conv = cin[:, -(self.cfg.conv_k - 1):]
        qkv = F.silu(self.conv(cin.transpose(1, 2)).transpose(1, 2))
        H, dk, dv = self.H, self.dk, self.dv
        q, k, v = qkv.split([H * dk, H * dk, H * dv], -1)
        q = F.normalize(q.view(B, T, H, dk), dim=-1).transpose(1, 2) * dk ** -0.5
        k = F.normalize(k.view(B, T, H, dk), dim=-1).transpose(1, 2)
        v = v.view(B, T, H, dv).transpose(1, 2)
        beta = self.beta_max * torch.sigmoid(self.wb(x)).transpose(1, 2)   # β∈[0,2] Grazzi
        g = (-self.A_log.exp() * F.softplus(self.wa(x) + self.dt_bias)).transpose(1, 2)
        use_rec = impl == "recurrent" or (impl == "auto" and T <= 4)
        if use_rec:
            o, S = delta_recurrent(q, k, v, g, beta, st["S"])
        else:
            o, S = delta_chunk(q, k, v, g, beta, st["S"], C=self.cfg.chunk)
        # 去 onorm：归一化抹掉规则电路所需幅度信息，阻止 grok（消融实证 0.05→0.92）。稳定靠 wo 小初始化+残差。
        o = o.transpose(1, 2) * torch.sigmoid(self.wg(x)).view(B, T, H, dv)
        return x + self.wo(o.reshape(B, T, H * dv)), {"S": S, "conv": new_conv}