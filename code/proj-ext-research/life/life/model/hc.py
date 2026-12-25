"""宽残差接口原语（50 号）：多流残差坐标 ↔ 单流原语输入。

我们架构的扩展：残差流可以是 s 条 d 维坐标的拼接（d_res = s·d）。
原语（GDN/SWA/FFN/PKM）仍在 d 维上算；进出经 HC 读写门。

HCRead（读门）：每条流各自 RMS 归一（γ 逐流），内容门控混成一条 d 维输入，
  同时产出 s 个写回增益（inject）。数学：
    xn_c = RMS(R_c)·γ_c
    li   = W_down @ vec(xn) / s          （瓶颈维 = hub + s）
    lo   = silu(li[:hub]); inj = li[hub:hub+s]
    gate = W_up @ lo                      （s·d）
    mixed = mean_c(xn_c · sigmoid(gate_c))
HCWrite（写回）：R_c += 2·sigmoid(inj_c)·out（同一 out 广播各流，增益逐流）。

这不是照搬谁的架构：这是我们残差流的接口原语，参数由写律编译（见 life/compile）。
s=1 时退化为「RMSNorm + 门控」的单流读门。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from life.gpu.dml_fix import sigmoid as _sigmoid


class HCRead(nn.Module):
    def __init__(self, d, streams, hub=256, with_inject=True):
        super().__init__()
        self.d, self.s, self.hub = d, streams, hub
        self.with_inject = with_inject
        self.gamma = nn.Parameter(torch.ones(streams, d))
        self.down = nn.Linear(streams * d, hub + (streams if with_inject else 0), bias=False)
        self.up = nn.Linear(hub, streams * d, bias=False)

    def forward(self, x):
        """x [B,T,s·d] → (mixed [B,T,d], inject [B,T,s] 或 None)。"""
        B, T, _ = x.shape
        d, s = self.d, self.s
        r = x.view(B, T, s, d)
        xn = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gamma
        li = self.down(xn.reshape(B, T, s * d)) / s
        lo = F.silu(li[..., : self.hub])
        inj = li[..., self.hub : self.hub + s] if self.with_inject else None
        gate = self.up(lo).view(B, T, s, d)
        mixed = (xn * _sigmoid(gate)).mean(2)
        return mixed, inj


def hc_write(x, out, inj):
    """x [B,T,s·d]，out [B,T,d]，inj [B,T,s] → 新残差（同 out 广播，逐流增益）。"""
    B, T, _ = x.shape
    s = inj.shape[-1]
    d = out.shape[-1]
    g = (2 * _sigmoid(inj)).unsqueeze(-1).expand(B, T, s, d).reshape(B, T, s * d)
    return x + g * out.repeat(1, 1, s)


class StreamRMSNorm(nn.Module):
    """逐流 RMSNorm（s 条 d 维坐标各自归一，γ 逐流）。输出仍是拼接宽向量。"""

    def __init__(self, d, streams):
        super().__init__()
        self.d, self.s = d, streams
        self.gamma = nn.Parameter(torch.ones(streams, d))

    def forward(self, x):
        B, T, _ = x.shape
        r = x.view(B, T, self.s, self.d)
        xn = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gamma
        return xn.reshape(B, T, self.s * self.d)