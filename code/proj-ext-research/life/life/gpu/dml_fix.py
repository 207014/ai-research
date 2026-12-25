"""DirectML 后端逐元素反向 bug 的干净补丁：sigmoid/softplus/tanh 收到非 contiguous 梯度时
按 contiguous 内存误读（实测差 ~0.7–1.6）。silu/exp 无此病。
修法：自定义 autograd.Function，backward 入口 dy.contiguous()，前向/反向数学与 torch 逐位同。
只在非 CPU 设备启用（CPU 走 torch 原生，逐位不变）。
用法：from life.gpu.dml_fix import sigmoid, softplus, tanh  （设备感知，CPU 自动回退原生）
"""
import torch
import torch.nn.functional as F


class _Sig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = torch.sigmoid(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, dy):
        y, = ctx.saved_tensors
        return dy.contiguous() * y * (1 - y)


class _Softplus(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = F.softplus(x)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        return dy.contiguous() * torch.sigmoid(x)


class _Tanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = torch.tanh(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, dy):
        y, = ctx.saved_tensors
        return dy.contiguous() * (1 - y * y)


def sigmoid(x):
    return _Sig.apply(x) if x.device.type != "cpu" else torch.sigmoid(x)


def softplus(x):
    return _Softplus.apply(x) if x.device.type != "cpu" else F.softplus(x)


def tanh(x):
    return _Tanh.apply(x) if x.device.type != "cpu" else torch.tanh(x)

# ---- DML gather 沿非0维前向错（实测 dim-1 差 5.5）；sort/scatter 反向错。----
# 干净替代：gather 沿最后维 → 转置成 dim0 gather；sort 反向 → 逆置换 gather（dim0 安全）。
class _GatherLast(torch.autograd.Function):
    """DML gather 非0维前向错、scatter 反向错 ⇒ 前向 permute+gather0，反向逐行 index_add（1D 安全）。"""
    @staticmethod
    def forward(ctx, x, idx):
        ctx.save_for_backward(idx)
        ctx.shape = x.shape
        if x.device.type == "cpu":
            return x.gather(-1, idx)
        nd = x.dim()
        perm = (nd - 1,) + tuple(range(nd - 1))
        inv = tuple(range(1, nd)) + (0,)
        return x.permute(perm).contiguous().gather(0, idx.permute(perm).contiguous()).permute(inv)

    @staticmethod
    def backward(ctx, dout):
        idx, = ctx.saved_tensors
        M = idx.numel() // idx.shape[-1]
        K = idx.shape[-1]
        N = ctx.shape[-1]
        dv = dout.reshape(M, K)
        ix = idx.reshape(M, K)
        dx = torch.zeros(M, N, device=dv.device, dtype=dv.dtype)
        if dv.device.type == "cpu":
            dx.scatter_add_(-1, ix, dv)
        else:
            # 单次 index_add：展平目标 m*N+ix[m,k]，避免 M 次 CPU 回退往返
            flat_idx = (torch.arange(M, device=ix.device)[:, None] * N + ix).reshape(-1)
            dx.view(-1).index_add_(0, flat_idx, dv.reshape(-1))
        return dx.view(ctx.shape), None


def gather_last(x, idx):
    """x [...,N]，idx [...,K] → 沿最后维 gather。设备感知，CPU 原生。"""
    return _GatherLast.apply(x, idx)


class _SortDesc(torch.autograd.Function):
    """sort 降序前向（torch.sort 前向对），反向用逆置换 gather 避开 DML sort/scatter 反向 bug。"""
    @staticmethod
    def forward(ctx, x):
        sv, si = x.sort(-1, descending=True)
        ctx.save_for_backward(si)
        ctx.shape = x.shape
        return sv, si

    @staticmethod
    def backward(ctx, dv, di):
        si, = ctx.saved_tensors
        # dx[si[j]] = dv[j] ⇒ dx = gather(dv, argsort(si))（逆置换）
        inv = si.argsort(-1)
        dx = gather_last(dv.contiguous(), inv)
        return dx


def sort_desc(x):
    if x.device.type == "cpu":
        return x.sort(-1, descending=True)
    return _SortDesc.apply(x)
