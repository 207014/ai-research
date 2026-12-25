"""13号§3.2 待做算子补齐（OpenCL，fwd+bwd，与 torch 对齐测试）。
cumsum / F.normalize / embedding(稠密反向) / topk / gather / einsum(bhd,hnd->bhn) / RoPE / 掩码缩放。
风格与 ops.py 一致：CPU 参考实现，这里只是调度换挡；权重常驻缓存沿用 gemm._buf。
"""
import numpy as np
import torch

from life.gpu import cl
from life.gpu.gemm import _init, _ceil16


def _run(k, xs, outs, ints, g, floats=(), local=None, out_dtypes=None):
    """通用调度：xs 上传（np 数组），outs 下载。out_dtypes 默认全 float32。"""
    dev, prog = _init()
    bufs = [dev.upload(np.ascontiguousarray(x)) for x in xs]
    odt = out_dtypes or [np.float32] * len(outs)
    ob = [dev.empty(o_n * np.dtype(dt).itemsize) for o_n, dt in zip(outs, odt)]
    kk = dev.kernel(prog, k)
    dev.run(kk, bufs + ob, ints, g, local=local, floats=floats)
    dev.finish()
    res = []
    for b, o_n, dt in zip(ob, outs, odt):
        a = np.empty(o_n, dt); dev.download(b, a); res.append(a)
    for b in bufs + ob:
        dev.free(b)
    return res


def _zeros_like_upload(shape):
    return np.zeros(shape, np.float32)


# ---------------- cumsum ----------------
class _Cumsum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim):
        assert dim == -1 or dim == x.dim() - 1, "GPU cumsum 只支持最后一维"
        D = x.shape[-1]; R = x.numel() // D
        y = _run("cumsum_rows", [x.detach().numpy().reshape(R, D)], [R * D], (D,), (_ceil16(R),))[0]
        return torch.from_numpy(y).view_as(x)

    @staticmethod
    def backward(ctx, dy):
        D = dy.shape[-1]; R = dy.numel() // D
        dx = _run("cumsum_bwd", [dy.detach().numpy().reshape(R, D)], [R * D], (D,), (_ceil16(R),))[0]
        return torch.from_numpy(dx).view_as(dy), None


def gpu_cumsum(x, dim=-1):
    return _Cumsum.apply(x.contiguous(), dim)


# ---------------- F.normalize（L2，dim=-1）----------------
class _L2Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        D = x.shape[-1]; R = x.numel() // D
        y, nrm = _run("l2norm", [x.detach().numpy().reshape(R, D)], [R * D, R], (D,), (_ceil16(R),), floats=(eps,))
        yt = torch.from_numpy(y).view_as(x)
        ctx.save_for_backward(yt, torch.from_numpy(nrm))
        ctx.eps = eps
        return yt

    @staticmethod
    def backward(ctx, dy):
        y, nrm = ctx.saved_tensors
        D = y.shape[-1]; R = y.numel() // D
        dx = _run("l2norm_bwd", [y.numpy().reshape(R, D), dy.detach().numpy().reshape(R, D), nrm.numpy()],
                  [R * D], (D,), (_ceil16(R),), floats=(ctx.eps,))[0]
        return torch.from_numpy(dx).view_as(dy), None


def gpu_normalize(x, eps=1e-12):
    return _L2Norm.apply(x.contiguous(), eps)


# ---------------- embedding（稠密反向；行重复用原子加）----------------
class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx, V):
        D = V.shape[-1]; N = idx.numel()
        y = _run("emb_fwd", [V.detach().numpy(), idx.detach().numpy().astype(np.int32).reshape(-1)],
                 [N * D], (D,), (_ceil16(N),))[0]
        ctx.save_for_backward(idx)
        ctx.Vshape = V.shape
        return torch.from_numpy(y).view(*idx.shape, D)

    @staticmethod
    def backward(ctx, dy):
        idx, = ctx.saved_tensors
        D = ctx.Vshape[-1]; N = idx.numel()
        dev, prog = _init()
        R = ctx.Vshape[0]
        db = dev.upload(np.ascontiguousarray(dy.detach().numpy().reshape(N, D), np.float32))
        ib = dev.upload(np.ascontiguousarray(idx.detach().numpy().astype(np.int32).reshape(-1)))
        dvb = dev.empty(R * D * 4)
        kk = dev.kernel(prog, "scatter_reduce")
        dev.run(kk, (db, ib, dvb), (N, D), (_ceil16(R),))
        dev.finish()
        dV = np.empty(ctx.Vshape, np.float32); dev.download(dvb, dV)
        dev.free(db); dev.free(ib); dev.free(dvb)
        return None, torch.from_numpy(dV)


def gpu_embedding(idx, V):
    """idx 任意形状（须已 clamp>=0），V [R,D]。等价 F.embedding(idx, V)（稠密梯度）。"""
    return _Embedding.apply(idx, V.contiguous())


# ---------------- topk（最后一维，sorted 降序）----------------
class _Topk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        D = x.shape[-1]; R = x.numel() // D
        assert k <= 64 and D <= 4096, "GPU topk 小 k 实现"
        v, i = _run("topk", [x.detach().numpy().reshape(R, D)], [R * k, R * k], (D, k), (_ceil16(R),),
                    out_dtypes=[np.float32, np.int32])
        ctx.save_for_backward(torch.from_numpy(i).view(*x.shape[:-1], k))
        ctx.shape = x.shape
        return torch.from_numpy(v).view(*x.shape[:-1], k), torch.from_numpy(i.astype(np.int64)).view(*x.shape[:-1], k)

    @staticmethod
    def backward(ctx, dv, di):
        oi, = ctx.saved_tensors
        D = ctx.shape[-1]; R = int(np.prod(ctx.shape[:-1])); k = oi.shape[-1]
        dx = _run("topk_bwd", [dv.detach().numpy().reshape(R, k), oi.numpy().astype(np.int32).reshape(R, k)],
                  [R * D], (D, k), (_ceil16(R),))[0]
        return torch.from_numpy(dx).view(ctx.shape), None


def gpu_topk(x, k):
    return _Topk.apply(x.contiguous(), k)


# ---------------- gather 行（dim=0 索引）----------------
class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx):
        D = x.shape[-1]; N = idx.numel()
        y = _run("gather_rows", [x.detach().numpy().reshape(-1, D), idx.detach().numpy().astype(np.int32).reshape(-1)],
                 [N * D], (D,), (_ceil16(N),))[0]
        ctx.save_for_backward(idx)
        ctx.xshape = x.shape
        return torch.from_numpy(y).view(*idx.shape, D)

    @staticmethod
    def backward(ctx, dy):
        idx, = ctx.saved_tensors
        D = ctx.xshape[-1]; N = idx.numel()
        dev, prog = _init()
        R = ctx.xshape[0]
        db = dev.upload(np.ascontiguousarray(dy.detach().numpy().reshape(N, D), np.float32))
        ib = dev.upload(np.ascontiguousarray(idx.detach().numpy().astype(np.int32).reshape(-1)))
        dxb = dev.empty(R * D * 4)
        kk = dev.kernel(prog, "scatter_reduce")
        dev.run(kk, (db, ib, dxb), (N, D), (_ceil16(R),))
        dev.finish()
        dx = np.empty(ctx.xshape, np.float32); dev.download(dxb, dx)
        dev.free(db); dev.free(ib); dev.free(dxb)
        return torch.from_numpy(dx), None


def gpu_gather_rows(x, idx):
    """x [R,D]，idx 任意形状 → [*idx.shape, D]。等价 x[idx]。"""
    return _GatherRows.apply(x.contiguous(), idx)


# ---------------- einsum "bhd,hnd->bhn" ----------------
class _BmmBhdHnd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k):
        B, H, D = q.shape; N = k.shape[1]
        s = _run("bmm_bhd_hnd", [q.detach().numpy(), k.detach().numpy()], [B * H * N],
                 (B, H, N, D), (B, H))[0]
        ctx.save_for_backward(q, k)
        return torch.from_numpy(s).view(B, H, N)

    @staticmethod
    def backward(ctx, ds):
        q, k = ctx.saved_tensors
        B, H, D = q.shape; N = k.shape[1]
        dev, prog = _init()
        dsb = dev.upload(np.ascontiguousarray(ds.detach().numpy(), np.float32))
        qb = dev.upload(np.ascontiguousarray(q.detach().numpy(), np.float32))
        kb = dev.upload(np.ascontiguousarray(k.detach().numpy(), np.float32))
        dqb = dev.empty(B * H * D * 4)
        dkb_dummy = dev.empty(H * N * D * 4)   # 原内核的 dk 原子写弃用（首遍竞态），真 dk 用归约版
        kk = dev.kernel(prog, "bmm_bhd_hnd_bwd")
        dev.run(kk, (dsb, qb, kb, dqb, dkb_dummy), (B, H, N, D), (B, H))
        dev.finish()
        dq = np.empty((B, H, D), np.float32); dev.download(dqb, dq)
        dev.free(dkb_dummy)
        dkb = dev.empty(H * N * D * 4)
        kk2 = dev.kernel(prog, "bmm_dk_reduce")
        dev.run(kk2, (dsb, qb, dkb), (B, H, N, D), (H, N))
        dev.finish()
        dk = np.empty((H, N, D), np.float32); dev.download(dkb, dk)
        for b in (dsb, qb, kb, dqb, dkb):
            dev.free(b)
        return torch.from_numpy(dq), torch.from_numpy(dk)


def gpu_einsum_bhd_hnd(q, k):
    """q [B,H,D]，k [H,N,D] → [B,H,N]。等价 torch.einsum('bhd,hnd->bhn', q, k)。"""
    return _BmmBhdHnd.apply(q.contiguous(), k.contiguous())


# ---------------- RoPE（角度 host float64 算好，卡上 fp32 旋转）----------------
class _Rope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        B, T, H, dh = x.shape
        hf = dh // 2
        y = _run("rope_fwd", [x.detach().numpy(), cos.detach().numpy().astype(np.float32),
                              sin.detach().numpy().astype(np.float32)],
                 [x.numel()], (T, H, hf), (B, T))[0]
        ctx.save_for_backward(cos, sin)
        ctx.meta = (T, H, hf)
        return torch.from_numpy(y).view_as(x)

    @staticmethod
    def backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        T, H, hf = ctx.meta
        B = dy.shape[0]
        dx = _run("rope_bwd", [dy.detach().numpy(), cos.detach().numpy().astype(np.float32),
                               sin.detach().numpy().astype(np.float32)],
                  [dy.numel()], (T, H, hf), (B, T))[0]
        return torch.from_numpy(dx).view_as(dy), None, None


def gpu_rope(x, pos, base=10000.0):
    """与 attn.rope 数学一致：角度 host 用 float64 算（一生位置大），旋转在卡上 fp32。
    x [B,T,H,dh]，pos [B,T]。"""
    hf = x.shape[-1] // 2
    freqs = base ** (-torch.arange(hf, dtype=torch.float64) / hf)
    ang = pos.to(torch.float64)[..., None] * freqs
    cos, sin = ang.cos().to(torch.float32), ang.sin().to(torch.float32)
    return _Rope.apply(x.contiguous(), cos.contiguous(), sin.contiguous())


# ---------------- 掩码缩放（注意力分数）----------------
def gpu_mask_scale(sc, mask, scale):
    """sc 任意形状，mask 同形状 bool/int。mask=0 处 -1e30，其余 *scale。无梯度需求处用。"""
    n = sc.numel()
    y = _run("mask_scale", [sc.detach().numpy().reshape(-1), mask.detach().numpy().astype(np.int32).reshape(-1)],
             [n], (n,), (_ceil16(n),), floats=(scale,))[0]
    return torch.from_numpy(y).view_as(sc)