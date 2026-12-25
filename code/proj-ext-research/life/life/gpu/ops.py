"""GPU 逐元素/归一化算子 + 自动求导（OpenCL）。与 torch 对齐（测试）。
silu/exp/add/mul 带反向；rmsnorm/softmax/solve_tri 本块先验证前向，反向下一块补。"""
import numpy as np
import torch

from life.gpu import cl
from life.gpu.gemm import _init, _ceil16


def _run1(k, xs, outs, n):
    dev, prog = _init()
    bufs = [dev.upload(np.ascontiguousarray(x, np.float32)) for x in xs]
    ob = [dev.empty(o_n * 4) for o_n in outs]
    kk = dev.kernel(prog, k)
    dev.run(kk, bufs + ob, (n,), (_ceil16(n),))
    dev.finish()
    res = []
    for b, o_n in zip(ob, outs):
        a = np.empty(o_n, np.float32); dev.download(b, a); res.append(a)
    for b in bufs + ob:
        dev.free(b)
    return res


class _Silu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.from_numpy(_run1("ew_silu", [x.detach().numpy()], [x.numel()], x.numel())[0]).view_as(x)

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        return torch.from_numpy(_run1("ew_silu_g", [x.detach().numpy(), dy.detach().numpy()], [x.numel()], x.numel())[0]).view_as(x)


class _Exp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = _run1("ew_exp", [x.detach().numpy()], [x.numel()], x.numel())[0]
        ctx.save_for_backward(torch.from_numpy(y))
        return torch.from_numpy(y).view_as(x)

    @staticmethod
    def backward(ctx, dy):
        y, = ctx.saved_tensors
        return torch.from_numpy(_run1("ew_exp_g", [y.numpy(), dy.detach().numpy()], [y.numel()], y.numel())[0]).view_as(dy)


class _Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        return torch.from_numpy(_run1("ew_add", [a.detach().numpy(), b.detach().numpy()], [a.numel()], a.numel())[0]).view_as(a)

    @staticmethod
    def backward(ctx, dy):
        return dy, dy


class _Mul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return torch.from_numpy(_run1("ew_mul", [a.detach().numpy(), b.detach().numpy()], [a.numel()], a.numel())[0]).view_as(a)

    @staticmethod
    def backward(ctx, dy):
        a, b = ctx.saved_tensors
        da, db = _run1("ew_mul_g", [a.detach().numpy(), b.detach().numpy(), dy.detach().numpy()], [a.numel(), a.numel()], a.numel())
        return torch.from_numpy(da).view_as(a), torch.from_numpy(db).view_as(b)


class _Sigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = _run1("ew_sigmoid", [x.detach().numpy()], [x.numel()], x.numel())[0]
        ctx.save_for_backward(torch.from_numpy(y))
        return torch.from_numpy(y).view_as(x)

    @staticmethod
    def backward(ctx, dy):
        y, = ctx.saved_tensors
        return torch.from_numpy(_run1("ew_sigmoid_g", [y.numpy(), dy.detach().numpy()], [y.numel()], y.numel())[0]).view_as(dy)


def gpu_silu(x): return _Silu.apply(x.contiguous())
def gpu_exp(x): return _Exp.apply(x.contiguous())
def gpu_add(a, b): return _Add.apply(a.contiguous(), b.contiguous())
def gpu_mul(a, b): return _Mul.apply(a.contiguous(), b.contiguous())
def gpu_sigmoid(x): return _Sigmoid.apply(x.contiguous())


def _row_run(k, xs, outs, n, ints):
    """按行算子：xs 上传、outs 下载，ints 是 int 参数。返回 list[np]。"""
    dev, prog = _init()
    bufs = [dev.upload(np.ascontiguousarray(x, np.float32)) for x in xs]
    ob = [dev.empty(o_n * 4) for o_n in outs]
    kk = dev.kernel(prog, k)
    dev.run(kk, bufs + ob, ints, (_ceil16(n),))
    dev.finish()
    res = []
    for b, o_n in zip(ob, outs):
        a = np.empty(o_n, np.float32); dev.download(b, a); res.append(a)
    for b in bufs + ob:
        dev.free(b)
    return res


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        D = x.shape[-1]; R = x.numel() // D
        dev, prog = _init()
        xb = dev.upload(np.ascontiguousarray(x, np.float32).reshape(R, D)); wb = dev.upload(np.ascontiguousarray(w, np.float32))
        yb = dev.empty(R * D * 4); rb = dev.empty(R * 4)
        k = dev.kernel(prog, "rmsnorm")
        for i, m in enumerate((xb, wb, yb, rb)):
            s = cl.P(m); cl._ck(cl._cl.clSetKernelArg(cl.P(k), i, cl.c.sizeof(cl.P), cl.c.byref(s)), f"arg{i}")
        vv = cl.I32(D); cl._ck(cl._cl.clSetKernelArg(cl.P(k), 4, 4, cl.c.byref(vv)), "argD")
        fe = cl.c.c_float(eps); cl._ck(cl._cl.clSetKernelArg(cl.P(k), 5, 4, cl.c.byref(fe)), "argeps")
        gs = (cl.SZ * 1)(R)
        cl._ck(cl._cl.clEnqueueNDRangeKernel(dev.q, cl.P(k), 1, None, gs, None, 0, None, None), "nd")
        dev.finish()
        y = np.empty((R, D), np.float32); dev.download(yb, y)
        rstd = np.empty(R, np.float32); dev.download(rb, rstd)
        dev.free(xb); dev.free(wb); dev.free(yb); dev.free(rb)
        ctx.save_for_backward(x, w, torch.from_numpy(rstd))
        return torch.from_numpy(y).view_as(x)

    @staticmethod
    def backward(ctx, dy):
        x, w, rstd = ctx.saved_tensors
        D = x.shape[-1]; R = x.numel() // D
        xn = x.detach().numpy().reshape(R, D); wn = w.detach().numpy(); dyn = dy.detach().numpy().reshape(R, D); rn = rstd.numpy()
        dx = _row_run("rmsnorm_bwd", [xn, wn, dyn, rn], [R * D], R, (D,))[0].reshape(x.shape)
        dev, prog = _init()
        dw = np.empty(D, np.float32)
        bufs = [dev.upload(np.ascontiguousarray(a, np.float32)) for a in (dyn, xn, rn)]
        dwb = dev.empty(D * 4); kk = dev.kernel(prog, "rmsnorm_dw")
        dev.run(kk, bufs + [dwb], (R, D), (D,)); dev.finish()
        dev.download(dwb, dw)
        for b in bufs + [dwb]:
            dev.free(b)
        return torch.from_numpy(dx).view_as(x), torch.from_numpy(dw).view_as(w), None


class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        D = x.shape[-1]; R = x.numel() // D
        y = _row_run("softmax", [x.detach().numpy().reshape(R, D)], [R * D], R, (D,))[0].reshape(x.shape)
        ctx.save_for_backward(torch.from_numpy(y))
        return torch.from_numpy(y).view_as(x)

    @staticmethod
    def backward(ctx, dy):
        y, = ctx.saved_tensors
        D = y.shape[-1]; R = y.numel() // D
        dx = _row_run("softmax_bwd", [y.numpy().reshape(R, D), dy.detach().numpy().reshape(R, D)], [R * D], R, (D,))[0]
        return torch.from_numpy(dx).view_as(dy)


def gpu_rmsnorm(x, w, eps=1e-6): return _RMSNorm.apply(x.contiguous(), w.contiguous(), eps)
def gpu_softmax(x): return _Softmax.apply(x.contiguous())


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        N, V = logits.shape
        dev, prog = _init()
        xb = dev.upload(np.ascontiguousarray(logits.detach().numpy(), np.float32))
        tb = dev.upload(np.ascontiguousarray(targets.detach().numpy(), np.int32))
        nb = dev.empty(N * 4); kk = dev.kernel(prog, "ce_fwd")
        dev.run(kk, (xb, tb, nb), (V,), (N,)); dev.finish()
        nll = np.empty(N, np.float32); dev.download(nb, nll)
        dev.free(xb); dev.free(tb); dev.free(nb)
        ctx.save_for_backward(logits, targets)
        return torch.from_numpy(nll)

    @staticmethod
    def backward(ctx, dn):
        logits, targets = ctx.saved_tensors
        N, V = logits.shape
        dev, prog = _init()
        xb = dev.upload(np.ascontiguousarray(logits.detach().numpy(), np.float32))
        tb = dev.upload(np.ascontiguousarray(targets.detach().numpy(), np.int32))
        db = dev.upload(np.ascontiguousarray(dn.detach().numpy(), np.float32))
        dxb = dev.empty(N * V * 4); kk = dev.kernel(prog, "ce_bwd")
        dev.run(kk, (xb, tb, db, dxb), (V,), (N,)); dev.finish()
        dx = np.empty((N, V), np.float32); dev.download(dxb, dx)
        dev.free(xb); dev.free(tb); dev.free(db); dev.free(dxb)
        return torch.from_numpy(dx), None


def gpu_cross_entropy(logits, targets):
    """逐行 nll [N]，与 F.cross_entropy(reduction='none') 对齐。"""
    return _CrossEntropy.apply(logits.contiguous(), targets)


def gpu_solve_tri(A):
    """(I-A)·T=I，A 严格下三角 [C,C]（或批 [...,C,C] 逐批）。前代法，稳定。"""
    C = A.shape[-1]
    lead = A.detach().numpy().reshape(-1, C, C)
    dev, prog = _init()
    out = np.empty_like(lead)
    for bi, a in enumerate(lead):
        ab = dev.upload(np.ascontiguousarray(a, np.float32)); tb = dev.empty(C * C * 4)
        k = dev.kernel(prog, "solve_tri")
        for i, m in enumerate((ab, tb)):
            s = cl.P(m); cl._ck(cl._cl.clSetKernelArg(cl.P(k), i, cl.c.sizeof(cl.P), cl.c.byref(s)), f"arg{i}")
        vv = cl.I32(C); cl._ck(cl._cl.clSetKernelArg(cl.P(k), 2, 4, cl.c.byref(vv)), "argC")
        gs = (cl.SZ * 1)(C)
        cl._ck(cl._cl.clEnqueueNDRangeKernel(dev.q, cl.P(k), 1, None, gs, None, 0, None, None), "nd")
        dev.finish()
        dev.download(tb, out[bi]); dev.free(ab); dev.free(tb)
    return torch.from_numpy(out).view_as(A)
