"""GPU 矩阵乘（OpenCL）+ 自动求导。正/反向都在卡上；与 torch 逐位对齐（测试）。
这是 GPU 执行层的第一块；其余算子按 13 号设计补齐后整步才上卡。"""
from pathlib import Path

import numpy as np
import torch

from life.gpu import cl

_dev = None
_prog = None
_wcache = {}   # data_ptr -> (version, cl_buffer)：权重常驻显存，优化器更新（_version 变）自动失效


def _init():
    global _dev, _prog
    if _dev is None:
        _dev = cl.Device()
        # 两个内核文件拼一起编译（kernels_ext 的 atomic_add_f 被后面内核用，须在前）
        src = (Path(__file__).with_name("kernels.cl").read_bytes()
               + b"\n" + Path(__file__).with_name("kernels_ext.cl").read_bytes())
        _prog = _dev.program(src)
    return _dev, _prog


def _ceil16(x):
    return (x + 15) // 16 * 16


def _buf(dev, t):
    """叶子张量（权重）常驻缓存；激活/numpy 每次上传。返回 (buffer, 是否缓存)。"""
    if isinstance(t, torch.Tensor) and t.is_leaf and t.requires_grad:
        key = t.data_ptr()
        ver = t._version
        old = _wcache.get(key)
        if old and old[0] == ver:
            return old[1], True
        if old:
            dev.free(old[1])
        b = dev.upload(np.ascontiguousarray(t.detach().numpy(), np.float32))
        _wcache[key] = (ver, b)
        return b, True
    arr = t if isinstance(t, np.ndarray) else t.detach().numpy()
    return dev.upload(np.ascontiguousarray(arr, np.float32)), False


def _mm(dev, prog, A, B):
    M, K = A.shape; K2, N = B.shape
    assert K == K2
    a, ca = _buf(dev, A); b, cb = _buf(dev, B)
    c = dev.empty(M * N * 4)
    k = dev.kernel(prog, "mm_tiled")
    dev.run(k, (a, b, c), (M, N, K), (_ceil16(N), _ceil16(M)), local=(16, 16))
    dev.finish()
    C = np.empty((M, N), np.float32); dev.download(c, C)
    if not ca: dev.free(a)
    if not cb: dev.free(b)
    dev.free(c)
    return C


def _tr(dev, prog, A):
    M, N = A.shape
    a = dev.upload(np.ascontiguousarray(A, np.float32)); o = dev.empty(M * N * 4)
    k = dev.kernel(prog, "transpose")
    dev.run(k, (a, o), (M, N), (N, M))
    dev.finish()
    O = np.empty((N, M), np.float32); dev.download(o, O)
    dev.free(a); dev.free(o)
    return O


class _Gemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        dev, prog = _init()
        C = _mm(dev, prog, A.detach().numpy(), B.detach().numpy())
        ctx.save_for_backward(A, B)
        return torch.from_numpy(C)

    @staticmethod
    def backward(ctx, dC):
        A, B = ctx.saved_tensors
        dev, prog = _init()
        dC = dC.detach().numpy()
        Bt = _tr(dev, prog, B.detach().numpy())
        dA = _mm(dev, prog, dC, Bt)          # dC @ B^T
        At = _tr(dev, prog, A.detach().numpy())
        dB = _mm(dev, prog, At, dC)          # A^T @ dC
        return torch.from_numpy(dA), torch.from_numpy(dB)


def gpu_matmul(A, B):
    return _Gemm.apply(A.contiguous(), B.contiguous())


def auto_device(M=2048, K=256, N=768, reps=5):
    """谁快用谁：基准一个代表性矩阵乘，返回 'gpu' 或 'cpu'。整步驻留后端落地前，模型仍跑 CPU。"""
    import time
    A = torch.randn(M, K); W = torch.randn(K, N, requires_grad=True)
    for _ in range(2): gpu_matmul(A, W)
    t = time.perf_counter()
    for _ in range(reps): gpu_matmul(A, W)
    gpu = (time.perf_counter() - t) / reps
    for _ in range(2): A @ W
    t = time.perf_counter()
    for _ in range(reps): A @ W
    cpu = (time.perf_counter() - t) / reps
    return "gpu" if gpu < cpu else "cpu"
