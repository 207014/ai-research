"""补齐算子与 torch 对齐（fwd+bwd）。风格同 test_gpu_ops.py。"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not __import__("pathlib").Path(r"C:\Windows\System32\OpenCL.dll").exists(), reason="无 OpenCL")


def _parity(f_gpu, f_ref, inputs, g=None, tol=1e-3):
    """inputs: list of tensor（requires_grad 的求梯度对齐）。返回 (out_gpu, grads_gpu, grads_ref)。"""
    a = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    out = f_gpu(*a)
    outs = out if isinstance(out, tuple) else (out,)
    if g is None:
        g = [torch.randn_like(o) for o in outs]
    gs = g if isinstance(g, list) else [g]
    torch.autograd.backward(outs, gs)
    b = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    ref = f_ref(*b)
    refs = ref if isinstance(ref, tuple) else (ref,)
    torch.autograd.backward(refs, gs)
    for o, r in zip(outs, refs):
        assert (o - r).abs().max() < tol, f"fwd diff {(o - r).abs().max()}"
    for x, y in zip(a, b):
        if x.requires_grad:
            assert (x.grad - y.grad).abs().max() < tol, f"bwd diff {(x.grad - y.grad).abs().max()}"


def test_cumsum():
    from life.gpu.ops_ext import gpu_cumsum
    torch.manual_seed(0)
    x = torch.randn(8, 64, requires_grad=True)
    _parity(lambda t: gpu_cumsum(t, -1), lambda t: t.cumsum(-1), [x])


def test_normalize():
    from life.gpu.ops_ext import gpu_normalize
    torch.manual_seed(0)
    x = torch.randn(16, 64, requires_grad=True)
    _parity(lambda t: gpu_normalize(t, 1e-12), lambda t: torch.nn.functional.normalize(t, dim=-1, eps=1e-12), [x])


def test_embedding():
    from life.gpu.ops_ext import gpu_embedding
    torch.manual_seed(0)
    V = torch.randn(100, 32, requires_grad=True)
    idx = torch.randint(0, 100, (48,))   # 有重复行，验原子加
    _parity(lambda i, v: gpu_embedding(i, v), lambda i, v: torch.nn.functional.embedding(i, v), [idx, V])


def test_topk():
    from life.gpu.ops_ext import gpu_topk
    torch.manual_seed(0)
    x = torch.randn(8, 128, requires_grad=True)

    def f_gpu(t):
        v, i = gpu_topk(t, 16)
        return v

    def f_ref(t):
        return t.topk(16, -1).values

    _parity(f_gpu, f_ref, [x])
    # 索引对齐（无同分时）
    v, i = gpu_topk(x.detach(), 16)
    vr, ir = x.detach().topk(16, -1)
    assert (i == ir).all()


def test_gather_rows():
    from life.gpu.ops_ext import gpu_gather_rows
    torch.manual_seed(0)
    x = torch.randn(50, 32, requires_grad=True)
    idx = torch.randint(0, 50, (70,))   # 重复索引验原子
    _parity(lambda t, i: gpu_gather_rows(t, i), lambda t, i: t[i], [x, idx])


def test_einsum_bhd_hnd():
    from life.gpu.ops_ext import gpu_einsum_bhd_hnd
    torch.manual_seed(0)
    q = torch.randn(12, 2, 64, requires_grad=True)
    k = torch.randn(2, 128, 64, requires_grad=True)
    _parity(gpu_einsum_bhd_hnd, lambda a, b: torch.einsum("bhd,hnd->bhn", a, b), [q, k])


def test_rope():
    from life.gpu.ops_ext import gpu_rope
    torch.manual_seed(0)
    x = torch.randn(2, 16, 4, 64, requires_grad=True)
    pos = torch.randint(0, 100000, (2, 16))   # 大位置验角度精度

    def ref(t):
        # 参考用 float64 角度（与 gpu_rope 同精度）；attn.rope 对 float32 输入用 float32 角度，
        # 大位置下其自身误差 ~8e-3，不是 GPU 错（已核：gpu vs float64 参考 2.4e-7）。
        hf = t.shape[-1] // 2
        freqs = 10000.0 ** (-torch.arange(hf, dtype=torch.float64) / hf)
        ang = pos.to(torch.float64)[..., None] * freqs
        c, s = ang.cos().to(torch.float32), ang.sin().to(torch.float32)
        x1, x2 = t[..., :hf], t[..., hf:]
        return torch.cat([x1 * c[:, :, None, :] - x2 * s[:, :, None, :],
                          x1 * s[:, :, None, :] + x2 * c[:, :, None, :]], -1)

    _parity(lambda t: gpu_rope(t, pos), ref, [x], tol=1e-4)


def test_mask_scale():
    from life.gpu.ops_ext import gpu_mask_scale
    torch.manual_seed(0)
    sc = torch.randn(8, 64)
    mask = torch.rand(8, 64) > 0.3
    y = gpu_mask_scale(sc, mask, 0.125)
    ref = sc.masked_fill(~mask, float("-inf")) * 0.125
    ok = (y - ref).abs() < 1e-3
    assert ok[mask].all()
    assert (y[~mask] < -1e29).all()