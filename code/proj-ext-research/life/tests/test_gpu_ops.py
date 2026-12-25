import pytest
import torch

pytestmark = pytest.mark.skipif(not __import__("pathlib").Path(r"C:\Windows\System32\OpenCL.dll").exists(), reason="无 OpenCL")


def test_gpu_elementwise_parity():
    from life.gpu.ops import gpu_silu, gpu_exp, gpu_add, gpu_mul
    torch.manual_seed(0)
    x = torch.randn(64, dtype=torch.float32, requires_grad=True)
    y = torch.randn(64, dtype=torch.float32, requires_grad=True)
    g = torch.randn(64)
    for f, ref in [(gpu_silu, torch.nn.functional.silu), (gpu_exp, torch.exp)]:
        a = x.detach().clone().requires_grad_(True)
        out = f(a); out.backward(g)
        b = x.detach().clone().requires_grad_(True)
        ref(b).backward(g)
        assert (out - ref(x.detach())).abs().max() < 1e-4
        assert (a.grad - b.grad).abs().max() < 1e-4
    a = x.detach().clone().requires_grad_(True); b = y.detach().clone().requires_grad_(True)
    (gpu_mul(a, b)).backward(g)
    a2 = x.detach().clone().requires_grad_(True); b2 = y.detach().clone().requires_grad_(True)
    (a2 * b2).backward(g)
    assert (a.grad - a2.grad).abs().max() < 1e-4 and (b.grad - b2.grad).abs().max() < 1e-4


def test_gpu_rmsnorm_softmax_solve_parity():
    from life.gpu.ops import gpu_rmsnorm, gpu_softmax, gpu_solve_tri
    torch.manual_seed(0)
    x = torch.randn(8, 64); w = torch.randn(64)
    ref = torch.nn.functional.rms_norm(x, (64,), w, 1e-6)
    assert (gpu_rmsnorm(x, w) - ref).abs().max() < 1e-4
    z = torch.randn(8, 64)
    assert (gpu_softmax(z) - torch.softmax(z, -1)).abs().max() < 1e-5
    C = 16
    A = torch.tril(torch.randn(C, C) * 0.1, -1)
    T = gpu_solve_tri(A)
    refT = torch.linalg.solve_triangular(torch.eye(C) - A, torch.eye(C), upper=False, unitriangular=True)
    assert (T - refT).abs().max() < 1e-4


def test_gpu_norm_softmax_backward_parity():
    from life.gpu.ops import gpu_rmsnorm, gpu_softmax
    torch.manual_seed(0)
    x = torch.randn(8, 64, requires_grad=True); w = torch.randn(64, requires_grad=True)
    g = torch.randn(8, 64)
    a = x.detach().clone().requires_grad_(True); wa = w.detach().clone().requires_grad_(True)
    gpu_rmsnorm(a, wa).backward(g)
    b = x.detach().clone().requires_grad_(True); wb = w.detach().clone().requires_grad_(True)
    torch.nn.functional.rms_norm(b, (64,), wb, 1e-6).backward(g)
    assert (a.grad - b.grad).abs().max() < 1e-4
    assert (wa.grad - wb.grad).abs().max() < 1e-4
    z = torch.randn(8, 64)
    a = z.detach().clone().requires_grad_(True); gpu_softmax(a).backward(g)
    b = z.detach().clone().requires_grad_(True); torch.softmax(b, -1).backward(g)
    assert (a.grad - b.grad).abs().max() < 1e-5


def test_gpu_sigmoid_parity():
    from life.gpu.ops import gpu_sigmoid
    torch.manual_seed(0)
    x = torch.randn(128); g = torch.randn(128)
    a = x.detach().clone().requires_grad_(True); gpu_sigmoid(a).backward(g)
    b = x.detach().clone().requires_grad_(True); torch.sigmoid(b).backward(g)
    assert (gpu_sigmoid(x) - torch.sigmoid(x)).abs().max() < 1e-5
    assert (a.grad - b.grad).abs().max() < 1e-5


def test_gpu_cross_entropy_parity():
    from life.gpu.ops import gpu_cross_entropy
    torch.manual_seed(0)
    logits = torch.randn(16, 50); targets = torch.randint(0, 50, (16,))
    g = torch.randn(16)
    a = logits.detach().clone().requires_grad_(True); gpu_cross_entropy(a, targets).backward(g)
    b = logits.detach().clone().requires_grad_(True)
    torch.nn.functional.cross_entropy(b, targets, reduction="none").backward(g)
    assert (gpu_cross_entropy(logits, targets) - torch.nn.functional.cross_entropy(logits, targets, reduction="none")).abs().max() < 1e-4
    assert (a.grad - b.grad).abs().max() < 1e-4
