import pytest
import torch

pytestmark = pytest.mark.skipif(not __import__("pathlib").Path(r"C:\Windows\System32\OpenCL.dll").exists(), reason="无 OpenCL")


def test_gpu_matmul_forward_backward_parity():
    from life.gpu.gemm import gpu_matmul
    torch.manual_seed(0)
    A = torch.randn(48, 64, dtype=torch.float32, requires_grad=True)
    B = torch.randn(64, 32, dtype=torch.float32, requires_grad=True)
    C = gpu_matmul(A, B)
    ref = A @ B
    assert (C - ref).abs().max() < 1e-3
    g = torch.randn_like(C)
    C.backward(g)
    A2 = A.detach().clone().requires_grad_(True); B2 = B.detach().clone().requires_grad_(True)
    (A2 @ B2).backward(g)
    assert (A.grad - A2.grad).abs().max() < 1e-3
    assert (B.grad - B2.grad).abs().max() < 1e-3
