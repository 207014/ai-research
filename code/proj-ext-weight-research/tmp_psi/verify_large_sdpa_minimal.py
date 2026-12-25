# 最终最小复现（无 life 依赖）：DML SDPA 融合反向在 softmax 饱和时 dq/dk 错（q=k 时精确 0）。
# python verify_large_sdpa_minimal.py   （gpu_env）
import torch
import torch.nn.functional as F
import torch_directml

torch.set_num_threads(4)
DML = torch_directml.device()
B, H, T, dh = 1, 1, 4, 64          # 小形状也复现
g = torch.Generator().manual_seed(0)
base = torch.randn(B, H, T, dh, generator=g)
gy = torch.randn(B, H, T, dh, generator=g)


def run(dev, scale, math=False):
    q = (base * scale).detach().clone().to(dev).requires_grad_(True)
    k = (base * scale).detach().clone().to(dev).requires_grad_(True)   # q == k：每行 softmax 饱和在自己身上
    v = torch.randn(B, H, T, dh, generator=torch.Generator().manual_seed(1)).to(dev)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None].to(dev)
    if math:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    (o * gy.to(dev)).sum().backward()
    return q.grad.float().cpu(), k.grad.float().cpu(), o.detach().float().cpu()


for scale in [1.0, 5.0, 20.0]:
    qc, kc, oc = run("cpu", scale)
    qd, kd, od = run(DML, scale)
    qm, km, om = run(DML, scale, math=True)
    print(f"scale={scale:5.1f} fwd_abs={float((oc-od).abs().max()):.2e} "
          f"dq: cpu_max={float(qc.abs().max()):.3e} dml_max={float(qd.abs().max()):.3e} math_max={float(qm.abs().max()):.3e} "
          f"dml_math_rel={float((qc-qm).abs().max())/max(float(qc.abs().max()),1e-12):.2e}", flush=True)