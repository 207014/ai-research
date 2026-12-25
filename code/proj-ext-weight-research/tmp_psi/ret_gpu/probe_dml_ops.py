# -*- coding: utf-8 -*-
"""DML 整链探针：native_torch 同式原语在 torch_directml 上的前向/反向正确性+速度。

只测尾段用到的算子组合（gdn/attn/hc/moe/CE），与 CPU torch 同权重对拍。
不跑 35B 源引擎；不编辑 life。CPU 线程<=2。
"""
import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(2)
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.gpu.dml_fix import sigmoid as dsig, softplus as dsoftplus, gather_last

DEV = torch_directml.device()
print("dev:", DEV, flush=True)

def rel(a, b):
    a = a.detach().float().cpu().numpy().astype(np.float64)
    b = b.detach().float().cpu().numpy().astype(np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

results = []
def check(name, fn, *shapes):
    xs_cpu = [torch.randn(*s, requires_grad=True) for s in shapes]
    xs_dev = [x.detach().clone().to(DEV).requires_grad_(True) for x in xs_cpu]
    try:
        y_cpu = fn(*xs_cpu)
        y_dev = fn(*xs_dev)
        r_fwd = rel(y_dev, y_cpu)
        g_cpu = torch.autograd.grad(y_cpu.sum(), xs_cpu, allow_unused=True)
        g_dev = torch.autograd.grad(y_dev.sum(), xs_dev, allow_unused=True)
        r_bwd = max((rel(a, b) for a, b in zip(g_dev, g_cpu) if a is not None and b is not None), default=0.0)
        ok = r_fwd < 1e-4 and r_bwd < 1e-4
        results.append((name, ok, r_fwd, r_bwd))
        print(f"{name}: fwd_rel={r_fwd:.2e} bwd_rel={r_bwd:.2e} {'OK' if ok else 'FAIL'}", flush=True)
    except Exception as e:
        results.append((name, False, None, str(e)[:120]))
        print(f"{name}: EXC {str(e)[:160]}", flush=True)

# 1. 基本逐元素（dml_fix 版）
check("dsig", lambda x: dsig(x), (64, 256))
check("dsoftplus", lambda x: dsoftplus(x), (64, 256))
check("silu", lambda x: F.silu(x), (64, 256))
check("exp", lambda x: torch.exp(x), (64, 32))
check("rsqrt_rms", lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6), (64, 4, 2048))
# 2. matmul / bmm
check("mm", lambda x, w: x @ w.T, (64, 2048), (512, 2048))
check("bmm", lambda x, y: torch.bmm(x.transpose(1, 2), y), (32, 128, 128), (32, 128, 1))
# 3. softmax + masked_fill（attn）
def attn_like(q, k, v):
    s = (q @ k.T) * 0.0625
    mask = torch.triu(torch.ones(s.shape[0], s.shape[1], dtype=torch.bool, device=s.device), diagonal=1)
    s = s.masked_fill(mask, float("-inf"))
    return s.softmax(-1) @ v
check("attn_softmax", attn_like, (46, 256), (46, 256), (46, 256))
# 4. gather_last（moe 权重）
def moe_w(scores, idx):
    p = scores.softmax(-1)
    w = gather_last(p, idx)
    return w / w.sum(1, keepdim=True)
sc = torch.randn(46, 256)
idx_np = np.argsort(-sc.numpy(), axis=1)[:, :8].astype(np.int64)
def moe_w_fn(scores):
    idx = torch.from_numpy(idx_np).to(scores.device)
    return moe_w(scores, idx)
check("moe_route_w", moe_w_fn, (46, 256))
# 5. index_add（moe 专家散射）
def scatter_fn(x):
    rows = torch.tensor([0, 1, 1, 2, 3, 3, 3, 5], device=x.device)
    out = torch.zeros(8, 64, device=x.device)
    return out.index_add(0, rows, x)
check("index_add", scatter_fn, (8, 64))
# 6. cross_entropy 大词表
def ce_fn(logits, ):
    y = torch.randint(0, logits.shape[1], (logits.shape[0],), device=logits.device)
    return F.cross_entropy(logits, y, reduction="none")
check("CE_248320", ce_fn, (46, 248320))
# 7. GDN 单步（S 更新链）
def gdn_step(S, k, v, q, eg, beta):
    S = S * eg[:, None, None]
    kv = torch.bmm(S.transpose(1, 2), k.unsqueeze(-1)).squeeze(-1)
    delta = (v - kv) * beta[:, None]
    S = S + k.unsqueeze(-1) * delta.unsqueeze(1)
    return torch.bmm(S.transpose(1, 2), q.unsqueeze(-1)).squeeze(-1)
check("gdn_step", gdn_step, (32, 128, 128), (32, 128), (32, 128), (32, 128), (32,), (32,))
# 8. cat/stack/reshape 链（hc_combine）
def hc_fn(R, out, inj):
    return R + 2 * dsig(inj)[:, :, None] * out[:, None, :]
check("hc_combine", hc_fn, (46, 4, 2048), (46, 2048), (46, 4))
# 9. AdamW 一步（可写子集规模）
try:
    p_cpu = torch.randn(512, 2048, requires_grad=True)
    p_dev = p_cpu.detach().clone().to(DEV).requires_grad_(True)
    opt_c = torch.optim.AdamW([p_cpu], lr=2e-4, betas=(0.9, 0.95))
    opt_d = torch.optim.AdamW([p_dev], lr=2e-4, betas=(0.9, 0.95))
    for _ in range(3):
        (p_cpu.sum()).backward(); opt_c.step(); opt_c.zero_grad()
        (p_dev.sum()).backward(); opt_d.step(); opt_d.zero_grad()
    r = rel(p_dev, p_cpu)
    results.append(("adamw_3steps", r < 1e-5, r, 0))
    print(f"adamw_3steps: rel={r:.2e} {'OK' if r < 1e-5 else 'FAIL'}", flush=True)
except Exception as e:
    results.append(("adamw_3steps", False, None, str(e)[:120]))
    print("adamw EXC", str(e)[:160], flush=True)
# 10. 速度：T=46 尾段规模 GEMM + CE
try:
    x = torch.randn(46, 2048, device=DEV)
    w = torch.randn(8192, 2048, device=DEV)
    for _ in range(3): y = x @ w.T
    torch.cuda.synchronize() if hasattr(torch.cuda, "synchronize") else None
    t0 = time.time()
    for _ in range(20): y = x @ w.T
    float(y.sum())
    dt = (time.time() - t0) / 20
    print(f"gemm 46x2048x8192 DML: {dt*1e3:.2f} ms", flush=True)
    lg = torch.randn(46, 248320, device=DEV)
    yy = torch.randint(0, 248320, (46,), device=DEV)
    t0 = time.time()
    for _ in range(10):
        nll = F.cross_entropy(lg, yy, reduction="none")
        float(nll.sum())
    dt = (time.time() - t0) / 10
    print(f"CE T46 V248320 DML: {dt*1e3:.2f} ms", flush=True)
except Exception as e:
    print("bench EXC", str(e)[:160], flush=True)

n_ok = sum(1 for r in results if r[1])
print(f"\n{n_ok}/{len(results)} OK", flush=True)