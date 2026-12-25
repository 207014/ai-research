# -*- coding: utf-8 -*-
"""定位 moe_route_w 与 CE 的 DML 失败：同种子同目标重测 + 替代路径。"""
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
from life.gpu.dml_fix import sigmoid as dsig, gather_last

DEV = torch_directml.device()

def rel(a, b):
    a = a.detach().float().cpu().numpy().astype(np.float64)
    b = b.detach().float().cpu().numpy().astype(np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

# ---- CE：固定目标 ----
torch.manual_seed(0)
lg_cpu = torch.randn(46, 248320, requires_grad=True)
y = torch.randint(0, 248320, (46,))
lg_dev = lg_cpu.detach().clone().to(DEV).requires_grad_(True)
y_dev = y.to(DEV)
nll_c = F.cross_entropy(lg_cpu, y, reduction="none")
nll_d = F.cross_entropy(lg_dev, y_dev, reduction="none")
print("CE fixed-target fwd rel:", rel(nll_d, nll_c))
g_c = torch.autograd.grad(nll_c.sum(), lg_cpu, retain_graph=True)[0]
g_d = torch.autograd.grad(nll_d.sum(), lg_dev, retain_graph=True)[0]
print("CE fixed-target bwd rel:", rel(g_d, g_c))
# log_softmax + gather 替代
ls_c = F.log_softmax(lg_cpu, -1)
ls_d = F.log_softmax(lg_dev, -1)
print("log_softmax fwd rel:", rel(ls_d, ls_c))
gl_c = torch.autograd.grad(ls_c.sum(), lg_cpu, retain_graph=True)[0]
gl_d = torch.autograd.grad(ls_d.sum(), lg_dev, retain_graph=True)[0]
print("log_softmax bwd rel:", rel(gl_d, gl_c))
nll_c2 = -ls_c.gather(1, y[:, None]).squeeze(1)
idx_dev = y_dev[:, None]
nll_d2 = -gather_last(ls_d, idx_dev).squeeze(1)
print("manual CE (log_softmax+gather_last) fwd rel:", rel(nll_d2, nll_c2))
g_c2 = torch.autograd.grad(nll_c2.sum(), lg_cpu)[0]
g_d2 = torch.autograd.grad(nll_d2.sum(), lg_dev)[0]
print("manual CE bwd rel:", rel(g_d2, g_c2))

# ---- moe_route_w：固定 idx ----
torch.manual_seed(1)
sc_cpu = torch.randn(46, 256, requires_grad=True)
idx_np = np.argsort(-sc_cpu.detach().numpy(), axis=1, kind="stable")[:, :8].astype(np.int64)
sc_dev = sc_cpu.detach().clone().to(DEV).requires_grad_(True)
idx_c = torch.from_numpy(idx_np)
idx_d = idx_c.to(DEV)
def route(sc, idx):
    p = sc.softmax(-1)
    w = gather_last(p, idx)
    return w / w.sum(1, keepdim=True)
w_c = route(sc_cpu, idx_c)
w_d = route(sc_dev, idx_d)
print("moe_route fwd rel:", rel(w_d, w_c))
g_c = torch.autograd.grad(w_c.sum(), sc_cpu, retain_graph=True)[0]
g_d = torch.autograd.grad(w_d.sum(), sc_dev, retain_graph=True)[0]
print("moe_route bwd rel:", rel(g_d, g_c))
# 分解：softmax 单独
p_c = sc_cpu.softmax(-1); p_d = sc_dev.softmax(-1)
print("softmax fwd rel:", rel(p_d, p_c))
gp_c = torch.autograd.grad(p_c.sum(), sc_cpu, retain_graph=True)[0]
gp_d = torch.autograd.grad(p_d.sum(), sc_dev, retain_graph=True)[0]
print("softmax bwd rel:", rel(gp_d, gp_c))
# gather_last 单独（非均匀输入）
gg_c = torch.autograd.grad(gather_last(p_c, idx_c).sum(), sc_cpu, retain_graph=True)[0]
gg_d = torch.autograd.grad(gather_last(p_d, idx_d).sum(), sc_dev, retain_graph=True)[0]
print("softmax+gather_last bwd rel:", rel(gg_d, gg_c))
# 除法归一单独
wc2 = gather_last(p_c, idx_c); wd2 = gather_last(p_d, idx_d)
nw_c = wc2 / wc2.sum(1, keepdim=True); nw_d = wd2 / wd2.sum(1, keepdim=True)
gn_c = torch.autograd.grad(nw_c.sum(), sc_cpu, retain_graph=True)[0]
gn_d = torch.autograd.grad(nw_d.sum(), sc_dev, retain_graph=True)[0]
print("full route bwd rel (repeat):", rel(gn_d, gn_c))
# gather_last 反向用 index_add CPU fallback —— 试 dim0 转置替代
def gather0_t(x, idx):
    # x [M,K] gather along dim1 via transpose to dim0
    return x.t().gather(0, idx.t()).t()
g0_c = torch.autograd.grad(gather0_t(p_c, idx_c).sum(), sc_cpu)[0]
g0_d = torch.autograd.grad(gather0_t(p_d, idx_d).sum(), sc_dev)[0]
print("transpose-gather0 bwd rel:", rel(g0_d, g0_c))

# ---- 速度 ----
def sync():
    torch_directml.synchronize() if hasattr(torch_directml, "synchronize") else None
x = torch.randn(46, 2048, device=DEV)
w = torch.randn(8192, 2048, device=DEV)
for _ in range(3): y = x @ w.T
float(y.sum())
t0 = time.time()
for _ in range(20):
    y = x @ w.T
    float(y.sum())
print(f"gemm 46x2048x8192 DML+sync: {(time.time()-t0)/20*1e3:.2f} ms")
lg = torch.randn(46, 248320, device=DEV)
yy = torch.randint(0, 248320, (46,), device=DEV)
t0 = time.time()
for _ in range(10):
    ls = F.log_softmax(lg, -1)
    nll = -gather_last(ls, yy[:, None]).squeeze(1)
    float(nll.sum())
print(f"manual CE T46 V248320 DML+sync: {(time.time()-t0)/10*1e3:.2f} ms")
# 大 GEMM：logits 投影 46x2048 @ 2048x248320
wo = torch.randn(248320, 2048, device=DEV)
t0 = time.time()
for _ in range(5):
    logits = x @ wo.T
    float(logits.sum())
print(f"logits gemm 46x2048x248320 DML+sync: {(time.time()-t0)/5*1e3:.2f} ms")