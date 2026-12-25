# -*- coding: utf-8 -*-
"""定位私有内存增长点：逐阶段记账 + 池复用测试 + 释放API探测。"""
import os, sys, ctypes, gc, time
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NT_WEIGHT_SRC"] = "int8"
os.environ["NT_EXPERT_CACHE"] = "0"
os.environ["NT_DML_EXPERT_CACHE"] = "8"
os.environ["NT_DML_FROZEN_F32"] = "0"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import torch
torch.set_num_threads(2)
_k32 = ctypes.windll.kernel32
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_H = _k32.GetCurrentProcess()
_k32.SetPriorityClass(_H, 0x4000)
_k32.SetProcessAffinityMask(_H, 0xF)
sys.path.insert(0, r"C:\权重研究\tmp_psi")
sys.path.insert(0, r"D:\研究\life")
import torch_directml
DEV = torch_directml.device()
import native_torch as NT
import run_retention_dml as RD
torch.set_num_threads(2)
_k32.SetPriorityClass(_H, 0x4000)
_k32.SetProcessAffinityMask(_H, 0xF)


def priv(tag):
    p, w = NT.private_gib()
    print(f"[{tag}] private={p} ws={w}", flush=True)
    return p


print("torch_directml attrs:", [a for a in dir(torch_directml) if not a.startswith("_")], flush=True)
print("torch.dml?", hasattr(torch, "dml"), flush=True)
priv("imports")
m = NT.NativeTorch()
priv("NativeTorch init")
z = np.load(RD.ROOT / "tmp_psi" / "_gate_ref_int8.npz")
ids16 = z["t16_ids"].tolist()
ids50 = z["t50_ids"].tolist()


def fwd(ids, tag):
    ctx = m.new_ctx(1, [NT.TorchLibrary(8)])
    t0 = time.time()
    with torch.no_grad():
        lg = m.forward_native(ids, ctx)["logits"].cpu().numpy()
    del lg, ctx
    gc.collect()
    priv(f"{tag} ({time.time()-t0:.1f}s)")


fwd(ids16, "fwd1 T16 cold")
fwd(ids16, "fwd2 T16 warm")
fwd(ids16, "fwd3 T16 warm")
fwd(ids50, "fwd4 T50")
fwd(ids50, "fwd5 T50 warm")
n_i8 = len(RD._FROZEN_I8)
b_i8 = sum(q.numel() + s.numel() * 4 for q, s in RD._FROZEN_I8.values())
print("frozen_i8 resident tensors:", n_i8, "bytes GiB:", round(b_i8 / 2**30, 3), flush=True)
print("frozen_f32 LRU len:", len(RD._FROZEN_F32), flush=True)
print("expert dev LRU len:", len(RD._EXPERT_DEV), flush=True)
# 池复用测试：连续 20 次不同尺寸 alloc/free，看私有是否阶梯增长后平台
sizes = [1024 * 1024 * k for k in (1, 2, 3, 4, 5, 6, 7, 8)]
for rep in range(3):
    for n in sizes:
        t = torch.empty(n, dtype=torch.float32, device=DEV)
        t.fill_(1.0)
        del t
    gc.collect()
    torch.ones(1, device=DEV).cpu()
    priv(f"pool cycle {rep}")
print("PROBE DONE", flush=True)