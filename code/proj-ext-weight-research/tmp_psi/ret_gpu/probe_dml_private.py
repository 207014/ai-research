# -*- coding: utf-8 -*-
"""探针：DML 设备分配是否计入进程私有内存？释放后是否归还？（决定冻结权重驻留策略）"""
import os, sys, ctypes, gc
os.environ["OMP_NUM_THREADS"] = "2"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import torch
torch.set_num_threads(2)
import torch_directml
DEV = torch_directml.device()
_k32 = ctypes.windll.kernel32
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_H = _k32.GetCurrentProcess()
_k32.SetPriorityClass(_H, 0x4000)
_k32.SetProcessAffinityMask(_H, 0xF)


class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


def priv(tag):
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(_k32.GetCurrentProcess()), ctypes.byref(p), p.cb)
    print(f"{tag}: private={p.PrivateUsage/2**30:.3f}GiB ws={p.WorkingSetSize/2**30:.3f}GiB", flush=True)
    return p.PrivateUsage / 2**30


priv("start")
a = torch.empty(256 * 1024 * 1024, dtype=torch.float32, device=DEV)   # 1GiB
a.fill_(1.0)
torch.ones(1, device=DEV).cpu()   # 同步
p1 = priv("after 1GiB DML alloc+fill")
del a
gc.collect()
torch.ones(1, device=DEV).cpu()
p2 = priv("after del+gc")
b = torch.empty(256 * 1024 * 1024, dtype=torch.float32, device=DEV)
b.fill_(2.0)
torch.ones(1, device=DEV).cpu()
p3 = priv("after 2nd 1GiB alloc (pool reuse?)")
del b
gc.collect()
torch.ones(1, device=DEV).cpu()
priv("after 2nd del+gc")
# host 对照
c = torch.empty(256 * 1024 * 1024, dtype=torch.float32)
c.fill_(3.0)
priv("after 1GiB HOST alloc")
del c
gc.collect()
priv("after host del+gc")
print("PROBE DONE", flush=True)