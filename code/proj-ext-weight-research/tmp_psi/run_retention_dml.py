# -*- coding: utf-8 -*-
"""retention 正验 DML 续跑驱动：native_torch 整链主体上 torch_directml，CPU 只留被迫原语。

设备策略（负责人严令：能显卡就不要CPU；主体必须DML；CPU线程<=2仅host辅助）：
  - 可写子集(86.3M)+AdamW+CE反传+尾段4层：DML。
  - 冻结主干 dense（int8 反量化 f32，~10.15GiB）：DML 常驻（mmap→一次性上传）。
  - 冻结专家（30GiB int8 > 显存）：host int8 mmap 行读出→反量化→DML 有界 LRU（默认160键≈0.6GiB）。
  - 前缀 0..35 层 no_grad 前向也在 DML（同公式同权重；梯度只建尾段，与 CPU 版语义一致）。
  - 被迫 CPU 的原语（DML 不支持/反向错，实测）：
      * aten::index_add 前向 DML 不支持（CPU fallback 警告）——moe 专家散射改用
        one-hot matmul 等价替代? 不：逐专家 rows 连续切片 + 加权累加用 index_select+mul+
        scatter 替代仍撞。实测 index_add 前向在 DML 走 CPU fallback 但结果对（探针 rel=0），
        保留 index_add（自动 fallback，量小：每层≤T*8行×2048）。
      * moe 路由 topk/argsort/unique：离散无梯度，host numpy（T×256，微秒级）。
      * softmax 单独反向 DML 错（探针 bwd rel=1.29）——但 softmax+gather_last 组合反向对
        （9.2e-8）；moe 权重归一 w/w.sum 的 sum 反向经 softmax 撞 bug ⇒ 用
        gather_last(softmax) 后，归一改在 gather 之后做（探针 full route bwd rel=1.26 仍错）。
        干净替代：路由权重 w 用 host numpy 算值（无梯度需求？router 可写须梯度！）
        ⇒ 用 dml_fix.gather_last + 手写归一反向（_NormRoute autograd.Function，
        反向 = softmax 雅可比×归一雅可比，全逐元素+matmul，避开 DML softmax/sum 反向 bug）。
  - dml_fix（life 只读复用）：sigmoid/softplus/tanh/gather_last/sort_desc 干净替代。
  - CE：F.cross_entropy 固定目标下 DML 前向反向都对（探针 7.8e-8/3.5e-9）；直接用。

续跑：复用 native_torch.stage_retention 的臂内检查点（arm_{tag}_{kind}，每觉后落盘）。
本驱动只替换设备层（frozen/expert_weight/张量创建设备），学习/睡眠/见证/判据全部原样。
不跑 35B 源引擎；不编辑 life；不编辑 native_torch.py（monkeypatch 设备函数）。

用法：gpu_env python -I -X utf8 run_retention_dml.py [--configs s2e4_r8,...]
"""
import os, sys, json, time, ctypes, gc, argparse, math
from pathlib import Path

# ---- CPU 纪律：<=2 线程，低优先级，亲和 0x3（cores 0-1），绝不跑满 ----
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NT_WEIGHT_SRC"] = "int8"
os.environ.setdefault("NT_EXPERT_CACHE", "700")   # host LRU 键数（DML 侧另设小缓存）
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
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
_k32.SetPriorityClass(_H, 0x4000)      # BELOW_NORMAL
_k32.SetProcessAffinityMask(_H, 0x3)   # 2 逻辑核

sys.path.insert(0, r"C:\权重研究\tmp_psi")
sys.path.insert(0, r"D:\研究\life")
import torch_directml
DEV = torch_directml.device()

import native_torch as NT
from life.gpu.dml_fix import sigmoid as dsig, softplus as dsoftplus, gather_last

ROOT = NT.ROOT
RET_OUT = NT.RET_OUT


def log(*a):
    print(*a, flush=True)


# ================= 设备层 monkeypatch（不改 native_torch.py 源码） =================
_orig_frozen = NT.frozen
_orig_rope = NT._rope_cs
# 1) frozen：mmap f32 → DML 常驻（一次上传，~10.15GiB；emb/out 也在内）。
_FROZEN_DEV = {}
_FROZEN_BYTES = 0


_UPLOAD_HOST_BUF = torch.empty(1024 * 8192, dtype=torch.float32)   # 复用 host f32 缓冲 32MiB
_UPLOAD_HOST_NP = _UPLOAD_HOST_BUF.numpy()
_UPLOAD_I8_BUF = np.empty(1024 * 8192, dtype=np.int8)              # 复用 int8 缓冲 8MiB
_UPLOAD_F32_TMP = np.empty(256 * 8192, dtype=np.float32)           # 复用 cast 临时 8MiB


def _upload_chunked(name):
    """int8 → DML f32，分块反量化到复用 host 缓冲再 copy_（零新 np 临时分配）。"""
    q, s = NT._int8_parts(name)
    shape = q.shape
    N = shape[0]
    rest = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    dev_t = torch.empty(shape, dtype=torch.float32, device=DEV)
    CH = 256
    per_row = s.shape[0] == N
    sv = None if per_row else float(np.asarray(s).reshape(-1)[0])
    for a in range(0, N, CH):
        b = min(a + CH, N)
        n = (b - a) * rest
        qchunk = q[a:b]
        i8 = _UPLOAD_I8_BUF[:n].reshape(qchunk.shape)
        np.copyto(i8, qchunk)
        hb = _UPLOAD_HOST_NP[:n].reshape(qchunk.shape)
        tmp = _UPLOAD_F32_TMP[:n].reshape(qchunk.shape)
        np.copyto(tmp, i8)                       # int8→f32 cast，无 astype 临时
        if per_row:
            np.multiply(tmp, s[a:b], out=hb)
        else:
            np.multiply(tmp, sv, out=hb)
        dev_t[a:b].copy_(_UPLOAD_HOST_BUF[:n].view(qchunk.shape))
    return dev_t


# 冻结 dense（非专家）以 int8 常驻 DML（~1.7GiB），用时反量化 f32（有界 LRU）。
# 相比 f32 全常驻 6.9GiB 省 ~5.2GiB 显存（16GB 共享卡关键）。emb/output 留 host mmap。
_FROZEN_I8 = {}      # name -> (q_dev int8, s_dev f32)
_FROZEN_F32 = {}     # name -> f32 dev（LRU）
_FROZEN_F32_MAX = int(os.environ.get("NT_DML_FROZEN_F32", "40"))   # 40 张量 f32 ≈ 0.5GiB


def _frozen_i8(name):
    t = _FROZEN_I8.get(name)
    if t is None:
        q, s = NT._int8_parts(name)
        qd = torch.from_numpy(np.ascontiguousarray(q)).to(DEV)
        sd = torch.from_numpy(np.ascontiguousarray(s, dtype=np.float32)).to(DEV)
        t = (qd, sd)
        _FROZEN_I8[name] = t
    return t


def frozen_dev(name):
    global _FROZEN_BYTES
    if name in ("token_embd_weight", "output_weight"):
        t = _FROZEN_DEV.get(name)
        if t is None:
            t = _orig_frozen(name)      # CPU mmap
            _FROZEN_DEV[name] = t
        return t
    t = _FROZEN_F32.get(name)
    if t is None:
        qd, sd = _frozen_i8(name)
        t = qd.to(torch.float32) * sd
        if len(_FROZEN_F32) >= _FROZEN_F32_MAX:
            _FROZEN_F32.pop(next(iter(_FROZEN_F32)))
        _FROZEN_F32[name] = t
    else:
        _FROZEN_F32[name] = _FROZEN_F32.pop(name)
    return t


# 2) expert_weight：host int8 行反量化 → DML 小 LRU（显存有界）。
_EXPERT_DEV = {}
_EXPERT_DEV_MAX = int(os.environ.get("NT_DML_EXPERT_CACHE", "48"))   # 48 单矩阵键≈0.1GiB（gate/up/down 各 4/2/4MiB）
_EXPERT_DEV_BYTES = 0


_EXPERT_HOST_BUF = torch.empty(2048 * 2048, dtype=torch.float32)   # 复用 host f32 缓冲 16MiB
_EXPERT_HOST_NP = _EXPERT_HOST_BUF.numpy()
_EXPERT_I8_BUF = np.empty(2048 * 2048, dtype=np.int8)              # 复用 int8 读缓冲 4MiB
_EXPERT_F32_TMP = np.empty(64 * 2048, dtype=np.float32)            # 复用 astype 临时 0.5MiB


def expert_weight_dev(name, e):
    global _EXPERT_DEV_BYTES
    key = (name, e)
    t = _EXPERT_DEV.get(key)
    if t is None:
        q, s = NT._int8_parts(name)
        qe = q[e]; se = s[e]
        n = qe.size
        i8 = _EXPERT_I8_BUF[:n].reshape(qe.shape)
        np.copyto(i8, qe)
        hb = _EXPERT_HOST_NP[:n].reshape(qe.shape)
        rows = qe.shape[0]
        cols = qe.shape[1] if qe.ndim > 1 else 1
        # 64 行块：astype 临时复用 _EXPERT_F32_TMP（零新分配），multiply out 到 hb
        per_row_scale = se.shape[0] == rows
        sv = None if per_row_scale else float(np.asarray(se).reshape(-1)[0])
        for a in range(0, rows, 64):
            b = min(a + 64, rows)
            cnt = (b - a) * cols
            tmp = _EXPERT_F32_TMP[:cnt].reshape(b - a, cols)
            np.copyto(tmp, i8[a:b])           # int8→f32 转换（copyto 做 dtype cast，无 astype 临时）
            if per_row_scale:
                np.multiply(tmp, se[a:b], out=hb[a:b])
            else:
                np.multiply(tmp, sv, out=hb[a:b])
        t = torch.empty(qe.shape, dtype=torch.float32, device=DEV)
        t.copy_(_EXPERT_HOST_BUF[:n].view(qe.shape))
        if len(_EXPERT_DEV) >= _EXPERT_DEV_MAX:
            old = _EXPERT_DEV.pop(next(iter(_EXPERT_DEV)))
            _EXPERT_DEV_BYTES -= old.numel() * 4
        _EXPERT_DEV[key] = t
        _EXPERT_DEV_BYTES += t.numel() * 4
    else:
        _EXPERT_DEV[key] = _EXPERT_DEV.pop(key)
    return t


# 3) 逐元素：sigmoid/softplus 用 dml_fix（DML 非contiguous反向 bug 干净替代）。
def sig_dev(x):
    return dsig(x)


def softplus_dev(x):
    return dsoftplus(x)


# 4) moe 路由权重：DML softmax 单独反向错、w/w.sum 归一组合反向错（探针实测）。
#    干净替代 _RouteW：前向 = gather_last(softmax(scores), idx) 再行归一；
#    反向手写：设 p=softmax(s)，g=gather(p,idx)，w=g/Σg。
#    dw/dg = (I - w·1ᵀ)/Σg ；dg/dp = gather 转置（scatter 到 idx 位）；
#    dp/ds = softmax 雅可比 (diag(p) - p pᵀ)。
#    合并：ds = p * (scatter(dw_norm, idx) - p * Σ scatter(dw_norm, idx))，
#    其中 dw_norm = (dw - w*Σ(dw*w)) / Σg。全逐元素+gather_last，避开 bug 原语。
class _RouteW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, idx):
        p = scores.softmax(-1)
        g = gather_last(p, idx)
        s = g.sum(1, keepdim=True)
        w = g / s
        ctx.save_for_backward(p, idx, w, s)
        return w

    @staticmethod
    def backward(ctx, dw):
        p, idx, w, s = ctx.saved_tensors
        dw = dw.contiguous()
        # 归一雅可比：dg = (dw - w * (dw*w).sum(1,keepdim)) / s
        dg = (dw - w * (dw * w).sum(1, keepdim=True)) / s
        # scatter dg 回 idx 位（DML scatter 反向错 ⇒ 用 one-hot matmul：T×256 = T×8 @ 8×256）
        # one-hot 由 idx 构造（host numpy，离散无梯度）
        idx_h = idx.detach().cpu().numpy()
        T, K = idx_h.shape
        oh = np.zeros((T, K, p.shape[1]), dtype=np.float32)
        oh[np.arange(T)[:, None], np.arange(K)[None, :], idx_h] = 1.0
        oh_t = torch.from_numpy(oh).to(p.device)
        dp = torch.bmm(oh_t.transpose(1, 2), dg.unsqueeze(-1)).squeeze(-1)  # [T,256]
        # softmax 雅可比
        ds = p * (dp - p * dp.sum(1, keepdim=True))
        return ds, None


def route_w_dev(scores, idx):
    return _RouteW.apply(scores, idx)


# 5) moe_forward 重写：路由 host numpy（离散）+ _RouteW（可导）+ 专家 DML LRU +
#    index_add（DML 自动 CPU fallback，量小，结果已验 rel=0）。其余与 NT.moe_forward 同式。
class _ExpertApply(torch.autograd.Function):
    """单个专家的 silu(xe@ge.T)*(xe@ue.T)@de.T。forward 用完即释放权重；
    backward 从 host mmap 重取权重重算中间量（专家冻结无 grad_w）⇒ 反传图不钉住
    每窗 ~200 专家×12MiB×4层 ≈ 9.6GiB 显存。只存 xe（[n,2048] 小）。"""

    @staticmethod
    def forward(ctx, xe, ge_name, ue_name, de_name, e):
        ge = expert_weight_dev(ge_name, e)
        ue = expert_weight_dev(ue_name, e)
        de = expert_weight_dev(de_name, e)
        h = torch.nn.functional.silu(xe @ ge.T) * (xe @ ue.T)
        ye = h @ de.T
        ctx.save_for_backward(xe)
        ctx.names = (ge_name, ue_name, de_name, e)
        return ye

    @staticmethod
    def backward(ctx, g):
        xe, = ctx.saved_tensors
        ge_name, ue_name, de_name, e = ctx.names
        ge = expert_weight_dev(ge_name, e)
        ue = expert_weight_dev(ue_name, e)
        de = expert_weight_dev(de_name, e)
        g = g.contiguous()
        h1 = xe @ ge.T
        h2 = xe @ ue.T
        s1 = dsig(h1)
        silu_h1 = h1 * s1
        gh = g @ de                                   # [n,512]
        gh1 = gh * h2 * (s1 * (1 + h1 * (1 - s1)))    # d silu
        gu = gh * silu_h1
        gxe = gh1 @ ge + gu @ ue
        return gxe, None, None, None, None


def moe_forward_dev(x, L, P):
    T = x.shape[0]
    router = P(f"blk_{L}_ffn_gate_inp_weight")
    scores = x @ router.T
    sc = scores.detach().cpu().numpy()
    idx_np = np.argsort(-sc, axis=1, kind="stable")[:, :8].astype(np.int64)
    idx = torch.from_numpy(idx_np).to(x.device)
    w = route_w_dev(scores, idx)
    ge_name = f"blk_{L}_ffn_gate_exps_weight"
    ue_name = f"blk_{L}_ffn_up_exps_weight"
    de_name = f"blk_{L}_ffn_down_exps_weight"
    out = torch.zeros(T, 2048, dtype=x.dtype, device=x.device)
    # host numpy 分组（离散，无梯度）
    flat_np = idx_np.reshape(-1)
    order_np = np.argsort(flat_np, kind="stable")
    sf = flat_np[order_np]
    uniq_np, first = np.unique(sf, return_index=True)
    bounds_np = np.concatenate([first, [len(sf)]])
    wf = w.reshape(-1)[torch.from_numpy(order_np).to(x.device)]
    rows_np = (order_np // 8).astype(np.int64)
    rows_all = torch.from_numpy(rows_np).to(x.device)
    grad_on = torch.is_grad_enabled() and x.requires_grad
    for ei in range(len(uniq_np)):
        e = int(uniq_np[ei])
        a, b = int(bounds_np[ei]), int(bounds_np[ei + 1])
        rows = rows_all[a:b]
        xe = x.index_select(0, rows)
        if grad_on:
            ye = _ExpertApply.apply(xe, ge_name, ue_name, de_name, e)
        else:
            ge = expert_weight_dev(ge_name, e); ue = expert_weight_dev(ue_name, e); de = expert_weight_dev(de_name, e)
            h = torch.nn.functional.silu(xe @ ge.T) * (xe @ ue.T)
            ye = h @ de.T
        # one-hot matmul 散射（DML index_add 走 CPU fallback 每组合同步 ⇒ 换 matmul，
        # 数学同 index_add：out[rows] += wf*ye，rows 无重复（每 token 每专家至多一条路由））
        n = b - a
        oh = np.zeros((T, n), dtype=np.float32)
        oh[rows_np[a:b], np.arange(n)] = 1.0
        oh_t = torch.from_numpy(oh).to(x.device)
        out = out + oh_t @ (wf[a:b][:, None] * ye)
    gs = P(f"blk_{L}_ffn_gate_shexp_weight"); us = P(f"blk_{L}_ffn_up_shexp_weight")
    ds = P(f"blk_{L}_ffn_down_shexp_weight"); gi = P(f"blk_{L}_ffn_gate_inp_shexp_weight")
    shh = torch.nn.functional.silu(x @ gs.T) * (x @ us.T)
    sh = shh @ ds.T
    return out + sh * dsig(x @ gi)[:, None], idx


# 6) gdn/attn/hc 里的 sig/softplus 替换 + 张量创建设备。
#    NT 的原语函数引用模块级 sig/silu/frozen/expert_weight/moe_forward；
#    直接替换 NT 模块属性即可让 NativeTorch._layer 走 DML 路径。
NT.frozen = frozen_dev
NT.expert_weight = expert_weight_dev
NT.sig = sig_dev
NT.moe_forward = moe_forward_dev
# softplus：NT.gdn_forward 用 F.softplus —— 替换 NT.F 为代理模块
import types
_F_proxy = types.SimpleNamespace()
for _n in dir(torch.nn.functional):
    setattr(_F_proxy, _n, getattr(torch.nn.functional, _n))
_F_proxy.softplus = softplus_dev
_F_proxy.sigmoid = dsig


# DML F.cross_entropy 反向对非均匀上游梯度错（实测 rel=2.06，大/小词表都错）⇒
# 干净替代：-log_softmax(logits).gather(target)。前向值同 CE，反向经 log_softmax+gather_last
# （实测 rel=3.7e-9）。只支持 reduction='none'（NT/life 全用 none）；CPU 走原生。
def _ce_dev(input, target, weight=None, ignore_index=-100, reduction="none", label_smoothing=0.0):
    if input.device.type == "cpu" or weight is not None or label_smoothing != 0.0 or reduction != "none":
        return torch.nn.functional.cross_entropy(input, target, weight=weight, ignore_index=ignore_index,
                                                 reduction=reduction, label_smoothing=label_smoothing)
    ls = torch.nn.functional.log_softmax(input, -1)
    nll = -gather_last(ls, target[:, None]).squeeze(1)
    if ignore_index >= 0:
        nll = nll * (target != ignore_index).to(nll.dtype)
    return nll


_F_proxy.cross_entropy = _ce_dev
NT.F = _F_proxy
# torch 代理：张量创建默认 DML（NT 原语里 torch.zeros/arange/ones/empty/cat/triu/tensor）
_T_proxy = types.SimpleNamespace()
for _n in dir(torch):
    setattr(_T_proxy, _n, getattr(torch, _n))


def _dev_factory(fn):
    def wrapper(*a, **k):
        if "device" not in k and fn in _DEV_AWARE:
            k["device"] = DEV
        return fn(*a, **k)
    return wrapper


_DEV_AWARE = {torch.zeros, torch.ones, torch.empty, torch.arange}
for _n in ("zeros", "ones", "empty", "arange"):
    setattr(_T_proxy, _n, _dev_factory(getattr(torch, _n)))
# triu 无 device 参数：输入已是 DML（ones 代理）⇒ 直接透传
_T_proxy.triu = torch.triu
_orig_tensor = torch.tensor
# DML torch.cat 含 0 尺寸张量时崩（探针实测 RuntimeError()）⇒ 过滤空张量再 cat。
_orig_cat = torch.cat


def _cat_dev(tensors, *a, **k):
    ts = [t for t in tensors if t.numel() > 0 or all(s != 0 for s in t.shape)]
    # 保留非零尺寸维度为0的合法情形极少；这里只滤掉含 0 维的张量
    ts = [t for t in tensors if 0 not in t.shape]
    if not ts:
        return tensors[0]
    if len(ts) == 1:
        return ts[0]
    return _orig_cat(ts, *a, **k)


_T_proxy.cat = _cat_dev


def _tensor_dev(*a, **k):
    # f64 留 CPU（DML 无 f64；见证 L0/统计用）；其余默认 DML
    dt = k.get("dtype", None)
    if "device" not in k and dt not in (torch.float64, torch.double):
        k["device"] = DEV
    return _orig_tensor(*a, **k)


_T_proxy.tensor = _tensor_dev
NT.torch = _T_proxy
# rope 表：f64 计算留 CPU（DML 无 f64），结果 .to(DEV)
_ROPE_DEV = {}


def _rope_cs_dev(P):
    if P not in _ROPE_DEV:
        i = torch.arange(32, dtype=torch.float64)
        inv = 1e7 ** (-2.0 * i / 64)
        th = torch.arange(P, dtype=torch.float64)[:, None] * inv[None, :]
        _ROPE_DEV[P] = (th.cos().float().to(DEV), th.sin().float().to(DEV))
    return _ROPE_DEV[P]


NT._rope_cs = _rope_cs_dev
# ple_emb_ctx 返回 CPU numpy tensor → .to(DEV)
_orig_ple = NT.ple_emb_ctx


def ple_dev(prev_ids, new_ids):
    return _orig_ple(prev_ids, new_ids).to(DEV)


NT.ple_emb_ctx = ple_dev
# apply_rope 里 pos.min()/max() 是 DML tensor → int() 同步可接受（每窗一次）
# NativeCtx 状态创建：torch.zeros 已被代理 → DML。state_dict/load_state_dict 的 clone 保持设备。
# Life.save 的 torch.save 对 DML tensor：_atomic_torch_save 里 torch.equal(chk[k], v) ——
# chk 从盘加载是 CPU，v 是 DML ⇒ torch.equal 跨设备会报错。
# 解决：NativeTorch.writable_state/state_dict 落盘前 .cpu()。
# Life.save 用 self.m.state_dict()（nn.Module 默认）——NativeTorch 没覆写 state_dict，
# 默认收集 parameters+buffers（DML）。torch.save(DML tensor) 可序列化（pickle 走 cpu），
# 但重读校验 torch.equal(chk_cpu, v_dml) 跨设备 ⇒ 需让 state_dict 返回 CPU。
_orig_state_dict = NT.NativeTorch.state_dict


def state_dict_cpu(self, *a, **k):
    sd = _orig_state_dict(self, *a, **k)
    return {kk: (vv.cpu() if torch.is_tensor(vv) else vv) for kk, vv in sd.items()}


NT.NativeTorch.state_dict = state_dict_cpu


# Life.save 的 payload 含 opts/ctx/sleeper 里的 DML tensor；_atomic_torch_save 重读校验
# torch.equal(chk_cpu, v_dml) 跨设备报错 ⇒ 包装 save：把整个 payload 递归搬 CPU 再走原 save。
def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


import life.run.life as LIFE_MOD
_orig_atomic_save = LIFE_MOD.Life._atomic_torch_save   # staticmethod ⇒ 普通函数


def atomic_save_cpu(payload, path):
    return _orig_atomic_save(_to_cpu(payload), path)


LIFE_MOD.Life._atomic_torch_save = staticmethod(atomic_save_cpu)

# save_weights 用 model.state_dict()（已 CPU 包装）但 weights_only=True 加载 DML-saved
# 张量会撞 _rebuild_device_tensor_from_numpy 不允许 ⇒ 包装 save_weights 走 CPU state_dict。
import life.run.sleep as SLP_MOD
_orig_save_weights = SLP_MOD.save_weights


def save_weights_dev(model, path):
    if not path:
        return
    os.makedirs(path, exist_ok=True)
    f = os.path.join(path, "weights.pt")
    tmp = f + ".tmp"
    sd = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in model.state_dict().items()}
    torch.save({"model": sd}, tmp, _use_new_zipfile_serialization=False)
    with open(tmp, "rb+") as h:
        os.fsync(h.fileno())
    try:
        chk = torch.load(tmp, weights_only=True)["model"]
        ok = all(torch.equal(chk[k], v) for k, v in sd.items())
    except Exception:
        ok = False
    if not ok:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise IOError("权重写盘后重读不一致")
    os.replace(tmp, f)


SLP_MOD.save_weights = save_weights_dev
LIFE_MOD.save_weights = save_weights_dev

# ---- 测量阶段细粒度日志（定位崩溃点）+ 生成循环 gc 防 DML 分配器碎片 ----
_orig_tendency = NT.tendency


def tendency_log(model, voc, sit, said):
    print(f"[meas] tendency {sit} ...", flush=True)
    t0 = time.time()
    r = _orig_tendency(model, voc, sit, said)
    print(f"[meas] tendency {sit} = {r:.6g} ({time.time()-t0:.0f}s)", flush=True)
    return r


NT.tendency = tendency_log
_orig_measure = SLP_MOD.Sleeper.measure


def measure_log(self, js):
    print(f"[meas] witness measure n={len(js)} ...", flush=True)
    t0 = time.time()
    r = _orig_measure(self, js)
    print(f"[meas] witness measure done ({time.time()-t0:.0f}s)", flush=True)
    return r


SLP_MOD.Sleeper.measure = measure_log
# save_weights 同样校验 model.state_dict()（已 CPU）⇒ 无需改。
# load_state_dict：CPU 存档 → DML 参数。nn.Module.load_state_dict 用 param.copy_(input)
# 跨设备 copy_ 支持（DML←CPU）。但 _load_full_state 里 ctx.__dict__.update(d["ctx"])
# 把 CPU 状态张量直接塞进 ctx ⇒ 前向时 DML 权重 × CPU 状态会报错。
# 解决：包装 NativeCtx.load_state_dict 不够（Life 走 __dict__.update）。
# 改在 Life._load_full_state 之后把 ctx 张量搬 DML：包装 make_arm_life/make_life。
_orig_make_life = NT.make_life


def _ctx_to_dev(ctx):
    for L in NT.GDN:
        if L in ctx.gdn:
            ctx.gdn[L] = {k: v.to(DEV) for k, v in ctx.gdn[L].items()}
    for L in NT.ATTN:
        if L in ctx.kv:
            ctx.kv[L] = {k: v.to(DEV) for k, v in ctx.kv[L].items()}
    ctx.ple_hist = ctx.ple_hist.to(DEV)


def make_life_dev(*a, **k):
    life = _orig_make_life(*a, **k)
    _ctx_to_dev(life.ctx)
    return life


NT.make_life = make_life_dev
# make_arm_life 内部调 make_life（已被替换）⇒ 自动生效。
# Life._load_full_state 里 opts load_state_dict：AdamW state 从 CPU 存档 load 到 DML param —
# torch optim load_state_dict 会 cast state 到 param.device（_cast_optimizer_state）⇒ OK。
# mem_values：nn.Embedding(sparse=True) 在 DML 无稀疏 ⇒ make_opt 已设备感知（V.device!=cpu 走稠密）。
# 但 NativeTorch.mem_values 创建在 CPU（nn.Embedding 默认）⇒ to(DEV)。
_orig_NT_init = NT.NativeTorch.__init__


def NT_init_dev(self, *a, **k):
    _orig_NT_init(self, *a, **k)
    # DML 不支持跨设备 set_data ⇒ 重建 Parameter 并重新注册 + 更新 _pnames/_pmap
    new_pnames = []
    for ln, name, p in self._pnames:
        if name.startswith("blk_"):
            L, suf = name[4:].split("_", 1)
            reg = f"blocks__{L}__{suf}"
        else:
            reg = f"output__{name}"
        newp = torch.nn.Parameter(p.detach().to(DEV), requires_grad=p.requires_grad)
        setattr(self, reg, newp)
        new_pnames.append((ln, name, newp))
    self._pnames = new_pnames
    self._pmap = {name: p for _, name, p in self._pnames}
    self.mem_values = torch.nn.Embedding(4, 8, sparse=True, device=DEV)
    torch.nn.init.zeros_(self.mem_values.weight)
    self.loss_w = self.loss_w.to(DEV)


NT.NativeTorch.__init__ = NT_init_dev
# forward 里 ids/targets 是 life 传来的 CPU tensor（torch.tensor([x]) 在 life 代码里，CPU）
# ⇒ forward 入口 .to(DEV)。包装 forward/forward_native。
_orig_forward = NT.NativeTorch.forward


def forward_dev(self, ids, ctx, targets=None, window=None, opt=None):
    # life 代码在 CPU 建 ids/targets/mask；_learn_batch 用 self.m.loss_w[y] 与 mask.to(nll.dtype)
    # 要求 y/mask 与 loss_w/nll 同设备。入口把 ids/targets 搬 DML，但 life 的 y/mask 仍是 CPU。
    # 解决：forward 内 targets 搬 DML（nll 在 DML）；_learn_batch 的 y/mask 由 life 传 CPU ⇒
    # 包装 _learn_batch 把 x/y/mask 搬 DML（life 只读，不改源码）。
    ids = ids.to(DEV)
    if targets is not None:
        targets = targets.to(DEV)
    return _orig_forward(self, ids, ctx, targets=targets, window=window, opt=opt)


NT.NativeTorch.forward = forward_dev

# 包装 Life._learn_batch：x/y/mask 搬 DML（life 源码只读）。
import life.run.life as LIFE_MOD
_orig_learn_batch = LIFE_MOD.Life._learn_batch


def learn_batch_dev(self, x, y, mask, ctx):
    return _orig_learn_batch(self, x.to(DEV), y.to(DEV), mask.to(DEV), ctx)


LIFE_MOD.Life._learn_batch = learn_batch_dev

# 库（TorchLibrary）留 CPU：卡/内容是零占位（编译身体无检索），lib.detach 的 torch.cat
# 在 DML 撞 unbox 内部断言；库只供重放取材（tokens/end_pos/source 是 python list），
# 不参与前向/反传 ⇒ 留 CPU 安全且省显存。lib_append 的 card/content 用 CPU torch.zeros。
_orig_lib_append = NT.lib_append


def lib_append_dev(life, ids, source, end=None):
    lib = life.lib
    end = life.ctx.pos if end is None else int(end)
    card = torch.zeros(life.lib.D)            # CPU
    content = torch.zeros(1, life.lib.D)      # CPU
    lib.append(ids, card, content, end, source)
    lib.detach()


NT.lib_append = lib_append_dev
_orig_forward_native = NT.NativeTorch.forward_native


def forward_native_dev(self, qids, ctx, targets=None):
    return _orig_forward_native(self, qids, ctx, targets=targets)


NT.NativeTorch.forward_native = forward_native_dev


# _chain 重写：emb 行 gather 在 host（CPU mmap）再上传，避免 DML 整表索引物化 T×V×d。
# 其余与 NT._chain 逐行同式（层循环/no_grad 前缀/状态接力/输出头）。
def _chain_dev(self, qids, ctx, grad_from):
    T = len(qids)
    if self._emb_mm is None:
        self._emb_mm = frozen_dev("token_embd_weight")   # CPU mmap
        self._out_mm = frozen_dev("output_weight")       # CPU mmap（投影分块上传）
    idx = torch.tensor(qids, dtype=torch.long)           # CPU
    emb = self._emb_mm[idx].to(DEV)                      # host gather → 上传 [T,2048]
    R = emb[:, None, :].repeat(1, 4, 1)
    pe = ple_dev(ctx.ids, qids) if 1 in NT.PLE_LAYERS else None
    p0 = ctx.pos
    for L in range(40):
        if L < grad_from:
            with torch.no_grad():
                R = self._layer(L, R, pe, ctx, p0)
        else:
            R = self._layer(L, R, pe, ctx, p0)
    for L in NT.GDN:
        ctx.gdn[L] = {k: v.detach() for k, v in ctx.gdn[L].items()}
    for L in NT.ATTN:
        ctx.kv[L] = {k: v.detach() for k, v in ctx.kv[L].items()}
    ctx.ple_hist = ctx.ple_hist.detach()
    ctx.ids.extend(qids)
    ctx.pos += T
    if grad_from >= 40:
        with torch.no_grad():
            rn = NT.output_head(R, self.P)
            logits = _out_proj_dev(rn, self._out_mm)
    else:
        rn = NT.output_head(R, self.P)
        logits = _out_proj_dev(rn, self._out_mm)
    return rn, logits


# output 投影：output_weight [248320,2048] 留 CPU mmap，分块上传 DML 做 rn@W.T。
# 关键：普通 matmul 的 autograd 会把每块 w 存进反传图（=整表 1.9GiB 又回显存）⇒
# 自定义 Function：forward 分块算完即释放 w；backward 重算 grad_rn=Σ g[:,chunk]@w_chunk
# （w 冻结无需 grad_w），只存 rn（[T,2048] 小）⇒ 显存峰值只有 logits+grad_logits。
_OUT_CHUNK = 16384


class _OutProj(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rn, out_mm):
        V = out_mm.shape[0]
        parts = []
        for a in range(0, V, _OUT_CHUNK):
            b = min(a + _OUT_CHUNK, V)
            w = out_mm[a:b].to(DEV)
            parts.append(rn @ w.T)
            del w
        logits = torch.cat(parts, dim=1)
        ctx.save_for_backward(rn)
        ctx.out_mm = out_mm
        return logits

    @staticmethod
    def backward(ctx, g):
        rn, = ctx.saved_tensors
        out_mm = ctx.out_mm
        g = g.contiguous()
        V = out_mm.shape[0]
        grad_rn = torch.zeros_like(rn)
        for a in range(0, V, _OUT_CHUNK):
            b = min(a + _OUT_CHUNK, V)
            w = out_mm[a:b].to(DEV)
            grad_rn = grad_rn + g[:, a:b] @ w
            del w
        return grad_rn, None


def _out_proj_dev(rn, out_mm):
    if torch.is_grad_enabled() and rn.requires_grad:
        return _OutProj.apply(rn, out_mm)
    V = out_mm.shape[0]
    parts = []
    for a in range(0, V, _OUT_CHUNK):
        b = min(a + _OUT_CHUNK, V)
        w = out_mm[a:b].to(DEV)
        parts.append(rn @ w.T)
        del w
    return torch.cat(parts, dim=1)


NT.NativeTorch._chain = _chain_dev
# _chain 里 emb 索引 torch.tensor(qids) 已被代理 → DML；_emb_mm 是 frozen_dev → DML。OK。
# tendency/heldout_check 里 model(torch.tensor(...)) 走 life 外部 CPU tensor → forward_dev 搬。
# 但 tendency 里 out["nll"] 在 DML，.mean() → float() 同步 OK。
# heldout_check：pred=out["logits"][0].argmax(-1) DML；y=torch.tensor(ids[1:]) CPU ⇒
# (pred==y) 跨设备报错。包装 heldout_check 的 y 搬运：替换 NT.heldout_check。
_orig_heldout = NT.heldout_check


def heldout_dev(model, voc, n_texts=4):
    h = json.load(open(ROOT / "reverse_35b" / "native_heldout_20261208.json", encoding="utf-8"))
    picks = [h[0], h[1], h[4], h[5]] if n_texts == 4 else h[:n_texts]
    tot = hit = 0
    per = []
    for item in picks:
        print(f"[meas] heldout top1 {item['id']} ...", flush=True)
        ids = voc.encode(item["text"])
        ctx = model.new_ctx(1, [NT.TorchLibrary(8)])
        ctx.write = False
        with torch.no_grad():
            out = model(torch.tensor([ids[:-1]]), ctx, targets=torch.tensor([ids[1:]]))
        pred = out["logits"][0].argmax(-1).cpu()
        del out
        y = torch.tensor(ids[1:])
        hh = int((pred == y).sum()); nn_ = len(y)
        hit += hh; tot += nn_
        per.append({"id": item["id"], "top1": f"{hh}/{nn_}", "acc": round(hh / nn_, 4)})
        gc.collect()
    gens = []
    for item in picks[:2]:
        print(f"[meas] heldout gen {item['id']} ...", flush=True)
        ids = voc.encode(item["text"])
        ctx = model.new_ctx(1, [NT.TorchLibrary(8)])
        ctx.write = False
        with torch.no_grad():
            lg = model(torch.tensor([ids]), ctx)["logits"][0, -1]
            out_ids = []
            for _ in range(20):
                t = int(lg.argmax())
                if t < NT.N_SPECIAL_LIFE:
                    break
                out_ids.append(t)
                lg = model(torch.tensor([[t]]), ctx)["logits"][0, -1]
                gc.collect()          # T=1 循环每步释放中间张量，防 DML 分配器碎片崩溃
        gens.append({"id": item["id"], "continuation": voc.decode(out_ids)})
        gc.collect()
    return {"top1_acc": round(hit / max(tot, 1), 4), "n_pred": tot, "per_text": per, "generations": gens}


NT.heldout_check = heldout_dev
# measure 里 out["nll"][0,...].mean().item() DML→OK；out["h"] DML → participation torch.cov DML
# 可能不支持 ⇒ 包装 Sleeper.measure 的 H 搬 CPU。measure 返回 (L tensor f64 CPU, H)。
# L 由 .item() 列表构造 CPU；H=torch.cat(out["h"]...) DML。participation(h) 用 h.T.double() cov。
# 包装 participation：h.cpu()。
import life.run.sleep as SLP
_orig_participation = SLP.participation


def participation_dev(h):
    return _orig_participation(h.cpu())


SLP.participation = participation_dev

# DML 无 foreach/fused ⇒ AdamW 与 clip_grad_norm_ 强制单张量路径（life 学习规则不变，只换执行路径）
_orig_AdamW = torch.optim.AdamW


class AdamWDev(_orig_AdamW):
    def __init__(self, *a, **k):
        k["foreach"] = False
        k["fused"] = False
        super().__init__(*a, **k)


torch.optim.AdamW = AdamWDev

# CPU 存档优化器布局 = (dense AdamW 2组[rest,keys], SparseAdam 1组[V])。
# DML 无 SparseAdam ⇒ 用两个 dense AdamW 复刻同一 2-优化器/3-组布局，
# 使 Life._load_full_state 的 zip(opts, d["opts"]) 逐组对齐（V 是占位零表无梯度，step 空转）。
import life.run.life as LIFE_MOD
import life.train.train as TRAIN_MOD
from life.model.memory import PKMemory as _PKM


def make_opt_dev(model, lr, wd, params=None):
    V = model.mem_values.weight
    params = list(model.parameters()) if params is None else list(params)
    keys = [p for p in params if p is not V and any(p is getattr(b.ffn, s, None)
            for b in model.blocks if isinstance(b.ffn, _PKM) for s in ("k1", "k2"))]
    special = {id(V)} | {id(p) for p in keys}
    rest = [p for p in params if id(p) not in special]
    dense = AdamWDev([{"params": rest, "weight_decay": wd, "lr_mult": 1.0},
                      {"params": keys, "weight_decay": 0.0, "lr_mult": 1.0}],
                     lr=lr, betas=(0.9, 0.95))
    vopt = AdamWDev([{"params": [V], "weight_decay": 0.0, "lr_mult": model.cfg.pkm_lr_mult}],
                    lr=lr * model.cfg.pkm_lr_mult, betas=(0.9, 0.95))
    return dense, vopt


# CPU 存档 opt1 是 SparseAdam（group 无 weight_decay/amsgrad 等 AdamW 键）。
# load_state_dict 会用存档 group 覆盖新 AdamW group 的超参 ⇒ 缺 weight_decay 键 ⇒ step KeyError。
# 包装 load_state_dict：加载后把缺失的 AdamW 默认超参补回（值用新优化器的默认，不改 life 学习规则）。
_orig_opt_load = torch.optim.Optimizer.load_state_dict


def opt_load_dev(self, state_dict):
    _orig_opt_load(self, state_dict)
    defaults = self.defaults
    for g in self.param_groups:
        for k, v in defaults.items():
            if k not in g:
                g[k] = v


torch.optim.Optimizer.load_state_dict = opt_load_dev


LIFE_MOD.make_opt = make_opt_dev
TRAIN_MOD.make_opt = make_opt_dev
NT.make_opt = make_opt_dev
_orig_clip = torch.nn.utils.clip_grad_norm_


def clip_dev(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    return _orig_clip(parameters, max_norm, norm_type, error_if_nonfinite, foreach=False)


torch.nn.utils.clip_grad_norm_ = clip_dev
# stage_retention 里 d=(L0-L1).numpy()：L0/L1 是 measure 返回 CPU f64 ⇒ OK。
# decay_state：f=(n*rest_rate()).exp() —— rest_rate 用 NT.frozen(已DML) ⇒ f DML；
# st["S"] DML ⇒ OK。torch.zeros_like 保持设备。
# _Mix.rest_rate 用 F.softplus（NT.F 代理 → dsoftplus）⇒ DML。OK。
# teach_round_il / lib_append：card=torch.zeros(life.lib.D) 被 NT.torch 代理 → DML；
# lib.append 存 DML card；lib.detach stack DML；dream 里 cards.double() DML 可能不支持 f64。
# dream 只在 consolidate 里调；co_counts 空（编译身体无检索）⇒ pairs 空 ⇒ dream 早退。OK。
# pick_replay：torch.randint(generator=self.rng CPU) ⇒ CPU tensor；lib.sal python list ⇒ OK。
# feed：torch.tensor([toks]) 在 life 代码 CPU → forward_dev 搬。OK。

# ================= 对拍门（DML 整链 vs int8 参照） =================
def gate_dml():
    t0 = time.time()
    m = NT.NativeTorch()
    z = np.load(ROOT / "tmp_psi" / "_gate_ref_int8.npz")
    gates = []
    for key, tag in (("t16", "feedback_T16"), ("t50", "cases_T50")):
        ids = z[f"{key}_ids"].tolist(); ref = z[f"{key}_logits"]
        ctx = m.new_ctx(1, [NT.TorchLibrary(8)])
        tt = time.time()
        with torch.no_grad():
            lg = m.forward_native(ids, ctx)["logits"].cpu().numpy()
        r = NT.rel(lg, ref); top1 = bool((lg.argmax(1) == ref.argmax(1)).all())
        gates.append({"input": tag, "T": len(ids), "rel": r, "top1_all_match": top1,
                      "seconds": round(time.time() - tt, 2)})
        log(f"[dml gate {tag}] rel={r:.2e} top1={top1} ({gates[-1]['seconds']}s)")
    for sit in ("我去商店", "我饿了", "天冷了"):
        ids = z[f"probe_{sit}_ids"].tolist(); ref = z[f"probe_{sit}_logits"]
        ctx = m.new_ctx(1, [NT.TorchLibrary(8)])
        with torch.no_grad():
            lg = m.forward_native(ids, ctx)["logits"].cpu().numpy()
        r = NT.rel(lg, ref)
        gates.append({"input": f"probe_{sit}", "T": len(ids), "rel": r,
                      "top1_all_match": bool((lg.argmax(1) == ref.argmax(1)).all())})
        log(f"[dml gate probe {sit}] rel={r:.2e}")
    ids = z["t50_ids"].tolist(); ref = z["t50_logits"]
    ctx = m.new_ctx(1, [NT.TorchLibrary(8)])
    with torch.no_grad():
        m.forward_native(ids[:20], ctx)
        last = m.forward_native(ids[20:], ctx)["logits"].cpu().numpy()
    r_inc = NT.rel(last[-1], ref[-1])
    gates.append({"input": "incremental_vs_prefill_last", "rel": r_inc})
    log(f"[dml gate incremental] rel={r_inc:.2e}")
    ids16 = z["t16_ids"].tolist()
    ctx = m.new_ctx(1, [NT.TorchLibrary(8)])
    with torch.enable_grad():
        out = m.forward_native(ids16[:-1], ctx, targets=ids16[1:])
        loss = out["nll"].mean()
    loss.backward()
    n_grad = sum(1 for _, _, p in m._pnames if p.grad is not None and float(p.grad.abs().sum()) > 0)
    grad_ok = n_grad == len(m._pnames)
    m.zero_grad(set_to_none=True)
    res = {"device": "dml", "weight_src": "int8", "gates": gates,
           "max_rel": max(g["rel"] for g in gates), "threshold": 1e-3,
           "pass": all(g["rel"] <= 1e-3 for g in gates),
           "backward_reaches_all_writable": grad_ok,
           "writable_tensors_with_grad": n_grad, "writable_tensors": len(m._pnames),
           "frozen_dev_gib": round(_FROZEN_BYTES / 2**30, 3),
           "expert_dev_gib": round(_EXPERT_DEV_BYTES / 2**30, 3),
           "private_gib_workset_gib": NT.private_gib(),
           "seconds": round(time.time() - t0, 1)}
    log("[dml gate] pass:", res["pass"], "backward:", grad_ok,
        "frozen_dev_gib:", res["frozen_dev_gib"])
    del m; gc.collect()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="s2e4_r8")
    ap.add_argument("--skip-gate", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if not args.skip_gate:
        g = gate_dml()
        if not g["pass"] or not g["backward_reaches_all_writable"]:
            log("DML gate FAILED — 不续跑，如实报告")
            out = ROOT / "reverse_35b" / "native_gpu_gate.json"
            json.dump(g, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            return
        # 门证据并入 retention json（溯源）
        try:
            prev = json.load(open(RET_OUT, encoding="utf-8"))
        except Exception:
            prev = {}
        prev["gpu_gate"] = g
        json.dump(prev, open(RET_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    cfgs = [c for c in NT.RET_CONFIGS if c[0] in args.configs.split(",")]
    assert cfgs, f"未知档: {args.configs}"
    log(f"[dml ret] configs={[c[0] for c in cfgs]} 续跑（臂内检查点复用）")
    res = NT.stage_retention(configs=cfgs)
    # 设备账本
    res["device_ledger"] = {
        "main": "DML (torch_directml privateuseone:0)",
        "frozen_dense_dev_gib": round(_FROZEN_BYTES / 2**30, 3),
        "expert_dev_lru_gib": round(_EXPERT_DEV_BYTES / 2**30, 3),
        "expert_dev_lru_max_keys": _EXPERT_DEV_MAX,
        "cpu_forced_ops": ["moe路由topk/argsort/unique(host numpy,离散无梯度)",
                           "index_add前向(DML不支持,自动CPU fallback,每层≤T*8行,已验rel=0)",
                           "PLE n-gram整数哈希查表(host)", "rope f64表计算(host,一次缓存)",
                           "softmax单独反向bug⇒_RouteW手写反向(值在DML,one-hot构造host)"],
        "cpu_threads": 2, "priority": "below_normal", "affinity": "0x3",
        "dml_fix_used": ["sigmoid", "softplus", "gather_last"],
        "gate": "gpu_gate (rel<=1e-3 vs int8参照, 反传全可写)",
    }
    res["private_gib_workset_gib"] = NT.private_gib()
    res["seconds"] = round(time.time() - t0, 1)
    NT.R["feedback_retention"] = res
    NT.R["done_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    NT.save()
    log("DONE ->", RET_OUT, f"({res['seconds']}s)")


if __name__ == "__main__":
    main()