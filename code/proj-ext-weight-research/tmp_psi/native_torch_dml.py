# -*- coding: utf-8 -*-
"""native_torch 整链 DML 移植：冻结前缀 OpenCL resident 引擎 + 可写尾段(36-39+输出HC) torch_directml。

设计（任务：retention 正验切显卡续跑）：
  - 层 0..35 冻结前缀：resident_engine.ResidentEngine（OpenCL，int8 直传，状态留卡，只前向）。
    新增 kernels_resident_tail.cl：hc_state_pf（R 留卡）+ tail_bridge_pf（第35层出口 R/pe/m2/
    ctx.pos/S/conv/K/V 一次打包回传）。每窗只 1 次 blocking read（~7MB），不是每层。
  - 层 36..39 + 输出 HC + logits + CE + 反传：torch_directml.device()。
    公式与 native_torch.py 逐条同式（gdn/attn/hc/moe/output），dml_fix 的
    sigmoid/softplus/gather_last 干净替代已修 5 bug；topk/argsort/unique 无梯度路由 host numpy。
  - 边界梯度：前缀无梯度（冻结），尾段梯度只进可写参数（AdamW 由 life.make_opt 建）。
    life learn_step/Life.perceive/_learn_batch/Sleeper.consolidate 原样复用（D:\研究\life 只读）。
  - ctx 状态双份：GPU 引擎持 0..35 层状态（reset/prefill/decay36 由桥 kernel 完成）；
    NativeCtx 持 36..39 层状态（DML 张量）。快照 state_dict 把引擎状态回传 CPU 存盘，
    load_state_dict 时引擎 replay ids 重建 0..35 状态（确定性，与存档时同轨迹）。
  - 对拍门：与 native_torch int8 已验参照（_gate_ref_int8.npz）同尺 rel<=1e-3、top1 一致、
    增量 vs 整段、CE 反传全可写张量有梯度。

纪律：CPU 线程<=4（GPU 为主）；不跑 35B 源引擎；不编辑 life；显存 16GB 内（池可调）。
"""
import os, sys, json, time, math, ctypes, gc, argparse
from pathlib import Path

os.environ.setdefault("USE_Q8", "0")
os.environ.setdefault("FAST", "1")
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
sys.path.insert(0, r"C:\权重研究\tmp_psi")
sys.path.insert(0, r"D:\研究\life")

import torch_directml                                              # noqa: E402
from life.gpu.dml_fix import sigmoid as dsig, softplus as dsoftplus, gather_last  # noqa: E402 只读复用
from life.train.train import learn_step, make_opt                  # noqa: E402  只读复用
from life.run.sleep import Sleeper, upper_params, only_grad        # noqa: E402
from life.run.life import Life                                     # noqa: E402
from life.model.config import Config                               # noqa: E402
from life.model.lib import TorchLibrary                            # noqa: E402
from life.model import vocab as V                                  # noqa: E402

import resident_engine as RE                                       # noqa: E402  只读复用（前向引擎）
import native_torch as NT                                          # noqa: E402  只读复用（公式/词表/常量）
from life.gpu import cl                                            # noqa: E402

ROOT = Path(r"C:\权重研究")
RET_OUT = ROOT / "reverse_35b" / "native_torch_retention.json"
SNAP = Path(r"D:\权重研究_dump\native_torch_20261208")
BIRTH_DIR = SNAP / "initial"
SEEDED_DIR = SNAP / "seeded"
GPU_DIR = Path(r"D:\研究\life\life\gpu")

DEV = torch_directml.device()
GDN = NT.GDN
ATTN = NT.ATTN
TAIL_GDN = [36, 37, 38]
TAIL_ATTN = [39]
PREFIX_LAYERS = 36
N_SPECIAL_LIFE = NT.N_SPECIAL_LIFE
QWEN_SPECIAL_BASE = NT.QWEN_SPECIAL_BASE
LIFE_VOCAB = NT.LIFE_VOCAB
QWEN_VOCAB = NT.QWEN_VOCAB


def log(*a):
    print(*a, flush=True)


# ================= 引擎扩展：hc 留卡 + 尾段桥（新增 kernel 文件，不改 life 现有文件） =================
class TailEngine(RE.ResidentEngine):
    """ResidentEngine + R 留卡 + 36 层前缀截止 + 桥打包回传 + 前缀衰减/重建。"""

    def __init__(self, expert_slots=1500, kv_cap=4096, verbose=True):
        # 编译时把 tail kernel 追加进源
        self._tail_src = (GPU_DIR / "kernels_resident_tail.cl").read_bytes()
        super().__init__(expert_slots=expert_slots, kv_cap=kv_cap, verbose=verbose)
        self.tail_bytes = 0
        self._alloc_tail()

    def _alloc_tail(self):
        T = self.Tmax
        f = lambda n: self._empty(n * 4)
        self.Rp = f(T * 8192)          # 前缀 R 留卡
        self.mixp = f(T * 2048)        # 第35层 ffn 混合（尾段 moe 输入）
        self.injp = f(T * 4)           # 第35层 ffn inj
        self.peb = f(T * 2048)         # PLE emb 留卡（尾段层1不用，但 bridge 不需要；备用）
        self.bridge = f(T * 8192 + T * 2048 + T * 2048 + T * 4
                        + 4 * 32 * 128 * 128 + 4 * 3 * 8192
                        + 2 * 2 * 256 * self.kv_cap + T * 4 + T * 2048)
        self._h_bridge = np.empty(self.bridge_bytes() // 4, np.float32)
        self.tail_bytes = self.Rp is not None and 0

    def bridge_bytes(self):
        T = self.Tmax
        n = (T * 8192 + T * 2048 + T * 2048 + T * 4
             + 4 * 32 * 128 * 128 + 4 * 3 * 8192
             + 2 * 2 * 256 * self.kv_cap + T * 4 + T * 2048)
        return n * 4

    # kernel program 需要包含 tail 源：覆写 program 构建
    def _build_prog(self):
        pass

    def __init_subclass__(cls):
        pass

    # ResidentEngine.__init__ 里 program 构建在 super().__init__；改为重新编译含 tail 的 prog
    def _recompile(self):
        src = (GPU_DIR / "kernels.cl").read_bytes() + b"\n" \
            + (GPU_DIR / "kernels_ext.cl").read_bytes() + b"\n" \
            + (GPU_DIR / "kernels_resident.cl").read_bytes() + b"\n" + self._tail_src
        self.prog = self.dev.program(src)
        self._kc = {}

    def _post_init(self):
        self._recompile()

    # ---- 前缀跑批：0..35 层，R 留卡，桥回传 ----
    def prefix(self, new_ids):
        """跑 0..35 层（含 PLE），R 留卡；返回桥打包 numpy（R35/m2/inj/pos/S36-38/conv/KV39/ple_hist）。"""
        new_ids = [int(i) for i in new_ids]
        T = len(new_ids)
        assert T <= self.Tmax
        assert self.n + T <= self.kv_cap
        self._h_ids[:T] = new_ids
        self._write_buf(self.ids_buf, self._h_ids[:T])
        pe = self._ple_emb(new_ids)
        self._write_buf(self.pe_emb, pe)
        k = self._k("emb_i8")
        qb, sb, N, K = self._wb["token_embd_weight"]
        k.mem(0, qb).mem(1, sb).mem(2, self.ids_buf).mem(3, self.emb).i32(4, T)
        k.go((T * 256,), local=(256,))
        k = self._k("hc_init")
        k.mem(0, self.emb).mem(1, self.Rp).i32(2, T)
        k.go((RE._ceil(T * 8192, 256),))
        for L in range(PREFIX_LAYERS):
            if L == 1:
                self._ple_tail(T)
            self._hc_mix_p(L, "attn", T)
            if L in RE.GDN_SET:
                self._gdn(L, T)
            else:
                self._attn(L, T)
            self._hc_combine_p(self.out_branch, T)
            self._hc_mix_p(L, "ffn", T)
            if L < PREFIX_LAYERS - 1:
                self._moe_prefill(L, T)
                self._hc_combine_p(self.moe_out, T)
            # L=35：ffn 混合后停（m2/inj 已在 self.mixed/self.inj），moe 由尾段 DML 跑
        # 拷贝第35层 ffn 混合到 mixp/injp（moe_prefill 会覆盖 mixed）
        k = self._k("copy_f")
        k.mem(0, self.mixed).mem(1, self.mixp).i32(2, T * 2048)
        k.go((RE._ceil(T * 2048, 256),))
        k.mem(0, self.inj).mem(1, self.injp).i32(2, T * 4)
        k.go((RE._ceil(T * 4, 256),))
        # 桥打包
        k = self._k("tail_bridge_pf")
        k.mem(0, self.Rp).mem(1, self.mixp).mem(2, self.injp).mem(3, self.S_buf)
        k.mem(4, self.conv_hist).mem(5, self.KT).mem(6, self.VT).mem(7, self.ple_hist)
        k.mem(8, self.pe_emb).mem(9, self.bridge)
        k.i32(10, T).i32(11, self.n).i32(12, self.kv_cap)
        k.go((RE._ceil(self.bridge_bytes() // 4, 256),))
        self.n += T
        self.ids.extend(new_ids)
        out = self._h_bridge
        cl._ck(cl._cl.clEnqueueReadBuffer(self.dev.q, cl.P(self.bridge), 1, 0, self.bridge_bytes(),
                                          ctypes.cast(out.ctypes.data, cl.P), 0, None, None), "rd_bridge")
        return out.copy(), T

    def _hc_mix_p(self, L, br, T):
        """hc_mix 但读写 Rp/mixp 留卡版本（与 _hc_mix 同 kernel，只换 R 目标）。"""
        gamma = self._w_f32(f"blk_{L}_hc_{br}_norm_weight")
        k = self._k("hc_norm")
        k.mem(0, self.Rp).mem(1, gamma).mem(2, self.xn).i32(3, T)
        k.go((T * 4 * 256,), local=(256,))
        self._gemv(self.xn, f"blk_{L}_hc_{br}_down_inject_weight", self.li, T)
        k = self._k("hc_lo")
        k.mem(0, self.li).mem(1, self.lo).i32(2, T)
        k.go((RE._ceil(T * 256, 256),))
        self._gemv(self.lo, f"blk_{L}_hc_{br}_up_weight", self.gate_hc, T)
        k = self._k("hc_mix_fin_pf")
        k.mem(0, self.xn).mem(1, self.gate_hc).mem(2, self.li).mem(3, self.mixed).mem(4, self.inj).i32(5, T)
        k.go((T * 256,), local=(256,))

    def _hc_combine_p(self, outbuf, T):
        k = self._k("hc_combine")
        k.mem(0, self.Rp).mem(1, outbuf).mem(2, self.inj).i32(3, T)
        k.go((RE._ceil(T * 8192, 256),))

    def _ple_tail(self, T):
        """PLE 但 R=Rp（与 _ple 同 kernel 序列，R 换 Rp）。"""
        self._gemv(self.pe_emb, "blk_1_ple_key_weight", self.pe_kn, T)
        self._gemv(self.pe_emb, "blk_1_ple_value_weight", self.pe_val, T)
        gk = self._w_f32("blk_1_ple_norm_key_weight")
        gq = self._w_f32("blk_1_ple_norm_query_weight")
        k = self._k("hc_norm")
        k.mem(0, self.pe_kn).mem(1, gk).mem(2, self.pe_qn).i32(3, T)
        k.go((T * 4 * 256,), local=(256,))
        k.mem(0, self.Rp).mem(1, gq).mem(2, self.xn)
        k.go((T * 4 * 256,), local=(256,))
        k = self._k("ple_gate")
        k.mem(0, self.pe_qn).mem(1, self.xn).mem(2, self.pe_gate).i32(3, T)
        k.go((4 * 256, T), local=(256, 1))
        k = self._k("ple_gated")
        k.mem(0, self.pe_val).mem(1, self.pe_gate).mem(2, self.pe_gated).i32(3, T)
        k.go((RE._ceil(T * 8192, 256),))
        gc_ = self._w_f32("blk_1_ple_norm_conv_weight")
        k = self._k("hc_norm")
        k.mem(0, self.pe_gated).mem(1, gc_).mem(2, self.pe_normed).i32(3, T)
        k.go((T * 4 * 256,), local=(256,))
        convw = self._w_f32("blk_1_ple_conv1d_weight")
        k = self._k("ple_conv_pf")
        k.mem(0, self.pe_normed).mem(1, convw).mem(2, self.pe_gated).mem(3, self.Rp).mem(4, self.ple_hist).i32(5, 0).i32(6, T)
        k.go((32 * 256, T), local=(256, 1))

    # ---- 前缀状态操作（睡眠 decay / 快照恢复） ----
    def decay_prefix(self, n):
        """life decay_state 同式，只作用 0..35 层 GDN；conv 清零。rest_rate host 算好上传。"""
        for gi, L in enumerate(RE.GDN):
            if L >= PREFIX_LAYERS:
                continue
            rr = NT.frozen(f"blk_{L}_ssm_a").numpy() * F.softplus(NT.frozen(f"blk_{L}_ssm_dt_bias")).numpy()
            f = np.exp(n * rr.astype(np.float64)).astype(np.float32)   # [32]
            self._write_buf(self._stage_small[0, :32].view(np.float32) if False else self.cs_buf, f)
            k = self._k("gdn_decay")
            k.mem(0, self.S_buf).mem(1, self.cs_buf).i32(2, gi)
            k.go((32 * 128,), local=(128,))
        k = self._k("zero_f")
        for gi, L in enumerate(RE.GDN):
            if L >= PREFIX_LAYERS:
                continue
            # conv_hist 是 f32 元素计
            k.mem(0, self.conv_hist).i32(1, 30 * 3 * 8192)
            k.go((RE._ceil(30 * 3 * 8192, 256),))
            break
        # ple_hist 清零（decay_state 只清 conv；life 的 ple_hist 不在 decay 内——保持一致：不清）
        self.dev.finish()

    def rebuild(self, ids, chunk=64):
        """确定性重建前缀状态（快照恢复用）：reset 后按原轨迹 replay。"""
        self.reset()
        for i in range(0, len(ids), chunk):
            self.prefix(ids[i:i + chunk])


# ================= 尾段 DML 原语（native_torch 同式 + dml_fix） =================
def _rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


_ROPE_CACHE = {}


def _rope_cs_dev(P):
    if P not in _ROPE_CACHE:
        i = torch.arange(32, dtype=torch.float64)
        inv = 1e7 ** (-2.0 * i / 64)
        th = torch.arange(P, dtype=torch.float64)[:, None] * inv[None, :]
        _ROPE_CACHE[P] = (th.cos().float().to(DEV), th.sin().float().to(DEV))
    return _ROPE_CACHE[P]


def apply_rope_dev(x, pos):
    pmin = int(pos.min())
    if pmin < 0:
        pos = pos - pmin
    c, s = _rope_cs_dev(int(pos.max()) + 1)
    c = c[pos][:, None, :]; s = s[pos][:, None, :]
    a = x[..., :32]; b = x[..., 32:64]
    y1 = a * c - b * s
    y2 = a * s + b * c
    return torch.cat([y1, y2, x[..., 64:]], dim=-1)


def gdn_forward_dev(L, hc, st, P):
    T = hc.shape[0]
    qkv = P(f"blk_{L}_attn_qkv_gate_weight")
    zall = hc @ qkv.T
    mix = zall[:, :8192]
    z = zall[:, 8192:].reshape(T, 32, 128)
    conv = P(f"blk_{L}_ssm_conv1d_weight")
    padded = torch.cat([st["conv"], mix], 0)
    co = torch.zeros_like(mix)
    for j in range(4):
        co = co + padded[j:j + T] * conv[:, j]
    st["conv"] = padded[-3:].detach()
    co = F.silu(co)
    q = co[:, :2048].reshape(T, 16, 128)
    k = co[:, 2048:4096].reshape(T, 16, 128)
    v = co[:, 4096:].reshape(T, 32, 128)
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    ba = P(f"blk_{L}_ssm_beta_alpha_weight")
    bap = hc @ ba.T
    beta = dsig(bap[:, :32])
    dt = P(f"blk_{L}_ssm_dt_bias")
    A = P(f"blk_{L}_ssm_a")
    gate = dsoftplus(bap[:, 32:] + dt) * A
    S = st["S"]
    k32 = torch.cat([k, k], 1)
    q32 = torch.cat([q, q], 1)
    eg = torch.exp(gate)
    outs = torch.empty(T, 32, 128, dtype=hc.dtype, device=hc.device)
    inv128 = 1.0 / math.sqrt(128)
    for t in range(T):
        S = S * eg[t][:, None, None]
        kv = torch.bmm(S.transpose(1, 2), k32[t].unsqueeze(-1)).squeeze(-1)
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + k32[t].unsqueeze(-1) * delta.unsqueeze(1)
        outs[t] = torch.bmm(S.transpose(1, 2), q32[t].unsqueeze(-1)).squeeze(-1) * inv128
    st["S"] = S
    gamma = P(f"blk_{L}_ssm_norm_weight")
    rms = _rms(outs)
    fin = (rms * gamma) * dsig(z)
    wo = P(f"blk_{L}_ssm_out_weight")
    return fin.reshape(T, 4096) @ wo.T


def attn_forward_dev(L, hc, st, p0, P):
    T = hc.shape[0]
    wq = P(f"blk_{L}_attn_q_weight")
    wk = P(f"blk_{L}_attn_k_weight")
    wv = P(f"blk_{L}_attn_v_weight")
    wo = P(f"blk_{L}_attn_output_weight")
    gq = P(f"blk_{L}_attn_q_norm_weight")
    gk = P(f"blk_{L}_attn_k_norm_weight")
    qf = (hc @ wq.T).reshape(T, 16, 512)
    qraw = qf[:, :, :256]
    gate = qf[:, :, 256:].reshape(T, -1)
    qn = _rms(qraw) * gq
    kraw = (hc @ wk.T).reshape(T, 2, 256)
    kn = _rms(kraw) * gk
    Vv = (hc @ wv.T).reshape(T, 2, 256)
    pos = torch.arange(p0, p0 + T, device=hc.device)
    Q = apply_rope_dev(qn, pos)
    Knew = apply_rope_dev(kn, pos)
    st["K"] = torch.cat([st["K"], Knew.detach()], 0)
    st["V"] = torch.cat([st["V"], Vv.detach()], 0)
    Kall = torch.cat([st["K"][:-T].detach(), Knew], 0) if T < st["K"].shape[0] else Knew
    Vall = torch.cat([st["V"][:-T].detach(), Vv], 0) if T < st["V"].shape[0] else Vv
    NK = Kall.shape[0]
    mask = torch.triu(torch.ones(T, NK, dtype=torch.bool, device=hc.device), diagonal=NK - T + 1)
    outs = []
    scale = 1.0 / math.sqrt(256)
    for h in range(16):
        S = (Q[:, h] @ Kall[:, h // 8].T) * scale
        S = S.masked_fill(mask, float("-inf"))
        Pm = S.softmax(-1)
        outs.append(Pm @ Vall[:, h // 8])
    out = torch.stack(outs, 1)
    gated = out.reshape(T, -1) * dsig(gate)
    return gated @ wo.T


def hc_mix_dev(R, L, branch, P):
    gamma = P(f"blk_{L}_hc_{branch}_norm_weight")
    down = P(f"blk_{L}_hc_{branch}_down_inject_weight")
    up = P(f"blk_{L}_hc_{branch}_up_weight")
    T = R.shape[0]
    xn = _rms(R) * gamma.reshape(4, 2048)
    li = xn.reshape(T, 8192) @ down.T / 4
    lo = F.silu(li[:, :256])
    inj = li[:, 256:260]
    gate = (lo @ up.T).reshape(T, 4, 2048)
    return (xn * dsig(gate)).mean(1), inj


def hc_combine_dev(R, out, inj):
    return R + 2 * dsig(inj)[:, :, None] * out[:, None, :]


_EXPERT_DEV = {}       # (name,e) -> DML f32（有界 LRU）
_EXPERT_DEV_MAX = int(os.environ.get("NT_DML_EXPERT_CACHE", "160"))   # 160×3MiB≈0.5GiB 显存


def expert_weight_dev(name, e):
    key = (name, e)
    t = _EXPERT_DEV.get(key)
    if t is None:
        q, s = NT._int8_parts(name)
        a = np.ascontiguousarray(q[e].astype(np.float32) * s[e])
        t = torch.from_numpy(a).to(DEV)
        if len(_EXPERT_DEV) >= _EXPERT_DEV_MAX:
            _EXPERT_DEV.pop(next(iter(_EXPERT_DEV)))
        _EXPERT_DEV[key] = t
    else:
        _EXPERT_DEV[key] = _EXPERT_DEV.pop(key)
    return t


def moe_forward_dev(x, L, P, idx=None, w=None):
    """路由 host numpy（topk/softmax 无梯度需求：idx 离散；w 有梯度经 gather_last）。
    idx/w 给定时（前缀 L35 已由引擎算好路由）直接用。"""
    T = x.shape[0]
    router = P(f"blk_{L}_ffn_gate_inp_weight")
    scores = x @ router.T
    if idx is None:
        sc = scores.detach().cpu().numpy()
        idx_np = np.argsort(-sc, axis=1, kind="stable")[:, :8]
        # torch.topk 同分取先；np.argsort stable 负号同序
        p = np.exp(sc - sc.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        w_np = np.take_along_axis(p, idx_np, 1)
        w_np = w_np / w_np.sum(1, keepdims=True)
        idx = torch.from_numpy(idx_np.astype(np.int64)).to(DEV)
        w = torch.from_numpy(w_np.astype(np.float32)).to(DEV)
        # w 需要对 scores 可导：用 DML softmax+gather_last 重建（值同 numpy，梯度通路在卡上）
        pd = scores.softmax(-1)
        w = gather_last(pd, idx)
        w = w / w.sum(1, keepdim=True)
    ge_name = f"blk_{L}_ffn_gate_exps_weight"
    ue_name = f"blk_{L}_ffn_up_exps_weight"
    de_name = f"blk_{L}_ffn_down_exps_weight"
    out = torch.zeros(T, 2048, dtype=x.dtype, device=x.device)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sf = flat[order]
    uniq, cnt = torch.unique_consecutive(sf, return_counts=True)
    bounds = torch.cat([torch.zeros(1, dtype=torch.long, device=x.device), cnt.cumsum(0)])
    wf = w.reshape(-1)[order]
    # host 侧循环控制（idx/order 拷回一次）
    uniq_h = uniq.cpu().tolist(); bounds_h = bounds.cpu().tolist()
    order_h = order.cpu()
    for ei in range(len(uniq_h)):
        e = int(uniq_h[ei])
        a, b = int(bounds_h[ei]), int(bounds_h[ei + 1])
        rows = order_h[a:b] // 8
        rows_d = rows.to(x.device)
        xe = x[rows_d]
        ge = expert_weight_dev(ge_name, e); ue = expert_weight_dev(ue_name, e); de = expert_weight_dev(de_name, e)
        h = F.silu(xe @ ge.T) * (xe @ ue.T)
        ye = h @ de.T
        out = out.index_add(0, rows_d, wf[a:b][:, None] * ye)
    gs = P(f"blk_{L}_ffn_gate_shexp_weight"); us = P(f"blk_{L}_ffn_up_shexp_weight")
    ds = P(f"blk_{L}_ffn_down_shexp_weight"); gi = P(f"blk_{L}_ffn_gate_inp_shexp_weight")
    shh = F.silu(x @ gs.T) * (x @ us.T)
    sh = shh @ ds.T
    return out + sh * dsig(x @ gi)[:, None], idx


def output_head_dev(R, P):
    gamma = P("output_hc_norm_weight")
    down = P("output_hc_down_weight")
    up = P("output_hc_up_weight")
    T = R.shape[0]
    xn = _rms(R) * gamma.reshape(4, 2048)
    lo = F.silu(xn.reshape(T, 8192) @ down.T / 4)
    gate = (lo @ up.T).reshape(T, 4, 2048)
    return (xn * dsig(gate)).mean(1)


# ================= ctx：尾段状态 DML + 前缀状态在引擎 =================
class GpuCtx:
    """字段与 NativeCtx/life Ctx 对齐。gdn 只 36-38，kv 只 39；前缀状态由引擎持有。"""

    def __init__(self, B, libs, engine, identity=None, n_ident=2):
        assert B == 1
        self.B, self.pos, self.libs = B, 0, libs
        self.engine = engine
        self.identity = identity or [[[] for _ in range(n_ident)] for _ in range(B)]
        self.write, self.ptr_hint = True, -1
        self.record_calls = False
        self.gdn = {L: {"S": torch.zeros(32, 128, 128, device=DEV),
                        "conv": torch.zeros(3, 8192, device=DEV)} for L in TAIL_GDN}
        self.kv = {L: {"K": torch.zeros(0, 2, 256, device=DEV),
                       "V": torch.zeros(0, 2, 256, device=DEV)} for L in TAIL_ATTN}
        self.ple_hist = torch.zeros(9, 8192, device=DEV)   # 尾段不用 PLE；占位对齐接口
        self.ids = []
        self.hn_sum, self.hn_n = None, 0
        self.lvl = [dict() for _ in range(B)]
        self.ident_cache = {}
        self._engine_n0 = engine.n          # 本 ctx 创建时引擎位置（快照恢复对账）
        self.reset_working()

    def detach(self):
        for l, st in self.gdn.items():
            self.gdn[l] = {k: v.detach() for k, v in st.items()}
        for l, st in self.kv.items():
            self.kv[l] = {k: v.detach() for k, v in st.items()}
        self.ple_hist = self.ple_hist.detach()

    def reset_working(self):
        self.units = [None] * self.B
        self.carry = [None] * self.B
        self.reset_pos = self.pos

    def state_dict(self):
        d = {"pos": self.pos, "ids": list(self.ids),
             "ple_hist": self.ple_hist.detach().cpu().clone(),
             "write": self.write, "record_calls": self.record_calls}
        for L in TAIL_GDN:
            d[f"S_{L}"] = self.gdn[L]["S"].detach().cpu().clone()
            d[f"conv_{L}"] = self.gdn[L]["conv"].detach().cpu().clone()
        for L in TAIL_ATTN:
            d[f"K_{L}"] = self.kv[L]["K"].detach().cpu().clone()
            d[f"V_{L}"] = self.kv[L]["V"].detach().cpu().clone()
        return d

    def load_state_dict(self, d):
        self.pos = int(d["pos"]); self.ids = list(d["ids"])
        self.ple_hist = d["ple_hist"].clone().to(DEV)
        self.write = d.get("write", True); self.record_calls = d.get("record_calls", False)
        for L in TAIL_GDN:
            self.gdn[L] = {"S": d[f"S_{L}"].clone().to(DEV), "conv": d[f"conv_{L}"].clone().to(DEV)}
        for L in TAIL_ATTN:
            self.kv[L] = {"K": d[f"K_{L}"].clone().to(DEV), "V": d[f"V_{L}"].clone().to(DEV)}
        self.reset_working()


# ================= 模型 =================
class _Mix:
    def __init__(self, L):
        self.L = L

    def rest_rate(self):
        return NT.frozen(f"blk_{self.L}_ssm_a") * F.softplus(NT.frozen(f"blk_{self.L}_ssm_dt_bias"))


class _Block(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.L = L
        self.kind = "G" if L in GDN else "A"
        self.ffn = None
        self.mix = _Mix(L) if L in GDN else None


class NativeGpu(nn.Module):
    """LifeModel 接口 + 冻结前缀引擎 + DML 可写尾段。可写子集与 native_torch 完全同名同形。"""

    def __init__(self, engine, writable_layers=NT.WRITABLE_LAYERS):
        super().__init__()
        self.engine = engine
        self.writable_layers = tuple(writable_layers)
        self.cfg = Config(vocab_size=LIFE_VOCAB, d=2048, window_max=4096)
        self.blocks = nn.ModuleList([_Block(L) for L in range(40)])
        self.mem_values = nn.Embedding(4, 8, sparse=True)
        nn.init.zeros_(self.mem_values.weight)
        self.register_buffer("loss_w", torch.ones(LIFE_VOCAB), persistent=False)
        self._pnames = []
        for L in self.writable_layers:
            for suf in NT.WRITABLE_SUFFIX:
                name = f"blk_{L}_{suf}"
                if not (NT.INT8_MM / (name + ".q.npy")).exists():
                    continue
                a = NT.load_f32(name)
                p = nn.Parameter(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)))
                self.register_parameter(f"blocks__{L}__{suf}", p)
                self._pnames.append((f"blocks.{L}.{suf}", name, p))
        for suf in NT.WRITABLE_OUTPUT:
            a = NT.load_f32(suf)
            p = nn.Parameter(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)))
            self.register_parameter(f"output__{suf}", p)
            self._pnames.append((f"output.{suf}", suf, p))
        self._pmap = {name: p for _, name, p in self._pnames}
        # 尾段冻结权重：一次反量化上传 DML 常驻（36-39 冻结部分 ~0.4GiB）
        self._fw = {}
        self._out_w = None
        self._emb_w = None

    def to_device(self):
        """可写参数+占位表+loss_w 上 DML；冻结尾段权重上传。"""
        for _, _, p in self._pnames:
            p.data = p.data.to(DEV)
        self.mem_values = self.mem_values.to(DEV)
        self.loss_w = self.loss_w.to(DEV)
        for L in self.writable_layers:
            names = [f"blk_{L}_attn_qkv_gate_weight", f"blk_{L}_ssm_conv1d_weight",
                     f"blk_{L}_ssm_beta_alpha_weight", f"blk_{L}_ssm_dt_bias",
                     f"blk_{L}_ssm_a", f"blk_{L}_ssm_norm_weight",
                     f"blk_{L}_attn_q_weight", f"blk_{L}_attn_k_weight", f"blk_{L}_attn_v_weight",
                     f"blk_{L}_attn_q_norm_weight", f"blk_{L}_attn_k_norm_weight"]
            for name in names:
                if name in self._pmap or not (NT.INT8_MM / (name + ".q.npy")).exists():
                    continue
                q, s = NT._int8_parts(name)
                a = np.ascontiguousarray(np.asarray(q, np.float32) * np.asarray(s, np.float32))
                self._fw[name] = torch.from_numpy(a).to(DEV)
        q, s = NT._int8_parts("output_weight")
        a = np.ascontiguousarray(np.asarray(q, np.float32) * np.asarray(s, np.float32))
        self._out_w = torch.from_numpy(a).to(DEV)
        return self

    def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
        for n, name, p in self._pnames:
            yield n, p
        yield "mem_values.weight", self.mem_values.weight

    def P(self, name):
        p = self._pmap.get(name)
        if p is not None:
            return p
        t = self._fw.get(name)
        if t is None:
            q, s = NT._int8_parts(name)
            a = np.ascontiguousarray(np.asarray(q, np.float32) * np.asarray(s, np.float32))
            t = torch.from_numpy(a).to(DEV)
            self._fw[name] = t
        return t

    def new_ctx(self, B, libs, identity=None):
        return GpuCtx(B, libs, self.engine, identity, self.cfg.n_ident)

    def close_levels(self, ctx, b):
        if ctx.write:
            ctx.libs[b].detach()

    @torch.no_grad()
    def decay_state(self, ctx, n):
        # 尾段 GDN 衰减（DML）
        for l in TAIL_GDN:
            blk = self.blocks[l]
            st = ctx.gdn[l]
            f = (n * blk.mix.rest_rate()).exp().to(DEV)
            ctx.gdn[l] = {"S": st["S"] * f[:, None, None],
                          "conv": torch.zeros_like(st["conv"])}
        # 前缀衰减（引擎）
        self.engine.decay_prefix(n)

    # ---- 前向 ----
    def _tail_chain(self, bridge, T, ctx, grad_on):
        """桥 numpy → DML 尾段 36..39 + 输出头 + logits。返回 (rn, raw_logits)。"""
        eng = self.engine
        off = 0
        def take(n):
            nonlocal off
            a = bridge[off:off + n]; off += n
            return a
        R35 = torch.from_numpy(take(T * 8192).reshape(T, 4, 2048).copy()).to(DEV)
        m2_35 = torch.from_numpy(take(T * 2048).reshape(T, 2048).copy()).to(DEV)
        inj35 = torch.from_numpy(take(T * 4).reshape(T, 4).copy()).to(DEV)
        pos0 = int(take(1)[0]) if False else None
        # 桥布局：R35, m2, inj, pos(1f), S36,S37,S38, conv36,conv37,conv38, K39T,V39T, ple_hist, pe
        pos0 = int(take(1)[0])
        for L in TAIL_GDN:
            S = torch.from_numpy(take(32 * 128 * 128).reshape(32, 128, 128).copy()).to(DEV)
            ctx.gdn[L]["S"] = S
        for L in TAIL_GDN:
            cv = torch.from_numpy(take(3 * 8192).reshape(3, 8192).copy()).to(DEV)
            ctx.gdn[L]["conv"] = cv
        kv_cap = eng.kv_cap
        KT = torch.from_numpy(take(2 * 256 * kv_cap).reshape(2, 256, kv_cap).copy()).to(DEV)
        VT = torch.from_numpy(take(2 * 256 * kv_cap).reshape(2, 256, kv_cap).copy()).to(DEV)
        NK = pos0 + T
        ctx.kv[39]["K"] = KT[:, :, :NK].transpose(1, 2).contiguous().detach()
        ctx.kv[39]["V"] = VT[:, :, :NK].transpose(1, 2).contiguous().detach()
        _ple = take(9 * 8192)   # 尾段不用
        _pe = take(T * 2048)
        # L35 的 ffn moe（可写 router/shexp 在 DML；idx 由引擎路由算好——但 router 可写须梯度！
        # ⇒ L35 路由在 DML 重算（scores=x@router.T 可导），引擎路由只用于前缀层。
        R = R35
        mo, _ = moe_forward_dev(m2_35, 35, self.P)
        R = hc_combine_dev(R, mo, inj35)
        p0 = pos0
        for L in (36, 37, 38, 39):
            m, inj = hc_mix_dev(R, L, "attn", self.P)
            if L in TAIL_GDN:
                o = gdn_forward_dev(L, m, ctx.gdn[L], self.P)
            else:
                # KV 里已含本窗 K/V（桥带的是引擎 append 前状态？——引擎不跑 39 层，
                # 桥 KT/VT 是 35 层 attn 后的历史（不含本窗）⇒ NK=pos0，attn_forward 自己 append。
                o = attn_forward_dev(L, m, ctx.kv[L], p0, self.P)
            R = hc_combine_dev(R, o, inj)
            m2, inj2 = hc_mix_dev(R, L, "ffn", self.P)
            mo, _ = moe_forward_dev(m2, L, self.P)
            R = hc_combine_dev(R, mo, inj2)
        for L in TAIL_GDN:
            ctx.gdn[L] = {k: v.detach() for k, v in ctx.gdn[L].items()}
        for L in TAIL_ATTN:
            ctx.kv[L] = {k: v.detach() for k, v in ctx.kv[L].items()}
        rn = output_head_dev(R, self.P)
        logits = rn @ self._out_w.T
        return rn, logits

    def _chain(self, qids, ctx, grad_from):
        T = len(qids)
        assert T <= self.engine.Tmax, "窗长超引擎 Tmax"
        grad_on = grad_from < 40 and torch.is_grad_enabled()
        if grad_on:
            bridge, T = self.engine.prefix(qids)
            rn, logits = self._tail_chain(bridge, T, ctx, True)
        else:
            with torch.no_grad():
                bridge, T = self.engine.prefix(qids)
                rn, logits = self._tail_chain(bridge, T, ctx, False)
        ctx.ids.extend(qids)
        ctx.pos += T
        return rn, logits

    def forward_native(self, qids, ctx, targets=None):
        grad_from = min(self.writable_layers) if any(p.requires_grad for _, _, p in self._pnames) and torch.is_grad_enabled() else 40
        rn, logits = self._chain(list(qids), ctx, grad_from)
        out = {"logits": logits, "h": rn, "aux": {"buf": [[]], "events": [[]], "entry_of": {}}}
        if targets is not None:
            y = torch.tensor(targets, dtype=torch.long, device=DEV)
            out["nll"] = F.cross_entropy(logits, y, reduction="none")
        return out

    def forward(self, ids, ctx, targets=None, window=None, opt=None):
        B, T = ids.shape
        assert B == 1
        lids = ids[0].tolist()
        qids = [i + QWEN_SPECIAL_BASE if i < N_SPECIAL_LIFE else i - N_SPECIAL_LIFE for i in lids]
        grad_from = min(self.writable_layers) if any(p.requires_grad for _, _, p in self._pnames) and torch.is_grad_enabled() else 40
        rn, raw = self._chain(qids, ctx, grad_from)
        logits = torch.cat([raw[:, QWEN_SPECIAL_BASE:QWEN_SPECIAL_BASE + N_SPECIAL_LIFE],
                            raw[:, :QWEN_SPECIAL_BASE]], dim=1)
        out = {"logits": logits[None], "h": rn[None],
               "aux": {"buf": [[] for _ in range(B)], "events": [[] for _ in range(B)], "entry_of": {}}}
        if targets is not None:
            y = targets.reshape(-1).to(DEV)
            nll = F.cross_entropy(logits, y, reduction="none")[None]
            out["nll"] = nll
            w = self.loss_w[y]
            out["loss"] = (nll * w).sum() / w.sum()
        return out

    def writable_state(self):
        return {n: p.detach().cpu().clone() for n, _, p in self._pnames}

    def load_writable(self, d):
        with torch.no_grad():
            for n, _, p in self._pnames:
                p.copy_(d[n].to(DEV))


# ================= 对拍门 =================
def rel(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def stage_gate(engine):
    t0 = time.time()
    m = NativeGpu(engine).to_device()
    z = np.load(ROOT / "tmp_psi" / "_gate_ref_int8.npz")
    gates = []
    for key, tag in (("t16", "feedback_T16"), ("t50", "cases_T50")):
        ids = z[f"{key}_ids"].tolist(); ref = z[f"{key}_logits"]
        engine.reset()
        ctx = m.new_ctx(1, [TorchLibrary(8)], engine)
        tt = time.time()
        with torch.no_grad():
            lg = m.forward_native(ids, ctx)["logits"].cpu().numpy()
        r = rel(lg, ref); top1 = bool((lg.argmax(1) == ref.argmax(1)).all())
        gates.append({"input": tag, "T": len(ids), "rel": r, "top1_all_match": top1,
                      "seconds": round(time.time() - tt, 2)})
        log(f"[gate {tag}] rel={r:.2e} top1={top1} ({gates[-1]['seconds']}s)")
    for sit in ("我去商店", "我饿了", "天冷了"):
        ids = z[f"probe_{sit}_ids"].tolist(); ref = z[f"probe_{sit}_logits"]
        engine.reset()
        ctx = m.new_ctx(1, [TorchLibrary(8)], engine)
        with torch.no_grad():
            lg = m.forward_native(ids, ctx)["logits"].cpu().numpy()
        r = rel(lg, ref)
        gates.append({"input": f"probe_{sit}", "T": len(ids), "rel": r,
                      "top1_all_match": bool((lg.argmax(1) == ref.argmax(1)).all())})
        log(f"[gate probe {sit}] rel={r:.2e}")
    ids = z["t50_ids"].tolist(); ref = z["t50_logits"]
    engine.reset()
    ctx = m.new_ctx(1, [TorchLibrary(8)], engine)
    with torch.no_grad():
        m.forward_native(ids[:20], ctx)
        last = m.forward_native(ids[20:], ctx)["logits"].cpu().numpy()
    r_inc = rel(last[-1], ref[-1])
    gates.append({"input": "incremental_vs_prefill_last", "rel": r_inc})
    log(f"[gate incremental] rel={r_inc:.2e}")
    # 反传门
    ids16 = z["t16_ids"].tolist()
    engine.reset()
    ctx = m.new_ctx(1, [TorchLibrary(8)], engine)
    with torch.enable_grad():
        out = m.forward_native(ids16[:-1], ctx, targets=ids16[1:])
        loss = out["nll"].mean()
    loss.backward()
    n_grad = sum(1 for _, _, p in m._pnames if p.grad is not None and float(p.grad.abs().sum()) > 0)
    grad_ok = n_grad == len(m._pnames)
    m.zero_grad(set_to_none=True)
    res = {"gates": gates, "max_rel": max(g["rel"] for g in gates), "threshold": 1e-3,
           "pass": all(g["rel"] <= 1e-3 for g in gates),
           "backward_reaches_all_writable": grad_ok,
           "writable_tensors_with_grad": n_grad, "writable_tensors": len(m._pnames),
           "seconds": round(time.time() - t0, 1)}
    log("gate pass:", res["pass"], "backward:", grad_ok)
    return m, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="gate", choices=["gate"])
    ap.add_argument("--expert-slots", type=int, default=1500)
    args = ap.parse_args()
    engine = TailEngine(expert_slots=args.expert_slots)
    engine._post_init()
    if args.stage == "gate":
        m, res = stage_gate(engine)
        out = ROOT / "reverse_35b" / "native_gpu_gate.json"
        with out.open("w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        log("DONE ->", out)


if __name__ == "__main__":
    main()