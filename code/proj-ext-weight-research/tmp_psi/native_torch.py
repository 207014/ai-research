# -*- coding: utf-8 -*-
"""48号施工1+2：torch 可微分原生整链（NativeTorch）× life 现成学习机制（只读复用）。

身体 = native_full.py 已验公式的逐原语 torch 移植（gdn/attn/hc/moe/ple/output 同式，
USE_Q8=False 自洽 f32）。对拍门：同输入 raw logits rel ≤ 1e-3（numpy 参照）。

内存架构（48号 M2，全局必然）：
  - MoE 专家 123GiB + Engram 38GiB：纯 mmap 只读外存（= 47号步骤4 知识外存），
    不常驻稠密、不注册参数。OS 页缓存承载热页，私有内存只有激活。
  - 主干其余 ~10.6GiB：mmap 只读 buffer（冻结；不进 state_dict）。
  - 可写子集（upper_params 精神：冻 emb/下层，可写上层）：
    最后4层(36-39) 的 HC 读写门/down_inject/up、GDN 输出投影(36-38)、attn 输出投影(39)、
    共享专家 gate/up/down + 其门、router；加输出头 HC(norm/down/up)。
    共 51 张量 86.3M 参数 f32 = 0.32GiB；AdamW 态 ×2 = 0.64GiB ⇒ 私有 ~1.3GiB + 激活。
  - 梯度只建在可写层（层0..35 前缀 no_grad）⇒ 反传图只有最后4层，便宜。

学习（L1-L4，不另造写律）：
  - life.train.train.learn_step / make_opt / set_lr 原样调用（D:\\研究\\life 只读）。
  - life.run.life.Life + life.run.sleep.Sleeper 原样实例化：perceive/_learn_batch
    (CE masked, only_grad+upper_params)、sleep(pick_replay 年龄分桶 + consolidate 重放 CE
    + 见证记账) 全部走 life 自己的代码。NativeTorch 实现 LifeModel 的接口
    (forward/new_ctx/close_levels/decay_state/cfg/blocks/loss_w/mem_values)。
  - mem_values = 4×8 占位稀疏表（make_opt 接口需要 V；不参与前向、无梯度 ⇒
    SparseAdam 空转）。不是新计算模块：可写参数全部是源权重子集，走稠密 AdamW。
  - id 空间：life 特殊 token 0..29 ↔ Qwen 保留区 248070..248099；
    life 内容 id = Qwen id + 30。forward 入口/出口做可逆重排，CE 梯度经重排流回。

连续思维（C1）：NativeCtx 保存 GDN S/conv、attn K/V、PLE conv 历史、pos，跨调用延续；
  ctx.detach() 截断梯度不截状态（life Ctx.detach 同义）。
快照（C2）：Life.save 本身滚动覆盖（weights.pt + life_state.pt，只含可写层+状态+优化器态）。
  出生 initial 一份（birth 目录），latest 滚动（latest 目录）。回滚 = 从 birth 目录重建 Life。

对拍门入口：python -I -X utf8 native_torch.py --stage gate
反馈三臂：  python -I -X utf8 native_torch.py --stage feedback [--rounds 8]
保持修复：  python -I -X utf8 native_torch.py --stage retention [--configs ...]
  交织旧语料(clean_c.jsonl真实中文句,源=世界,进库) + 睡眠抽全库复习 + 见证修复
  (旧语料句先占偶数 j，使见证哈希命中世界句；is_witness 原样) + 强度扫描(必要对照)。
结果：C:\\权重研究\\reverse_35b\\native_torch_feedback.json / native_torch_retention.json
CPU 14 线程正常优先级亲和 0x3FFF（90% 纪律，驻留子代理并行时防叠加）。不跑 35B 源引擎；不编辑 life。
"""
import os, sys, json, time, math, ctypes, gc, argparse, re
from pathlib import Path

os.environ.setdefault("USE_Q8", "0")
os.environ.setdefault("FAST", "1")
os.environ["OPENBLAS_NUM_THREADS"] = "14"
os.environ["OMP_NUM_THREADS"] = "14"
os.environ["MKL_NUM_THREADS"] = "14"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(14)   # 另有整步驻留子代理 GPU+host≤4 线程，本进程≤14 防叠加超 90%
sys.path.insert(0, r"C:\权重研究\tmp_psi")
sys.path.insert(0, r"D:\研究\life")

from life.train.train import learn_step, make_opt, set_lr          # noqa: E402  只读复用
from life.run.sleep import Sleeper, upper_params, only_grad        # noqa: E402
from life.run.life import Life                                     # noqa: E402
from life.model.config import Config                               # noqa: E402
from life.model.lib import TorchLibrary                            # noqa: E402
from life.model import vocab as V                                  # noqa: E402
from tokenizers import Tokenizer                                   # noqa: E402

ROOT = Path(r"C:\权重研究")
W = ROOT / "psi_compiler_real" / "qwen4_35b_tensors"
ENGRAM = Path(r"D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy")
TOK = r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json"
OUT = ROOT / "reverse_35b" / "native_torch_feedback.json"
RET_OUT = ROOT / "reverse_35b" / "native_torch_retention.json"
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
SNAP = Path(r"D:\权重研究_dump\native_torch_20261208")
BIRTH_DIR = SNAP / "initial"
LATEST_DIR = SNAP / "latest"

GDN = [0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38]
ATTN = [3,7,11,15,19,23,27,31,35,39]
PLE_LAYERS = [1]
PLE_MULT = [23703573157769, 20109073645365, 8052911324071]
PLE_OFF = [0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,
           80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747]
PLE_VOC = [10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
           10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]
PLE_EOS = 248044
PLE_NGRAM, PLE_PER_GRAM, PLE_HEADS, PLE_HEAD_DIM = 3, 8, 16, 128
PLE_CONV_K, PLE_DIL = 4, 3
_M64 = (1 << 64) - 1

N_SPECIAL_LIFE = V.N_SPECIAL          # 30
QWEN_VOCAB = 248320
QWEN_SPECIAL_BASE = 248070            # 保留区起点（GGUF [PAD] 区，源权重中性）
LIFE_VOCAB = QWEN_SPECIAL_BASE + N_SPECIAL_LIFE   # 248100

# 可写子集（48号 M2/L2）：最后4层 + 输出头 HC。名字以 blocks.{L}. 开头 ⇒
# life.upper_params 的冻下层规则 (blocks.<2) 自动放行；emb/fnorm 等冻名单不匹配。
WRITABLE_LAYERS = (36, 37, 38, 39)
WRITABLE_SUFFIX = (
    "hc_attn_norm_weight", "hc_attn_down_inject_weight", "hc_attn_up_weight",
    "hc_ffn_norm_weight", "hc_ffn_down_inject_weight", "hc_ffn_up_weight",
    "ssm_out_weight", "attn_output_weight",
    "ffn_gate_shexp_weight", "ffn_up_shexp_weight", "ffn_down_shexp_weight",
    "ffn_gate_inp_shexp_weight", "ffn_gate_inp_weight",
)
WRITABLE_OUTPUT = ("output_hc_norm_weight", "output_hc_down_weight", "output_hc_up_weight")

# ---- 90% 纪律 ----
_k32 = ctypes.windll.kernel32
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_HPROC = _k32.GetCurrentProcess()
_k32.SetPriorityClass(_HPROC, 0x20)
_k32.SetProcessAffinityMask(_HPROC, 0x3FFF)   # 14 逻辑核（12P+2E），留 6 给驻留子代理与系统


def private_gib():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    h = ctypes.c_void_p(_k32.GetCurrentProcess())
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(p), p.cb)
    return round(p.PrivateUsage / 2**30, 3), round(p.WorkingSetSize / 2**30, 3)


# ================= 权重装载：mmap 只读 + 可写子集 =================
# NT_WEIGHT_SRC: 'f32'（源 npy，研究期）| 'int8'（主会话转换后的量化源，反量化装载）。
# int8 模式：D:\权重研究_dump\qwen4_int8_mmap\{name}.q.npy(int8)+.scale.npy(f32)（裸 mmap，
# 由 int8_mmap_cache.py 从压缩 npz 展开）。冻结主干反量化到 f32 缓存文件后 mmap（私有~0）；
# 专家 int8 mmap 逐 expert 反量化临时 f32（48号 M2 外存稀疏读）；可写子集反量化常驻。
WEIGHT_SRC = os.environ.get("NT_WEIGHT_SRC", "f32")
INT8_MM = Path(r"D:\权重研究_dump\qwen4_int8_mmap")
F32_CACHE = Path(r"D:\权重研究_dump\native_torch_f32cache")
_MM = {}          # name -> torch tensor (mmap 视图, 只读, 不注册)
_MM_NP = {}       # name -> np memmap (保持文件句柄)
_I8 = {}          # name -> (q_mm int8, scale_mm f32)（int8 模式专家/主干）


def _int8_parts(name):
    if name not in _I8:
        q = np.load(INT8_MM / (name + ".q.npy"), mmap_mode="r")
        s = np.load(INT8_MM / (name + ".scale.npy"), mmap_mode="r")
        _I8[name] = (q, s)
    return _I8[name]


def _dequant_f32_cache(name):
    """int8 → f32 缓存文件（一次），mmap 只读。冻结主干用（避免每步重复反量化）。"""
    f = F32_CACHE / (name + ".npy")
    if not f.exists():
        F32_CACHE.mkdir(parents=True, exist_ok=True)
        q, s = _int8_parts(name)
        a = q.astype(np.float32) * s
        tmp = str(f) + ".tmp.npy"
        np.save(tmp, a)
        os.replace(tmp, f)
    return np.load(f, mmap_mode="r")


def load_f32(name):
    """按当前 WEIGHT_SRC 取 f32 权重（稠密 np 数组，可写子集装载用）。"""
    if WEIGHT_SRC == "int8":
        q, s = _int8_parts(name)
        return q.astype(np.float32) * s
    return np.load(W / (name + ".npy"))


def frozen(name):
    """冻结权重：mmap 零拷贝 torch 视图。不进 state_dict、不占私有内存（文件页共享）。
    int8 模式下主干走 f32 缓存 mmap；专家不走这里（moe 内逐 expert 反量化）。"""
    if name not in _MM:
        if WEIGHT_SRC == "int8":
            a = _dequant_f32_cache(name)
        else:
            a = np.load(W / (name + ".npy"), mmap_mode="r")
        _MM_NP[name] = a
        _MM[name] = torch.from_numpy(np.asarray(a))
    return _MM[name]


_EXPERT_LRU = {}      # (name, e) -> f32 tensor（有界缓存，热专家常驻）
_EXPERT_LRU_MAX = int(os.environ.get("NT_EXPERT_CACHE", "700"))   # ~2.8GiB 上限（私有<8GB 留冗余）


def expert_weight(name, e):
    """专家 e 的 f32 权重 [out,in]。f32 模式：mmap 行视图（零拷贝）。
    int8 模式：int8 mmap 行反量化 f32，有界 LRU 缓存（热专家常驻 ~6GiB，冷专家逐出）。
    外存稀疏读（48号 M2）：123GiB 专家不常驻稠密，只缓存近期读到的行。"""
    if WEIGHT_SRC == "int8":
        key = (name, e)
        t = _EXPERT_LRU.get(key)
        if t is None:
            q, s = _int8_parts(name)
            t = torch.from_numpy(np.ascontiguousarray(q[e].astype(np.float32) * s[e]))
            if len(_EXPERT_LRU) >= _EXPERT_LRU_MAX:
                _EXPERT_LRU.pop(next(iter(_EXPERT_LRU)))
            _EXPERT_LRU[key] = t
        else:
            _EXPERT_LRU[key] = _EXPERT_LRU.pop(key)   # move to end (LRU)
        return t
    t = frozen(name)
    return t[e]


def sig(x):
    return torch.sigmoid(x)


def silu(x):
    return F.silu(x)


def _rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


# rope 表（与 native_full._rope_cs 同式：f64 计算 → f32 存储，已验 rel=0）
_ROPE_TAB = {}


def _rope_cs(P):
    if P not in _ROPE_TAB:
        i = torch.arange(32, dtype=torch.float64)
        inv = 1e7 ** (-2.0 * i / 64)
        th = torch.arange(P, dtype=torch.float64)[:, None] * inv[None, :]
        _ROPE_TAB[P] = (th.cos().float(), th.sin().float())
    return _ROPE_TAB[P]


def apply_rope(x, pos):
    """x [T,H,256]，pos [T]。配对 (i,i+32)，只转前 64 维。
    睡眠重放时 Sleeper.run 设 ctx.pos=end_pos-len(toks)+1 可能为负（episode 链长于末位置）。
    RoPE 注意力分数只依赖相对位置 (pos_q-pos_k)，整体平移常数不改分数 ⇒ 负位置平移到非负，精确等价。"""
    pmin = int(pos.min())
    if pmin < 0:
        pos = pos - pmin
    c, s = _rope_cs(int(pos.max()) + 1)
    c = c[pos][:, None, :]; s = s[pos][:, None, :]
    a = x[..., :32]; b = x[..., 32:64]
    y1 = a * c - b * s
    y2 = a * s + b * c
    return torch.cat([y1, y2, x[..., 64:]], dim=-1)


# ================= Engram PLE 查表（整数哈希，numpy 侧；表 mmap 只读） =================
_ENGRAM_MM = None


def ple_emb_ctx(prev_ids, new_ids):
    """与 native_full.ple_emb_ctx 逐条同式（qwen id 空间）。返回 [T,2048] f32 tensor。"""
    global _ENGRAM_MM
    if _ENGRAM_MM is None:
        _ENGRAM_MM = np.load(ENGRAM, mmap_mode="r")
    ids = list(prev_ids) + list(new_ids)
    off = len(prev_ids)
    emb = np.zeros((len(new_ids), PLE_HEADS * PLE_HEAD_DIM), dtype=np.float32)
    for ii in range(len(new_ids)):
        i = off + ii
        ctx = [ids[i]]
        cut = False
        for s in range(1, PLE_NGRAM):
            t = -1 if i - s < 0 else int(ids[i - s])
            cut = cut or t < 0 or t == PLE_EOS
            ctx.append(PLE_EOS if cut else t)
        for n in range(2, PLE_NGRAM + 1):
            mixed = (ctx[0] * PLE_MULT[0]) & _M64
            for j in range(1, n):
                mixed ^= (ctx[j] * PLE_MULT[j]) & _M64
            base = (n - 2) * PLE_PER_GRAM
            for g in range(PLE_PER_GRAM):
                h = base + g
                row = mixed % PLE_VOC[h] + PLE_OFF[h]
                emb[ii, h*PLE_HEAD_DIM:(h+1)*PLE_HEAD_DIM] = _ENGRAM_MM[row]
    return torch.from_numpy(emb)


# ================= 上下文（life Ctx 的编译身体对应） =================
class NativeCtx:
    """跨调用延续的递归状态。字段名与 life Ctx 对齐（pos/write/record_calls/gdn/kv/libs/
    identity/lvl/carry/units…），Life/Sleeper 直接可用。gdn[l]={'S','conv'}，kv[l]={'K','V'}。"""

    def __init__(self, B, libs, identity=None, n_ident=2):
        assert B == 1, "编译身体运行时 B=1"
        self.B, self.pos, self.libs = B, 0, libs
        self.identity = identity or [[[] for _ in range(n_ident)] for _ in range(B)]
        self.write, self.ptr_hint = True, -1
        self.record_calls = False
        self.gdn = {L: {"S": torch.zeros(32, 128, 128), "conv": torch.zeros(3, 8192)} for L in GDN}
        self.kv = {L: {"K": torch.zeros(0, 2, 256), "V": torch.zeros(0, 2, 256)} for L in ATTN}
        self.ple_hist = torch.zeros((PLE_CONV_K - 1) * PLE_DIL, 8192)
        self.ids = []                    # qwen id 历史（PLE n-gram 上下文）
        self.hn_sum, self.hn_n = None, 0
        self.lvl = [dict() for _ in range(B)]
        self.ident_cache = {}
        self.reset_working()

    def detach(self):
        """life Ctx.detach 同义：状态照旧接力，梯度不跨窗口。"""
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
        d = {"pos": self.pos, "ids": list(self.ids), "ple_hist": self.ple_hist.detach().clone(),
             "write": self.write, "record_calls": self.record_calls}
        for L in GDN:
            d[f"S_{L}"] = self.gdn[L]["S"].detach().clone()
            d[f"conv_{L}"] = self.gdn[L]["conv"].detach().clone()
        for L in ATTN:
            d[f"K_{L}"] = self.kv[L]["K"].detach().clone()
            d[f"V_{L}"] = self.kv[L]["V"].detach().clone()
        return d

    def load_state_dict(self, d):
        self.pos = int(d["pos"]); self.ids = list(d["ids"])
        self.ple_hist = d["ple_hist"].clone()
        self.write = d.get("write", True); self.record_calls = d.get("record_calls", False)
        for L in GDN:
            self.gdn[L] = {"S": d[f"S_{L}"].clone(), "conv": d[f"conv_{L}"].clone()}
        for L in ATTN:
            self.kv[L] = {"K": d[f"K_{L}"].clone(), "V": d[f"V_{L}"].clone()}
        self.reset_working()


# ================= 层原语（与 native_full 逐条同式） =================
def gdn_forward(L, hc, st, P):
    """native_full.gdn_forward_st 的 torch 版。P=取权重函数（可写层用参数，冻结层用 mmap）。"""
    T = hc.shape[0]
    qkv = P(f"blk_{L}_attn_qkv_gate_weight")
    zall = hc @ qkv.T
    mix = zall[:, :8192]
    z = zall[:, 8192:].reshape(T, 32, 128)
    conv = P(f"blk_{L}_ssm_conv1d_weight")
    padded = torch.cat([st["conv"], mix], 0)
    co = torch.zeros_like(mix)
    for j in range(4):
        co = co + padded[j:j+T] * conv[:, j]
    st["conv"] = padded[-3:].detach()
    co = silu(co)
    q = co[:, :2048].reshape(T, 16, 128)
    k = co[:, 2048:4096].reshape(T, 16, 128)
    v = co[:, 4096:].reshape(T, 32, 128)
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    ba = P(f"blk_{L}_ssm_beta_alpha_weight")
    bap = hc @ ba.T
    beta = sig(bap[:, :32])
    dt = P(f"blk_{L}_ssm_dt_bias")
    A = P(f"blk_{L}_ssm_a")
    gate = F.softplus(bap[:, 32:] + dt) * A
    S = st["S"]
    k32 = torch.cat([k, k], 1)
    q32 = torch.cat([q, q], 1)
    eg = torch.exp(gate)
    outs = torch.empty(T, 32, 128, dtype=hc.dtype)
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
    fin = (rms * gamma) * sig(z)
    wo = P(f"blk_{L}_ssm_out_weight")
    return fin.reshape(T, 4096) @ wo.T


def attn_forward(L, hc, st, p0, P):
    """native_full.attn_forward_st 的 torch 版。"""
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
    pos = torch.arange(p0, p0 + T)
    Q = apply_rope(qn, pos)
    Knew = apply_rope(kn, pos)
    st["K"] = torch.cat([st["K"], Knew.detach()], 0)
    st["V"] = torch.cat([st["V"], Vv.detach()], 0)
    Kall = torch.cat([st["K"][:-T].detach(), Knew], 0) if T < st["K"].shape[0] else Knew
    Vall = torch.cat([st["V"][:-T].detach(), Vv], 0) if T < st["V"].shape[0] else Vv
    NK = Kall.shape[0]
    mask = torch.triu(torch.ones(T, NK, dtype=torch.bool), diagonal=NK - T + 1)
    outs = []
    scale = 1.0 / math.sqrt(256)
    for h in range(16):
        S = (Q[:, h] @ Kall[:, h//8].T) * scale
        S = S.masked_fill(mask, float("-inf"))
        Pm = S.softmax(-1)
        outs.append(Pm @ Vall[:, h//8])
    out = torch.stack(outs, 1)
    gated = out.reshape(T, -1) * sig(gate)
    return gated @ wo.T


def ple_forward(R, emb, ctx, P, L=1):
    """native_full.ple_forward_st 的 torch 版。PLE conv 历史挂 ctx.ple_hist。"""
    T = R.shape[0]
    key = emb @ P(f"blk_{L}_ple_key_weight").T
    val = emb @ P(f"blk_{L}_ple_value_weight").T

    def gnorm(x, g):
        x = x.reshape(T, 4, 2048)
        return _rms(x) * g.reshape(4, 2048)

    kn = gnorm(key, P(f"blk_{L}_ple_norm_key_weight"))
    qn = gnorm(R, P(f"blk_{L}_ple_norm_query_weight"))
    s = (kn * qn).sum(-1) / math.sqrt(2048)
    gate = sig(torch.sign(s) * torch.sqrt(s.abs().clamp(min=1e-6)))
    gated = val[:, None, :] * gate[:, :, None]
    normed = gnorm(gated.reshape(T, 8192), P(f"blk_{L}_ple_norm_conv_weight")).reshape(T, 8192)
    conv = P(f"blk_{L}_ple_conv1d_weight")
    hist = (PLE_CONV_K - 1) * PLE_DIL
    padded = torch.cat([ctx.ple_hist, normed], 0)
    co = torch.zeros_like(normed)
    for kk in range(PLE_CONV_K):
        lag = (PLE_CONV_K - 1 - kk) * PLE_DIL
        co = co + padded[hist-lag:hist-lag+T] * conv[:, kk]
    ctx.ple_hist = padded[-hist:].detach()
    return R + gated + silu(co).reshape(T, 4, 2048)


def hc_mix(R, L, branch, P):
    """native_full.hc_mix 的 torch 版。"""
    gamma = P(f"blk_{L}_hc_{branch}_norm_weight")
    down = P(f"blk_{L}_hc_{branch}_down_inject_weight")
    up = P(f"blk_{L}_hc_{branch}_up_weight")
    T = R.shape[0]
    xn = _rms(R) * gamma.reshape(4, 2048)
    li = xn.reshape(T, 8192) @ down.T / 4
    lo = silu(li[:, :256])
    inj = li[:, 256:260]
    gate = (lo @ up.T).reshape(T, 4, 2048)
    return (xn * sig(gate)).mean(1), inj


def hc_combine(R, out, inj):
    return R + 2 * sig(inj)[:, :, None] * out[:, None, :]


def moe_forward(x, L, P):
    """native_full.moe_fast 的 torch 版：专家权重 mmap 外存，按专家分组批量。
    路由/权重归一与源同式；专家读出只读（48号 M2：外存 PKM 只读侧）。"""
    T = x.shape[0]
    router = P(f"blk_{L}_ffn_gate_inp_weight")
    scores = x @ router.T
    top = torch.topk(scores, 8, dim=1)
    idx = top.indices
    p = torch.softmax(scores, dim=1)
    w = torch.gather(p, 1, idx)
    w = w / w.sum(1, keepdim=True)
    ge_name = f"blk_{L}_ffn_gate_exps_weight"
    ue_name = f"blk_{L}_ffn_up_exps_weight"
    de_name = f"blk_{L}_ffn_down_exps_weight"
    out = torch.zeros(T, 2048, dtype=x.dtype)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sf = flat[order]
    uniq, cnt = torch.unique_consecutive(sf, return_counts=True)
    bounds = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)])
    wf = w.reshape(-1)[order]
    for ei in range(uniq.numel()):
        e = int(uniq[ei])
        a, b = int(bounds[ei]), int(bounds[ei+1])
        rows = order[a:b] // 8
        xe = x[rows]
        ge = expert_weight(ge_name, e); ue = expert_weight(ue_name, e); de = expert_weight(de_name, e)
        h = silu(xe @ ge.T) * (xe @ ue.T)
        ye = h @ de.T
        out = out.index_add(0, rows, wf[a:b][:, None] * ye)
    gs = P(f"blk_{L}_ffn_gate_shexp_weight"); us = P(f"blk_{L}_ffn_up_shexp_weight")
    ds = P(f"blk_{L}_ffn_down_shexp_weight"); gi = P(f"blk_{L}_ffn_gate_inp_shexp_weight")
    shh = silu(x @ gs.T) * (x @ us.T)
    sh = shh @ ds.T
    return out + sh * sig(x @ gi)[:, None], idx


def output_head(R, P):
    gamma = P("output_hc_norm_weight")
    down = P("output_hc_down_weight")
    up = P("output_hc_up_weight")
    T = R.shape[0]
    xn = _rms(R) * gamma.reshape(4, 2048)
    lo = silu(xn.reshape(T, 8192) @ down.T / 4)
    gate = (lo @ up.T).reshape(T, 4, 2048)
    return (xn * sig(gate)).mean(1)


# ================= NativeTorch =================
class _Mix:
    """decay_state 需要的 rest_rate（源参数同式：A*softplus(dt_bias)，A 已负）。"""
    def __init__(self, L):
        self.L = L

    def rest_rate(self):
        return frozen(f"blk_{self.L}_ssm_a") * F.softplus(frozen(f"blk_{self.L}_ssm_dt_bias"))


class _Block(nn.Module):
    """life Block 的最小接口对应：.kind/.ffn/.mix。可写参数注册在 NativeTorch 顶层
    （名字 blocks.{L}.{suffix}），这里只放接口属性。"""
    def __init__(self, L):
        super().__init__()
        self.L = L
        self.kind = "G" if L in GDN else "A"
        self.ffn = None                     # 非 PKMemory ⇒ Life._learn_batch 的 flags=[]
        self.mix = _Mix(L) if L in GDN else None


class NativeTorch(nn.Module):
    def __init__(self, writable_layers=WRITABLE_LAYERS):
        super().__init__()
        self.writable_layers = tuple(writable_layers)
        self.cfg = Config(vocab_size=LIFE_VOCAB, d=2048, window_max=4096)
        # life 接口：blocks（40 个接口块）、mem_values（占位稀疏表，不参与前向）、loss_w
        self.blocks = nn.ModuleList([_Block(L) for L in range(40)])
        self.mem_values = nn.Embedding(4, 8, sparse=True)
        nn.init.zeros_(self.mem_values.weight)
        self.register_buffer("loss_w", torch.ones(LIFE_VOCAB), persistent=False)
        # 可写参数：源权重子集，常驻 f32
        self._pnames = []
        for L in self.writable_layers:
            for suf in WRITABLE_SUFFIX:
                name = f"blk_{L}_{suf}"
                if WEIGHT_SRC == "int8":
                    if not (INT8_MM / (name + ".q.npy")).exists():
                        continue
                elif not (W / (name + ".npy")).exists():
                    continue
                a = load_f32(name)     # 稠密拷贝（可写）；int8 模式反量化
                p = nn.Parameter(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)))
                self.register_parameter(f"blocks__{L}__{suf}", p)
                self._pnames.append((f"blocks.{L}.{suf}", name, p))
        for suf in WRITABLE_OUTPUT:
            a = load_f32(suf)
            p = nn.Parameter(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)))
            self.register_parameter(f"output__{suf}", p)
            self._pnames.append((f"output.{suf}", suf, p))
        self._pmap = {name: p for _, name, p in self._pnames}
        # 参数别名：upper_params 按 named_parameters 的名字分段判断。
        # register_parameter 的名字带双下划线（blocks__36__…），parts[0]!='blocks' ⇒ 不在冻名单 ⇒ 放行。
        # 为了语义清晰，提供 named_parameters 的规范名视图（见 named_parameters 覆盖）。
        self._emb_mm = None
        self._out_mm = None

    # ---- 规范名（life.upper_params 的 blocks.{L} 语义）----
    def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
        for n, name, p in self._pnames:
            yield n, p
        yield "mem_values.weight", self.mem_values.weight

    def P(self, name):
        """取权重：可写子集用参数（有梯度），其余 mmap 冻结。"""
        p = self._pmap.get(name)
        return p if p is not None else frozen(name)

    def new_ctx(self, B, libs, identity=None):
        return NativeCtx(B, libs, identity, self.cfg.n_ident)

    # ---- life 睡眠接口 ----
    def close_levels(self, ctx, b):
        # 编译身体没有分层卡库（检索不存在），收组无操作；库 detach 照做。
        if ctx.write:
            ctx.libs[b].detach()

    @torch.no_grad()
    def decay_state(self, ctx, n):
        """life.decay_state 同式：GDN 按各层自己的遗忘速度衰减，conv 清零。"""
        for l, blk in enumerate(self.blocks):
            if blk.kind == "G" and l in ctx.gdn:
                st = ctx.gdn[l]
                f = (n * blk.mix.rest_rate()).exp().to(st["S"].dtype)
                ctx.gdn[l] = {"S": st["S"] * f[:, None, None], "conv": torch.zeros_like(st["conv"])}

    # ---- 前向 ----
    def _chain(self, qids, ctx, grad_from):
        """qwen id 空间的整链。层 < grad_from 在 no_grad 下跑（冻结前缀不建图）。
        返回 (rn [T,2048], raw_logits [T,248320])。状态写回 ctx（detach 后接力）。"""
        T = len(qids)
        if self._emb_mm is None:
            self._emb_mm = frozen("token_embd_weight")
            self._out_mm = frozen("output_weight")
        emb = self._emb_mm[torch.tensor(qids, dtype=torch.long)]
        R = emb[:, None, :].repeat(1, 4, 1)
        pe = ple_emb_ctx(ctx.ids, qids) if 1 in PLE_LAYERS else None
        p0 = ctx.pos
        for L in range(40):
            if L < grad_from:
                with torch.no_grad():
                    R = self._layer(L, R, pe, ctx, p0)
            else:
                R = self._layer(L, R, pe, ctx, p0)
        # 状态接力：no_grad 前缀已 detach；可写层状态 detach（梯度不跨窗口，life 同义）
        for L in GDN:
            ctx.gdn[L] = {k: v.detach() for k, v in ctx.gdn[L].items()}
        for L in ATTN:
            ctx.kv[L] = {k: v.detach() for k, v in ctx.kv[L].items()}
        ctx.ple_hist = ctx.ple_hist.detach()
        ctx.ids.extend(qids)
        ctx.pos += T
        if grad_from >= 40:
            with torch.no_grad():
                rn = output_head(R, self.P)
                logits = rn @ self._out_mm.T
        else:
            rn = output_head(R, self.P)
            logits = rn @ self._out_mm.T
        return rn, logits

    def _layer(self, L, R, pe, ctx, p0):
        if L in PLE_LAYERS and pe is not None:
            R = ple_forward(R, pe, ctx, self.P, L)
        m, inj = hc_mix(R, L, "attn", self.P)
        if L in GDN:
            o = gdn_forward(L, m, ctx.gdn[L], self.P)
        else:
            o = attn_forward(L, m, ctx.kv[L], p0, self.P)
        R = hc_combine(R, o, inj)
        m2, inj2 = hc_mix(R, L, "ffn", self.P)
        mo, _ = moe_forward(m2, L, self.P)
        return hc_combine(R, mo, inj2)

    def forward_native(self, qids, ctx, targets=None):
        """对拍/原生入口：qwen id 列表 → raw logits [T,248320]（无列重排）。
        targets（qwen id）给定时也算 nll。可写层建图。"""
        grad_from = min(self.writable_layers) if any(p.requires_grad for _, _, p in self._pnames) and torch.is_grad_enabled() else 40
        rn, logits = self._chain(list(qids), ctx, grad_from)
        out = {"logits": logits, "h": rn, "aux": {"buf": [[]], "events": [[]], "entry_of": {}}}
        if targets is not None:
            y = torch.tensor(targets, dtype=torch.long)
            out["nll"] = F.cross_entropy(logits, y, reduction="none")
        return out

    def forward(self, ids, ctx, targets=None, window=None, opt=None):
        """LifeModel.forward 兼容入口。ids [1,T] life id 空间。
        特殊 0..29 → qwen 248070+id；内容 id → id-30。logits 列重排回 life 空间。"""
        B, T = ids.shape
        assert B == 1
        lids = ids[0].tolist()
        qids = [i + QWEN_SPECIAL_BASE if i < N_SPECIAL_LIFE else i - N_SPECIAL_LIFE for i in lids]
        grad_from = min(self.writable_layers) if any(p.requires_grad for _, _, p in self._pnames) and torch.is_grad_enabled() else 40
        rn, raw = self._chain(qids, ctx, grad_from)
        # 列重排（可微索引）：life 0..29 ← raw 248070..248099；life 30..248099 ← raw 0..248069
        logits = torch.cat([raw[:, QWEN_SPECIAL_BASE:QWEN_SPECIAL_BASE+N_SPECIAL_LIFE],
                            raw[:, :QWEN_SPECIAL_BASE]], dim=1)
        out = {"logits": logits[None], "h": rn[None],
               "aux": {"buf": [[] for _ in range(B)], "events": [[] for _ in range(B)], "entry_of": {}}}
        if targets is not None:
            y = targets.reshape(-1)
            nll = F.cross_entropy(logits, y, reduction="none")[None]
            out["nll"] = nll
            w = self.loss_w[targets]
            out["loss"] = (nll * w).sum() / w.sum()
        return out

    # ---- 快照辅助（Life.save 用 state_dict；这里只含可写参数+占位表）----
    def writable_state(self):
        return {n: p.detach().clone() for n, _, p in self._pnames}

    def load_writable(self, d):
        with torch.no_grad():
            for n, _, p in self._pnames:
                p.copy_(d[n])


# ================= 词表适配（life id 空间 ↔ Qwen BPE） =================
class QwenLifeVocab:
    """Life 需要的 voc 接口：encode/decode。特殊标记按 life SPECIALS 切段（V.BPEVocab 同式），
    段内 Qwen BPE；内容 id = qwen id + 30。"""
    def __init__(self):
        self.tk = Tokenizer.from_file(TOK)
        import re
        self._re = re.compile("(" + "|".join(re.escape(s) for s in sorted(V.SPECIALS, key=len, reverse=True)) + ")")

    def encode(self, text):
        out = []
        for seg in self._re.split(text):
            if not seg:
                continue
            sid = V.SPECIAL_ID.get(seg)
            if sid is not None:
                out.append(sid)
            else:
                out.extend(i + N_SPECIAL_LIFE for i in self.tk.encode(seg, add_special_tokens=False).ids)
        return out

    def decode(self, ids):
        parts, buf = [], []
        for i in ids:
            i = int(i)
            if i < N_SPECIAL_LIFE:
                if buf:
                    parts.append(self.tk.decode(buf)); buf = []
                parts.append(V.SPECIALS[i])
            else:
                buf.append(i - N_SPECIAL_LIFE)
        if buf:
            parts.append(self.tk.decode(buf))
        return "".join(parts)


# ================= 结果落盘 =================
R = {"scope": "48号施工1-4：torch可微分整链(专家外存mmap+主干可写子集)×life learn_step/CE/sleep 反馈三臂",
     "config": {"threads": 14, "priority": "normal", "affinity": "0x3FFF",
                "cpu_note": "整步驻留子代理(GPU+host≤4线程)并行，本进程14线程防叠加超90%",
                "writable": "blocks36-39子集+output_hc（51张量86.3M参数0.32GiB）",
                "frozen": "其余全部源权重 mmap 只读（专家123GiB+Engram38GiB外存）",
                "learning": "life.train.learn_step + make_opt(AdamW) + Life.perceive/_learn_batch + Sleeper.consolidate 原样复用",
                "id_space": "life特殊0..29↔qwen248070..248099；life内容=qwen+30"},
     "t0": time.strftime("%Y-%m-%d %H:%M:%S")}


def save():
    """retention 阶段写 native_torch_retention.json（含 gate 溯源）；其余阶段写 feedback json。"""
    target = RET_OUT if "feedback_retention" in R else OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=str)


def log(*a):
    print(*a, flush=True)


def rel(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


# ================= 对拍门（M3） =================
def stage_gate():
    t0 = time.time()
    m = NativeTorch()
    gates = []
    if WEIGHT_SRC == "int8":
        # int8 同源参照（gen_int8_refs.py：nf.load monkeypatch 到 int8 反量化，与主会话同式）
        z = np.load(ROOT / "tmp_psi" / "_gate_ref_int8.npz")
        refs = [("t16", "feedback_T16"), ("t50", "cases_T50")]
        for key, tag in refs:
            ids = z[f"{key}_ids"].tolist(); ref = z[f"{key}_logits"]
            ctx = m.new_ctx(1, [TorchLibrary(8)])
            tt = time.time()
            with torch.no_grad():
                lg = m.forward_native(ids, ctx)["logits"].numpy()
            r = rel(lg, ref); top1 = bool((lg.argmax(1) == ref.argmax(1)).all())
            gates.append({"input": tag, "T": len(ids), "rel": r, "top1_all_match": top1,
                          "seconds": round(time.time() - tt, 1)})
            log(f"[gate {tag}] rel={r:.2e} top1={top1} ({gates[-1]['seconds']}s)")
        for sit in ("我去商店", "我饿了", "天冷了"):
            ids = z[f"probe_{sit}_ids"].tolist(); ref = z[f"probe_{sit}_logits"]
            ctx = m.new_ctx(1, [TorchLibrary(8)])
            with torch.no_grad():
                lg = m.forward_native(ids, ctx)["logits"].numpy()
            r = rel(lg, ref)
            gates.append({"input": f"probe_{sit}", "T": len(ids), "rel": r,
                          "top1_all_match": bool((lg.argmax(1) == ref.argmax(1)).all())})
            log(f"[gate probe {sit}] rel={r:.2e}")
        ids = z["t50_ids"].tolist(); ref = z["t50_logits"]
        ids16 = z["t16_ids"].tolist()
    else:
        refs = [("_gate_ref_ids.npy", "_gate_ref_logits.npy", "feedback_T16"),
                ("_gate_ref_long_ids.npy", "_gate_ref_long_logits.npy", "cases_T50")]
        for idf, lgf, tag in refs:
            ids = np.load(ROOT / "tmp_psi" / idf).tolist()
            ref = np.load(ROOT / "tmp_psi" / lgf)
            ctx = m.new_ctx(1, [TorchLibrary(8)])
            tt = time.time()
            with torch.no_grad():
                lg = m.forward_native(ids, ctx)["logits"].numpy()
            r = rel(lg, ref); top1 = bool((lg.argmax(1) == ref.argmax(1)).all())
            gates.append({"input": tag, "T": len(ids), "rel": r, "top1_all_match": top1,
                          "seconds": round(time.time() - tt, 1)})
            log(f"[gate {tag}] rel={r:.2e} top1={top1} ({gates[-1]['seconds']}s)")
        pz = np.load(ROOT / "tmp_psi" / "_gate_ref_probes.npz")
        for sit in ("我去商店", "我饿了", "天冷了"):
            ids = pz[f"{sit}_ids"].tolist(); ref = pz[f"{sit}_logits"]
            ctx = m.new_ctx(1, [TorchLibrary(8)])
            with torch.no_grad():
                lg = m.forward_native(ids, ctx)["logits"].numpy()
            r = rel(lg, ref)
            gates.append({"input": f"probe_{sit}", "T": len(ids), "rel": r,
                          "top1_all_match": bool((lg.argmax(1) == ref.argmax(1)).all())})
            log(f"[gate probe {sit}] rel={r:.2e}")
        ids = np.load(ROOT / "tmp_psi" / "_gate_ref_long_ids.npy").tolist()
        ref = np.load(ROOT / "tmp_psi" / "_gate_ref_long_logits.npy")
        ids16 = np.load(ROOT / "tmp_psi" / "_gate_ref_ids.npy").tolist()
    # 增量 vs 整段（C1 连续性的数值等价）
    ctx = m.new_ctx(1, [TorchLibrary(8)])
    with torch.no_grad():
        m.forward_native(ids[:20], ctx)
        last = m.forward_native(ids[20:], ctx)["logits"].numpy()
    r_inc = rel(last[-1], ref[-1])
    gates.append({"input": "incremental_vs_prefill_last", "rel": r_inc})
    log(f"[gate incremental] rel={r_inc:.2e}")
    # 可微性验证：CE 反传流到全部可写参数
    ctx = m.new_ctx(1, [TorchLibrary(8)])
    with torch.enable_grad():
        out = m.forward_native(ids16[:-1], ctx, targets=ids16[1:])
        loss = out["nll"].mean()
    loss.backward()
    n_grad = sum(1 for _, _, p in m._pnames if p.grad is not None and p.grad.abs().sum() > 0)
    grad_ok = n_grad == len(m._pnames)
    m.zero_grad(set_to_none=True)
    R["gate"] = {"weight_src": WEIGHT_SRC, "gates": gates, "max_rel": max(g["rel"] for g in gates),
                 "threshold": 1e-3,
                 "pass": all(g["rel"] <= 1e-3 for g in gates),
                 "backward_reaches_all_writable": grad_ok,
                 "writable_tensors_with_grad": n_grad, "writable_tensors": len(m._pnames),
                 "private_gib_workset_gib": private_gib(),
                 "seconds": round(time.time() - t0, 1)}
    save()
    log("gate pass:", R["gate"]["pass"], "backward:", grad_ok)
    return m


# ================= 反馈三臂（V1）+ 保持（V2）+ 遗忘（V3） =================
CASES = [
    ("我去商店", "买东西", "买到东西了。", "商店关门了。"),
    ("我饿了", "找吃的", "吃饭了。", "不饿很饱。"),
    ("天冷了", "加衣服", "穿厚衣服了。", "很热出汗。"),
]


def tendency(model, voc, sit, said):
    """说法倾向 = exp(-说法段逐词条件 NLL 均值)。与 verify_feedback_loop.prob_of_said 同构：
    全新 ctx（无 episodic 上下文可抄），量的是可写权重本身对新情境的迁移。
    before/after 同一把尺；none 臂零经历 ⇒ 权重不动 ⇒ 比值恒 1。"""
    pre = f"用户：{sit}\n助手："
    ids_pre = voc.encode(pre)
    full = ids_pre + voc.encode(said)
    ctx = model.new_ctx(1, [TorchLibrary(8)])
    ctx.write = False
    with torch.no_grad():
        out = model(torch.tensor([full[:-1]]), ctx, targets=torch.tensor([full[1:]]))
    nll = out["nll"][0]
    a = len(ids_pre) - 1
    return float(torch.exp(-nll[a:].mean()))


def make_life(seed=0, path=None, sleep_steps=6, lr=2e-4, max_len=8, sleep_extra=None):
    m = NativeTorch()
    voc = QwenLifeVocab()
    lib = TorchLibrary(8)
    slp = {"lr": lr, "steps": sleep_steps, "rep_len": 128}
    if sleep_extra:
        slp.update(sleep_extra)
    life = Life(m, voc, lib, temp=0.0, seed=seed, max_len=max_len, path=path, sleep=slp)
    life.error_scaled_lr = False
    return life


def lib_append(life, ids, source, end=None):
    """经历进库（TorchLibrary 真库；卡/内容零占位——编译身体无检索，库只供重放取材）。
    end 缺省 = 当前 ctx.pos；批量喂后逐句补记时显式传该句真实末位置（年龄分桶要真年龄）。"""
    lib = life.lib
    end = life.ctx.pos if end is None else int(end)
    card = torch.zeros(life.lib.D)
    content = torch.zeros(1, life.lib.D)
    lib.append(ids, card, content, end, source)
    lib.detach()


def teach_round(life, kind):
    """一轮教 说→果：它'说'（自身来源，只当上下文）→ 外界'果'（世界真值，CE 目标）。
    走 life.perceive（masked CE + only_grad + learn_step），不另造写律。"""
    voc = life.v
    for sit, said, g, b in CASES:
        if kind == "none":
            continue
        outcome = g if kind == "good" else b
        said_ids = voc.encode(f"用户：{sit}\n助手：{said}\n")
        res_ids = voc.encode(f"结果：{outcome}\n")
        toks = said_ids + res_ids
        # 目标 mask：只有果文本位（'结果：'之后）为 True；说法与标记不当真值
        n_head = len(voc.encode("结果："))
        mask = [False] * (len(said_ids) + n_head) + [True] * (len(res_ids) - n_head)
        life.perceive(toks, mask)
        lib_append(life, said_ids, V.SRC_SAID)
        lib_append(life, res_ids, V.SRC_RESULT)


def heldout_check(model, voc, n_texts=4):
    """V2 说人话保持：held-out 下一词 top1（与 native_behavior_verify 同尺）+ 开放生成样例。"""
    h = json.load(open(ROOT / "reverse_35b" / "native_heldout_20261208.json", encoding="utf-8"))
    picks = [h[0], h[1], h[4], h[5]] if n_texts == 4 else h[:n_texts]
    tot = hit = 0
    per = []
    for item in picks:
        ids = voc.encode(item["text"])
        ctx = model.new_ctx(1, [TorchLibrary(8)])
        ctx.write = False
        with torch.no_grad():
            out = model(torch.tensor([ids[:-1]]), ctx, targets=torch.tensor([ids[1:]]))
        pred = out["logits"][0].argmax(-1)
        y = torch.tensor(ids[1:])
        hh = int((pred == y).sum()); nn_ = len(y)
        hit += hh; tot += nn_
        per.append({"id": item["id"], "top1": f"{hh}/{nn_}", "acc": round(hh/nn_, 4)})
    # 开放生成（贪心 20 token，看通顺）
    gens = []
    for item in picks[:2]:
        ids = voc.encode(item["text"])
        ctx = model.new_ctx(1, [TorchLibrary(8)])
        ctx.write = False
        with torch.no_grad():
            lg = model(torch.tensor([ids]), ctx)["logits"][0, -1]
            out_ids = []
            for _ in range(20):
                t = int(lg.argmax())
                if t < N_SPECIAL_LIFE:
                    break
                out_ids.append(t)
                lg = model(torch.tensor([[t]]), ctx)["logits"][0, -1]
        gens.append({"id": item["id"], "continuation": voc.decode(out_ids)})
    return {"top1_acc": round(hit / max(tot, 1), 4), "n_pred": tot, "per_text": per, "generations": gens}


def stage_feedback(rounds=8, sleep_every=4, sleep_steps=6, lr=2e-4):
    t0 = time.time()
    SNAP.mkdir(parents=True, exist_ok=True)
    LATEST_DIR.mkdir(parents=True, exist_ok=True)   # Sleeper.consolidate 写 sleep_log.jsonl 到此
    res = {"design": "说→果(顺/矛盾语义自带)→life.perceive masked CE + learn_step(AdamW可写子集)"
                   "+Sleeper.consolidate重放CE→说法倾向变化；三臂各从出生",
           "cases": [{"sit": s, "said": a, "good": g, "bad": b} for s, a, g, b in CASES],
           "rounds": rounds, "sleep_every": sleep_every, "sleep_steps": sleep_steps, "lr": lr,
           "writable": "最后4层HC门/GDN输出/attn输出/共享专家/router+输出HC（86.3M参数）",
           "measure": "倾向=exp(-说法段条件NLL均值)，全新ctx同一把尺；none臂零经历恒1",
           "arms": {}}
    R["feedback"] = res
    # 出生：一份 initial（只在不存在时写）
    birth_life = make_life(seed=0, path=str(BIRTH_DIR))
    if not (BIRTH_DIR / "life_state.pt").exists():
        birth_life.save()
        log("birth saved:", BIRTH_DIR)
    voc = birth_life.v
    # 出生基线（同一把尺）
    before = {s: tendency(birth_life.m, voc, s, a) for s, a, g, b in CASES}
    res["birth_tendency"] = before
    log("birth tendency:", {k: round(v, 6) for k, v in before.items()})
    # V2 出生基线（held-out）
    base_heldout = heldout_check(birth_life.m, voc)
    res["birth_heldout"] = base_heldout
    log("birth heldout top1:", base_heldout["top1_acc"])
    save()
    del birth_life; gc.collect()
    for kind in ("good", "bad", "none"):
        ta = time.time()
        life = make_life(seed=0, path=str(BIRTH_DIR))   # 从出生加载（权重=源，状态=零）
        life.path = str(LATEST_DIR)                     # 之后 save 滚动到 latest
        for r in range(rounds):
            teach_round(life, kind)
            if kind != "none" and (r + 1) % sleep_every == 0:
                life.sleep(n_replay=3)
                log(f"[{kind}] round {r+1} sleep done, sleeps={len(life.sleeper.log)}")
        after = {s: tendency(life.m, voc, s, a) for s, a, g, b in CASES}
        ratio = {s: after[s] / max(before[s], 1e-12) for s in before}
        arm = {"before": before, "after": after, "ratio": ratio,
               "seconds": round(time.time() - ta, 1),
               "online_steps": life.online_steps,
               "sleeps": len(life.sleeper.log), "sleep_log": list(life.sleeper.log)}
        if kind != "none":
            # V3 遗忘：睡眠见证账（d_new/d_old 由 Sleeper.measure 记，正=变好）
            arm["witness_d_new"] = [r.get("d_new") for r in life.sleeper.log]
            arm["witness_d_old"] = [r.get("d_old") for r in life.sleeper.log]
            # V2 保持：学后 held-out
            arm["heldout_after"] = heldout_check(life.m, voc)
            life.save()                                 # latest 滚动
        res["arms"][kind] = arm
        log(f"[feedback {kind}] ratio " + ", ".join(f"{s}:{ratio[s]:.3f}" for s in ratio)
            + f" ({arm['seconds']}s)")
        save()
        del life; gc.collect()
    gb = res["arms"]["good"]["ratio"]; bb = res["arms"]["bad"]["ratio"]
    res["verdict"] = {
        "bad_all_decrease": all(v < 1.0 for v in bb.values()),
        "good_not_all_decrease": not all(v < 1.0 for v in gb.values()),
        "none_unchanged": all(abs(v - 1.0) < 1e-9 for v in res["arms"]["none"]["ratio"].values()),
    }
    res["verdict"]["holds"] = (res["verdict"]["bad_all_decrease"]
                               and res["verdict"]["good_not_all_decrease"]
                               and res["verdict"]["none_unchanged"])
    # V2 判据：学后 held-out top1 不塌（相对出生 ≥ 90%）
    for kind in ("good", "bad"):
        a = res["arms"][kind].get("heldout_after", {})
        res["verdict"][f"{kind}_heldout_retention"] = (
            round(a.get("top1_acc", 0) / max(base_heldout["top1_acc"], 1e-9), 4))
    res["seconds"] = round(time.time() - t0, 1)
    res["private_gib_workset_gib"] = private_gib()
    save()
    return res


# ================= 保持修复（R1 交织旧语料 / R2 强度扫描 / R3 见证修复） =================
# 已验配方（s2 age_replay_longrun C：只上层+年龄分桶复习，zh_delta 0.34→0.046 且新课仍涨）：
# 旧语料进库 + 睡眠按年龄抽全库（新旧一起复习）。上一轮塌掉的根因是库里只有教过的 48 条。
# 见证：is_witness(j)=((j*2654435761)&0xFFFFFFFF)%10==0 只命中偶数 j（乘子奇、模偶 ⇒ 必偶），
# 上一轮 said(偶)/res(奇) 交错 ⇒ 见证全落 SRC_SAID 被排除 ⇒ 见证集空。
# 修法（不动 life 公式）：旧语料句先 append 占住头部偶数 j（源=世界），教学对在其后 ⇒
# 见证集 = 未教过的旧语料世界句，独立于教学；witness 哈希/模数原样。
from life.run.sleep import is_witness, WORLD_SOURCES   # noqa: E402  只读复用


def load_old_corpus(n_sent=140, seed=7, min_ch=6, max_ch=36, max_tok=32):
    """从 clean_c.jsonl 头部抽真实中文句（固定种子，可复现；held-out 文本另源，零重叠校验）。
    只读文件头 ~3MB，不动 37GB 全量。返回 [{text, ids}]（life id 空间）。"""
    voc = QwenLifeVocab()
    rng = np.random.default_rng(seed)
    buf = []
    with open(CORPUS, "rb") as f:
        for _ in range(400):
            line = f.readline()
            if not line:
                break
            try:
                t = json.loads(line)["text"]
            except Exception:
                continue
            for s in re.split(r"[。！？!?；;\n]+", t):
                s = s.strip()
                if min_ch <= len(s) <= max_ch and re.search(r"[一-鿿]", s):
                    buf.append(s + "。")
    buf = buf[:4000]
    idx = rng.permutation(len(buf))
    out = []
    seen = set()
    for i in idx:
        s = buf[i]
        if s in seen:
            continue
        ids = voc.encode(s)
        if 3 <= len(ids) <= max_tok:
            seen.add(s)
            out.append({"text": s, "ids": ids})
        if len(out) >= n_sent:
            break
    return out


def seed_old_corpus(life, corpus):
    """旧语料先于一切教学进库（源=世界），占住头部偶数见证位。
    读经历用 life.feed（no_grad 感知，不写权重——出生权重本就认得这些自然句；
    旧语料的 CE 复习由睡眠抽全库承担，交织的在线旧句在 teach_round_il）。
    分批 feed（256 内自动切窗），end_pos 按累计长度记账，与逐句 feed 精确一致。"""
    base = life.ctx.pos
    off = 0
    batch, spans = [], []
    for item in corpus:
        ids = item["ids"]
        spans.append((ids, base + off + len(ids)))
        batch += ids
        off += len(ids)
        if len(batch) >= 256:
            life.feed(batch)
            batch = []
    if batch:
        life.feed(batch)
    assert life.ctx.pos == base + off
    for ids, end in spans:
        lib_append(life, ids, V.SRC_WORLD, end=end)
    wit = [j for j in range(life.lib.n)
           if life.lib.source[j] in WORLD_SOURCES and is_witness(j, life.sleeper.wit_mod)]
    return wit


def make_arm_life(lr, sleep_steps, clip, path_dir=None, extra=None):
    """从指定存档加载一臂。注意：Life._load_full_state 会用存档里的 sleeper 字典覆盖构造参数
    （出生档 lr=2e-4/steps=6/clip=1.0），扫描档必须加载后重新施加；
    在线与睡眠每步都走 _set_online_lr（读 sleeper.lr），clip/steps 在 learn_step/consolidate 现读。"""
    path_dir = path_dir or BIRTH_DIR
    life = make_life(seed=0, path=str(path_dir))
    slp = life.sleeper
    slp.lr, slp.steps, slp.clip = lr, sleep_steps, clip
    for k, v in (extra or {}).items():
        setattr(slp, k, v)
    for opt in life.opts:
        for g in opt.param_groups:
            g["lr"] = slp.lr * g.get("lr_mult", 1.0)
    life.path = str(LATEST_DIR)
    return life


def teach_round_il(life, kind, old_batch):
    """一轮 = 3 个 说→果 案例 + 4 句旧语料，顺序打散（交织，s2 daily_interleave 同形）。
    案例走原 teach_round 的 masked CE + 入库；旧语料整句世界真值 + 入库。
    old_batch 只取非见证索引（见证句永不进任何训练集，独立性由此保证）。"""
    voc = life.v
    items = [("case", c) for c in CASES] + [("old", o) for o in old_batch]
    order = torch.randperm(len(items), generator=life.rng).tolist()
    n_head = len(voc.encode("结果："))
    for i in order:
        typ, obj = items[i]
        if typ == "old":
            ids = obj["ids"]
            life.perceive(ids, [True] * len(ids))
            lib_append(life, ids, V.SRC_WORLD)
        else:
            sit, said, g, b = obj
            outcome = g if kind == "good" else b
            said_ids = voc.encode(f"用户：{sit}\n助手：{said}\n")
            res_ids = voc.encode(f"结果：{outcome}\n")
            toks = said_ids + res_ids
            mask = [False] * (len(said_ids) + n_head) + [True] * (len(res_ids) - n_head)
            life.perceive(toks, mask)
            lib_append(life, said_ids, V.SRC_SAID)
            lib_append(life, res_ids, V.SRC_RESULT)


def _witness_stats(vals):
    """见证 d_old 记账。单位=觉（每觉 d_old 已由 Sleeper.measure 按句平均，句内 token 相关
    已在句级折叠）；跨觉算均值/标准误/t。判『不显著负』：mean≥0 或 t>-2。"""
    v = [x for x in vals if x is not None]
    if not v:
        return {"n": 0, "mean": None, "se": None, "t": None}
    a = np.asarray(v, dtype=np.float64)
    m = float(a.mean())
    se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else None
    return {"n": len(v), "mean": round(m, 6), "se": round(se, 6) if se is not None else None,
            "t": round(m / se, 3) if se else None}


def strict_witness_js(life, seed_n, n=8):
    """独立见证 = 播种旧语料中的见证句（j < seed_n=教学起点；永不进任何 CE 训练/重放）。
    必须限定播种段：教学期交织句也可能落在见证哈希位，但它们被在线教过，不独立。
    跨觉 d_old 由 Sleeper 原样记（其 w_old 可含教过的交织句，只作参考）；
    判据用这里的严格独立集：学前/学后各量一次（Sleeper.measure 原样，句级标准误）。"""
    wit = [j for j in range(seed_n)
           if life.lib.source[j] in WORLD_SOURCES and is_witness(j, life.sleeper.wit_mod)]
    return wit[:: max(1, len(wit) // n)][:n]


RET_CONFIGS = [
    # (tag, lr, rounds, sleep_steps, clip) —— 必要对照非循环，单变量扫 lr（轮数/睡眠/交织全同）：
    # 上一轮 2e-4×8轮 无交织塌一半；首档同强度+修复包（分离交织与强度的贡献），再逐档减半。
    ("s2e4_r8", 2e-4, 8, 8, 1.0),
    ("s1e4_r8", 1e-4, 8, 8, 1.0),
    ("s5e5_r8", 5e-5, 8, 8, 1.0),
]
# 睡眠容量参数（Sleeper 文档口径，非新机制）：rep_len=64 控每段/见证上下文长度，
# wit_n=4 每觉新旧各≤4句见证（量两次=16次前向），meta_steps=0（库无数学episode，跳过扫描）。
RET_SLEEP_EXTRA = {"rep_len": 64, "wit_n": 4, "meta_steps": 0}


def stage_retention(configs=None, n_old=140, old_per_round=4, sleep_every=2):
    t0 = time.time()
    SNAP.mkdir(parents=True, exist_ok=True)
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    configs = configs or RET_CONFIGS
    res = {"design": "交织旧语料(clean_c真实中文句进库,源=世界) + Sleeper.consolidate抽全库年龄分桶复习"
                     " + 见证修复(旧语料占偶数j,世界源,永不进训练) + 强度扫描；三臂各从出生+同份旧语料感知；"
                     "判据=坏全降∧好不全降∧无恒1∧held-out保持≥0.9∧见证d_old不显著负",
           "corpus": {"file": str(CORPUS), "n_sent": n_old, "seed": 7,
                      "per_round": old_per_round, "head_lines": 400},
           "cases": [{"sit": s, "said": a, "good": g, "bad": b} for s, a, g, b in CASES],
           "sleep_every": sleep_every, "sleep_extra": RET_SLEEP_EXTRA,
           "configs": [dict(zip(("tag", "lr", "rounds", "sleep_steps", "clip"), c)) for c in configs],
           "configs_run": [], "arms_by_config": {}}
    R["feedback_retention"] = res
    # ---- 续跑对账：读上一份 retention json，参数逐字段一致才复用（不重跑已完成的） ----
    prev = {}
    if RET_OUT.exists():
        try:
            prev = json.load(open(RET_OUT, encoding="utf-8")).get("feedback_retention", {})
        except Exception:
            prev = {}
    same_base = (prev.get("corpus", {}).get("n_sent") == n_old
                 and prev.get("corpus", {}).get("seed") == 7
                 and prev.get("corpus", {}).get("head_lines") == 400
                 and prev.get("corpus", {}).get("per_round") == old_per_round
                 and prev.get("sleep_every") == sleep_every
                 and prev.get("sleep_extra") == RET_SLEEP_EXTRA
                 and prev.get("cases") == res["cases"])
    reuse_birth = bool(same_base and "birth_tendency" in prev and "birth_heldout" in prev
                       and (BIRTH_DIR / "life_state.pt").exists())
    if reuse_birth:
        before = res["birth_tendency"] = prev["birth_tendency"]
        base_heldout = res["birth_heldout"] = prev["birth_heldout"]
        voc = QwenLifeVocab()
        log("[ret] resume: reuse birth baseline (initial 未动，同一把尺)")
    else:
        # 出生基线：从 initial 加载（同一把尺，与 native_torch_feedback 同法）
        birth_life = make_life(seed=0, path=str(BIRTH_DIR))
        if not (BIRTH_DIR / "life_state.pt").exists():
            birth_life.save()
        voc = birth_life.v
        before = {s: tendency(birth_life.m, voc, s, a) for s, a, g, b in CASES}
        res["birth_tendency"] = before
        base_heldout = heldout_check(birth_life.m, voc)
        res["birth_heldout"] = base_heldout
        log("[ret] birth tendency:", {k: round(v, 6) for k, v in before.items()},
            "heldout:", base_heldout["top1_acc"])
        del birth_life; gc.collect()
    save()
    # 旧语料（一次抽取，各臂同一份；held-out 零重叠校验）。抽取只做分句+分词，无模型前向，
    # 续跑也重抽以拿到 teach 批的 ids，并核 tok_total 与上一份一致（同 seed 同文件头 ⇒ 同句集）。
    corpus = load_old_corpus(n_sent=n_old)
    held = json.load(open(ROOT / "reverse_35b" / "native_heldout_20261208.json", encoding="utf-8"))
    overlap = [c["text"] for c in corpus if any(c["text"].rstrip("。") in h["text"] for h in held)]
    res["corpus"]["heldout_overlap"] = overlap
    res["corpus"]["sample"] = [c["text"] for c in corpus[:8]]
    res["corpus"]["tok_total"] = sum(len(c["ids"]) for c in corpus)
    assert not overlap, f"旧语料与 held-out 重叠: {overlap[:3]}"
    # 教学交织只取非见证索引（见证句独立性）
    teach_pool = [i for i in range(len(corpus)) if not is_witness(i, 10)]
    res["corpus"]["teach_pool_n"] = len(teach_pool)
    log(f"[ret] corpus {len(corpus)} sents, {res['corpus']['tok_total']} toks, overlap=0, teach_pool={len(teach_pool)}")
    save()
    # 出生+旧语料感知快照（seed_old_corpus 全程 no_grad，权重仍=出生；三臂共享同一起点）
    seeded_dir = SNAP / "seeded"
    reuse_seeded = bool(same_base and reuse_birth and "witness_seed" in prev
                        and prev.get("corpus", {}).get("tok_total") == res["corpus"]["tok_total"]
                        and prev.get("corpus", {}).get("teach_pool_n") == len(teach_pool)
                        and (seeded_dir / "life_state.pt").exists()
                        and (seeded_dir / "weights.pt").exists())
    if reuse_seeded:
        res["witness_seed"] = prev["witness_seed"]
        wit0 = prev["witness_seed"]["js"]
        log(f"[ret] resume: reuse seeded snapshot (tok_total 一致，快照在盘) witnesses={len(wit0)}")
    else:
        seed_life = make_life(seed=0, path=str(BIRTH_DIR))
        wit0 = seed_old_corpus(seed_life, corpus)
        seed_life.path = str(seeded_dir)
        seed_life.save()
        res["witness_seed"] = {"n": len(wit0), "js": wit0,
                               "all_world": all(seed_life.lib.source[j] == V.SRC_WORLD for j in wit0)}
        log(f"[ret] seeded snapshot: lib_n={seed_life.lib.n} witnesses={len(wit0)}")
        del seed_life; gc.collect()
    save()
    # 已完成臂/档复用：同 tag 且 lr/rounds/sleep_steps/clip/sleep_every 逐字段一致；
    # 臂完成的标志 = 该臂 dict 已整体落盘（save 在每臂末尾）：有 ratio，学习臂另有 heldout_retention+indep_witness。
    reused_arms = {}
    if reuse_seeded:
        for tag, lr, rounds, sleep_steps, clip in configs:
            pc = prev.get("arms_by_config", {}).get(tag)
            if not pc or any(pc.get(k) != val for k, val in
                             (("lr", lr), ("rounds", rounds), ("sleep_steps", sleep_steps),
                              ("clip", clip), ("sleep_every", sleep_every))):
                continue
            keep = {kind: a for kind, a in pc.get("arms", {}).items()
                    if "ratio" in a and (kind == "none"
                                         or ("heldout_retention" in a and "indep_witness" in a))}
            if keep:
                res["arms_by_config"][tag] = {"tag": tag, "lr": lr, "rounds": rounds,
                                              "sleep_every": sleep_every, "sleep_steps": sleep_steps,
                                              "clip": clip, "arms": keep}
                if "verdict" in pc and len(keep) == 3:
                    res["arms_by_config"][tag]["verdict"] = pc["verdict"]
                res["configs_run"].append(tag)
                reused_arms[tag] = sorted(keep)
                log(f"[ret] resume: {tag} reuse completed arms {sorted(keep)}")
    if reuse_birth or reuse_seeded or reused_arms:
        res["resume"] = {"reused_birth": reuse_birth, "reused_seeded": reuse_seeded,
                         "reused_arms": reused_arms,
                         "note": "被误停进程的部分进度按参数逐字段核对后复用；未完成臂优先从臂内检查点"
                                 "(每觉后 arm_{tag}_{kind})续跑，无检查点才从 seeded 重跑"}
    save()
    best = None
    for tag, lr, rounds, sleep_steps, clip in configs:
        cfg_res = res["arms_by_config"].get(tag)
        if cfg_res is None:
            cfg_res = {"tag": tag, "lr": lr, "rounds": rounds, "sleep_every": sleep_every,
                       "sleep_steps": sleep_steps, "clip": clip, "arms": {}}
            res["arms_by_config"][tag] = cfg_res
        if tag not in res["configs_run"]:
            res["configs_run"].append(tag)
        for kind in ("good", "bad", "none"):
            if kind in cfg_res["arms"]:
                log(f"[ret {tag} {kind}] reuse completed arm (resume)")
                continue
            ta = time.time()
            # 臂内检查点：每觉后 Life.save 到 arm_{tag}_{kind}（含权重/库/ctx/rng/优化器/学前见证L0），
            # 误停后从最后完整觉续跑；判据口径不变（L0 仍是整臂学前那次测量）。
            ckpt_dir = SNAP / f"arm_{tag}_{kind}"
            ck_meta = ckpt_dir / "ret_ckpt.json"
            resume_r = 0
            L0 = None
            arm_seconds_prev = 0.0
            wit_js = None
            if kind != "none" and ck_meta.exists():
                try:
                    ck = json.load(open(ck_meta, encoding="utf-8"))
                    ok = (ck.get("lr") == lr and ck.get("rounds") == rounds
                          and ck.get("sleep_steps") == sleep_steps and ck.get("clip") == clip
                          and ck.get("sleep_every") == sleep_every
                          and ck.get("old_per_round") == old_per_round
                          and ck.get("n_old") == len(corpus)
                          and (ckpt_dir / "life_state.pt").exists())
                    if ok:
                        resume_r = int(ck["rounds_done"])
                        arm_seconds_prev = float(ck.get("seconds", 0.0))
                except Exception:
                    resume_r = 0
            life = make_arm_life(lr, sleep_steps, clip,
                                 path_dir=(ckpt_dir if resume_r else seeded_dir),
                                 extra=RET_SLEEP_EXTRA)
            arm = {"before": before, "witness_seed_n": len(wit0)}
            if kind != "none":
                wit_js = strict_witness_js(life, len(corpus))
                if resume_r:
                    L0 = torch.tensor(json.load(open(ck_meta, encoding="utf-8"))["L0"],
                                      dtype=torch.float64)
                    log(f"[ret {tag} {kind}] resume from checkpoint round {resume_r}/{rounds} "
                        f"(lib_n={life.lib.n}, sleeps={len(life.sleeper.log)})")
                else:
                    L0, _ = life.sleeper.measure(wit_js)   # 严格独立见证：学前
                for r in range(resume_r, rounds):
                    idxs = [teach_pool[(r * old_per_round + k) % len(teach_pool)] for k in range(old_per_round)]
                    batch = [corpus[i] for i in idxs]
                    teach_round_il(life, kind, batch)
                    if (r + 1) % sleep_every == 0:
                        life.sleep(n_replay=3)
                        rec = life.sleeper.log[-1] if life.sleeper.log else {}
                        log(f"[ret {tag} {kind}] round {r+1} sleep n={life.lib.n} "
                            f"d_new={rec.get('d_new')} d_old={rec.get('d_old')} "
                            f"({round(arm_seconds_prev + time.time()-ta)}s)")
                        life.path = str(ckpt_dir)
                        life.save()
                        life.path = str(LATEST_DIR)
                        ckpt_dir.mkdir(parents=True, exist_ok=True)
                        tmp = str(ck_meta) + ".tmp"
                        with open(tmp, "w", encoding="utf-8") as f:
                            json.dump({"rounds_done": r + 1, "lr": lr, "rounds": rounds,
                                       "sleep_steps": sleep_steps, "clip": clip,
                                       "sleep_every": sleep_every, "old_per_round": old_per_round,
                                       "n_old": len(corpus),
                                       "seconds": round(arm_seconds_prev + time.time() - ta, 1),
                                       "L0": [float(x) for x in L0]}, f)
                        os.replace(tmp, ck_meta)
            after = {s: tendency(life.m, voc, s, a) for s, a, g, b in CASES}
            ratio = {s: after[s] / max(before[s], 1e-12) for s in before}
            arm.update({"after": after, "ratio": ratio,
                        "seconds": round(arm_seconds_prev + time.time() - ta, 1),
                        "online_steps": life.online_steps, "lib_n": life.lib.n,
                        "sleeps": len(life.sleeper.log), "sleep_log": list(life.sleeper.log)})
            if kind != "none":
                arm["witness_d_new"] = [r.get("d_new") for r in life.sleeper.log]
                arm["witness_d_old"] = [r.get("d_old") for r in life.sleeper.log]
                arm["d_old_stats"] = _witness_stats(arm["witness_d_old"])
                # 严格独立见证（只播种旧语料，从未训练）：整段学前−学后，句级标准误
                L1, _ = life.sleeper.measure(wit_js)
                d = (L0 - L1).numpy()
                arm["indep_witness"] = {
                    "js": wit_js, "n": len(d),
                    "per_sent_d": [round(float(x), 6) for x in d],
                    "mean": round(float(d.mean()), 6) if len(d) else None,
                    "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 6) if len(d) > 1 else None}
                iw = arm["indep_witness"]
                iw["t"] = round(iw["mean"] / iw["se"], 3) if iw["se"] else None
                arm["heldout_after"] = heldout_check(life.m, voc)
                arm["heldout_retention"] = round(
                    arm["heldout_after"]["top1_acc"] / max(base_heldout["top1_acc"], 1e-9), 4)
                life.save()   # latest 滚动
            cfg_res["arms"][kind] = arm
            log(f"[ret {tag} {kind}] ratio " + ", ".join(f"{s}:{ratio[s]:.4g}" for s in ratio)
                + (f" ret={arm.get('heldout_retention')} d_old={arm.get('d_old_stats')}" if kind != "none" else "")
                + f" ({arm['seconds']}s)")
            save()
            del life; gc.collect()
        gb = cfg_res["arms"]["good"]["ratio"]; bb = cfg_res["arms"]["bad"]["ratio"]
        v = {"bad_all_decrease": all(x < 1.0 for x in bb.values()),
             "good_not_all_decrease": not all(x < 1.0 for x in gb.values()),
             "none_unchanged": all(abs(x - 1.0) < 1e-9 for x in cfg_res["arms"]["none"]["ratio"].values())}
        for kind in ("good", "bad"):
            a = cfg_res["arms"][kind]
            v[f"{kind}_heldout_retention"] = a["heldout_retention"]
            iw = a["indep_witness"]
            # 不显著负（严格独立见证，句级标准误）：均值≥0，或 t>-2；无见证判 False
            v[f"{kind}_d_old_ok"] = bool(iw["n"] and (iw["mean"] >= 0 or (iw["t"] is not None and iw["t"] > -2.0)))
        v["retention_ok"] = all(v[f"{k}_heldout_retention"] >= 0.9 for k in ("good", "bad"))
        v["witness_ok"] = all(v[f"{k}_d_old_ok"] for k in ("good", "bad"))
        v["all"] = (v["bad_all_decrease"] and v["good_not_all_decrease"] and v["none_unchanged"]
                    and v["retention_ok"] and v["witness_ok"])
        cfg_res["verdict"] = v
        log(f"[ret {tag}] verdict {v}")
        save()
        if v["all"] and best is None:
            best = cfg_res   # 从强到弱扫，第一个全过的即最强可用档
            log(f"[ret] config {tag} passes all criteria; stopping sweep (必要对照到平衡点即止)")
            break
    res["best_config"] = best["tag"] if best else None
    res["all_criteria_met"] = best is not None
    res["seconds"] = round(time.time() - t0, 1)
    res["private_gib_workset_gib"] = private_gib()
    res["snapshots"] = {"initial": str(BIRTH_DIR), "seeded": str(seeded_dir), "latest": str(LATEST_DIR),
                        "policy": "出生 initial 不动；seeded=出生+旧语料感知(权重仍出生,no_grad)；"
                                  "latest 滚动覆盖（每学习臂终点 Life.save），停在最后跑的学习臂终点"}
    res["honest_caveats"] = {
        "witness_independence": "判据见证=播种旧语料见证句(j<教学起点,源=世界)，永不进在线CE/睡眠重放"
                                "(教学交织句只取非见证索引；pick_replay/episode 的 keep 排除见证j)。"
                                "跨觉 d_old 账(Sleeper原样)的 w_old 可含教学期落在见证位的交织句，只作参考。",
        "first_sleep_d_old_null": "每臂首觉 w_old=[]（last_n=0 起）⇒ d_old=None 是 life 原语义，非缺陷；"
                                  "判据用学前/学后严格独立集测量，不依赖跨觉账。",
        "seed_no_grad": "播种旧语料走 life.feed(no_grad)，权重不动；旧语料的 CE 复习由睡眠抽全库承担，"
                        "在线交织旧句(每轮4句,非见证)提供新旧同觉复习的另一半。",
        "heldout_same_ruler": "held-out 与出生基线同一份文本同一把尺(top1下一词,134预测位)；"
                              "旧语料与 held-out 文本零重叠(启动时断言)。",
        "cost": "int8 专家 LRU700 在 256tok 窗下逐层全逐出(每层最多768键)，反量化为已知设计成本；"
                "睡眠容量参数 rep_len=64/wit_n=4/meta_steps=0 控预算，如实记。",
    }
    save()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["gate", "feedback", "retention", "all"])
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--sleep-every", type=int, default=4)
    ap.add_argument("--sleep-steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--configs", default="", help="retention 强度档 tag 逗号分隔（默认全扫）")
    ap.add_argument("--n-old", type=int, default=140)
    ap.add_argument("--old-per-round", type=int, default=4)
    args = ap.parse_args()
    if args.stage == "retention":
        if OUT.exists():
            try:
                prev = json.load(open(OUT, encoding="utf-8"))
                if "gate" in prev:
                    R["gate"] = prev["gate"]      # 对拍门证据溯源（同权重同公式已验）
            except Exception:
                pass
        cfgs = RET_CONFIGS
        if args.configs:
            want = args.configs.split(",")
            cfgs = [c for c in RET_CONFIGS if c[0] in want]
            assert cfgs, f"未知强度档: {args.configs}"
        stage_retention(configs=cfgs, n_old=args.n_old, old_per_round=args.old_per_round,
                        sleep_every=args.sleep_every if args.sleep_every != 4 else 2)
        R["done_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save()
        log("DONE ->", RET_OUT)
        return
    if OUT.exists():
        try:
            prev = json.load(open(OUT, encoding="utf-8"))
            for k in ("gate", "feedback"):
                if k in prev:
                    R[k] = prev[k]
        except Exception:
            pass
    if args.stage in ("gate", "all") and "gate" not in R:
        stage_gate()
    if args.stage in ("feedback", "all") and "feedback" not in R:
        stage_feedback(rounds=args.rounds, sleep_every=args.sleep_every,
                       sleep_steps=args.sleep_steps, lr=args.lr)
    R["done_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    log("DONE ->", OUT)


if __name__ == "__main__":
    main()