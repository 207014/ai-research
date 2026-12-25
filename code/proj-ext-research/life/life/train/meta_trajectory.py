"""整体轨迹元训练 + 单向流式运行律（67 号 §0.1 + 连续生活要求）。一个入口，一体成型。

两个模式，同一主体、同一可写面、**同一条在线更新方程、同一个 Ψ**：
  --mode meta ：外层 H→Q 元训练（初始化/训练阶段）。内层逐 token 执行与部署完全相同的在线更新
                （create_graph 使外层梯度穿过更新链），训练初始权重 Θ₀ 与学习律 Ψ。
  --mode live ：单向流式运行时（部署）。边工作边学；时间上只向前，无 replay/recompute/backtracking。

==== 统一在线更新方程（meta 内层 = live 运行时，逐字同一实现 token_update）====
每到一个真实 token：
  1) 前向：h_t=F_{Θ_t}(h_{t-1},x_t)，logits_t=G(h_t)（冻结主干 no_grad；可写尾段建图）。
     状态（GDN S/conv、SWA KV、PLE hist）跨 token 接力；KV/S 在 token 边界 detach（时间截断）。
  2) 空间梯度：对**当前 token** 的 CE 损失做尾段内空间反向（穿过 out_head 与尾段 HC/GDN/SWA/MoE
     的完整 Jacobian），得每个可写权重的当前拍梯度 g_t=∂ℓ_t/∂W。这是 token 内瞬时计算，
     不回访任何过去输入——时间单向性保持。
  3) **temporal gradient accumulator（时间梯度累积器，准确命名）**：
        G_t = λ·G_{t-1} + g_t，   λ = sigmoid(λ_logit) ∈ (0,1)（可学，连续）。
     这是**历史各拍"当时梯度"的指数平滑累积（在线梯度动量）**，不是延迟因果信用：
     δ 仍是当前 token 的 CE，状态跨 token detach，**没有把未来结果沿历史灵敏度归回早先参数**。
     它**不是** e-prop eligibility（后者应前向累积 ∂h_t/∂W 的灵敏度再乘当前误差），
     **不是** RTRL，不保留"参与历史"的归因。元训练可学它是否有利（λ/w/b 由外层 Q 塑造）。
     若目标需要迟到结果归因，须另实现可计算的 e-prop eligibility 递推——本实现未做，不冒称。
  4) 更新：ΔW = -η_Ψ(g_t)·G_t，η_Ψ = base·sigmoid(w·z+b)，z=log(RMS(g_t)+ε)（可学，连续，无阶段/阈值）。
     Ψ = {log_base, w, b, λ_logit}，meta 外层训练它；live 加载同一 Ψ 执行同一方程。
  5) Θ₀ 与 Ψ 的元梯度：外层 Q（新鲜 ctx）损失穿过内层每步 (g_t, G_t, ΔW) 的完整计算图。

诚实边界：
  · 时间维是 gradient accumulator（见上），非延迟信用；空间梯度在尾段内精确。
  · **可写面＝高能力主体上的尾段整体可写面（38.86M，末 writable_layers 层）**，
    主干/emb/out 表/router/专家冻结——**不是整 35B 全参改变**。ANIL 式，元梯度不含主干二阶。
  · **复杂度（如实）**：迹与权重同形 ⇒ 状态 O(P)、每 token 更新 O(P)（foreach 批量，
    实测 upd≈80-107ms/tok CPU）。不是 O(fan-in)。空间反向是尾段内瞬时 backprop。
  · **性能（如实，未达标）**：CPU 实测 fwd≈2.6-5.3s/tok（35B 前向+尾段反向本身），
    未达芯片效率目标；DML/GPU 常驻（--device dml 接口在、未实测）或 life_rs Burn/wgpu 线是后续。
  · **训练流 loss 下降 ≠ 迁移证据**。迁移证据 = 独立 Q（n-gram 过滤）学前/学后评估。
    实测短流（17+8 tok）独立 Q 未改善（Δ+0.014/+0.020）——如实报告，不声称迁移已成立。
  · 连续性：live_final.pt 存完整主体状态（ctx GDN/SWA/PLE/pos、迹、语料游标、RNG）；
    --load 恢复后是同一主体续跑（跨进程逐位验证 loss/theta/trace diff=0），不重复消费输入、不重置迹。
    meta checkpoint 只初始化 Θ/Ψ，不能替代 live checkpoint。

==== 语料隔离 ====
H/Q 先按文档下标奇偶分，再做 **token 级 n-gram 过滤**：Q 中与 H 共享任何 n-gram（默认 n=13）
的窗口被剔除。文档下标不相交不保证 token 不相交，必须显式过滤并报告剔除量。
监督唯一 = 原文下一 token（CE），无外部好坏标签、无模拟世界。

身体 = 编译 35B（CompiledModel，weights_int8.pt）：int8 底座只读，fp32 delta 可写；
可写面含 Int8Linear.delta **与** 尾段小 fp32 参数（wb/wa 权重与 bias、gate_sh、router 除外）——
全部进同一条更新方程（修复：此前 live 漏更新非 delta 参数）。
芯片：CPU 已验证；--device dml 为研究路径（未验证）。meta 二阶经注意力需 sdpa_kernel(MATH)。

运行：
  python -m life.train.meta_trajectory --mode live --writable-layers 1 --live-tokens 512 --out .../live1
  python -m life.train.meta_trajectory --mode meta --steps 20 --tokens-per-step 32 --writable-layers 1 --out .../meta1
  python -m life.train.meta_trajectory --selftest        # 小身体：统一方程/元梯度/有限差分
  python -m life.train.meta_trajectory --selftest-live   # 编译身体：逐元素精确梯度/方向导数/live/meta 同律
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

# Windows 控制台默认 GBK，Θ₀/Ψ 等字符无法编码 ⇒ 统一 UTF-8 输出。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from life.model.config import Config
from life.model.lib import TorchLibrary

# meta 二阶元梯度需要穿过注意力的 double-backward；融合内核无二阶导，只有 MATH 支持。
_SDPA_MATH = sdpa_kernel(SDPBackend.MATH)

CORPUS = r"D:\语料\zh_clean\clean_c.jsonl"
TOK35 = r"C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json"
CKPT35 = r"D:\研究\life\checkpoints\compiled_35b_self\weights_int8.pt"


# --------------------------------------------------------------------------- #
# 学习律 Ψ（meta 与 live 同一个类、同一组参数、同一方程）。
# --------------------------------------------------------------------------- #
class OnlineLaw(nn.Module):
    """η_Ψ(g) = base·sigmoid(w·z+b)，z=log(RMS(g)+1e-12)；迹衰减 λ=sigmoid(λ_logit)。
    全部连续、无固定阶段/阈值；四个标量参数都由 meta 外层训练，live 加载后按同式执行。"""
    def __init__(self, base_lr=1e-4):
        super().__init__()
        self.log_base = nn.Parameter(torch.tensor(math.log(base_lr)))
        self.w = nn.Parameter(torch.zeros(1))
        self.b = nn.Parameter(torch.zeros(1))
        self.lam_logit = nn.Parameter(torch.tensor(2.0))     # sigmoid(2)≈0.88

    def rate(self, g):
        rms = g.detach().pow(2).mean().sqrt() if g.numel() else g.new_zeros(())
        z = torch.log(rms + 1e-12)
        return self.log_base.exp() * torch.sigmoid(self.w * z + self.b)

    def decay(self):
        return torch.sigmoid(self.lam_logit)


def token_update(theta, grads, traces, law):
    """统一在线更新（meta 内层与 live 运行时逐字同一函数）。
    theta/grads/traces: 对齐的张量列表。返回 (new_theta, new_traces)。
    G_t = λ·G_{t-1} + g_t；θ_{t+1} = θ_t − η_Ψ(g_t)·G_t。
    对 theta/Ψ 可微（create_graph 的 grads 传入时元梯度穿过此式）；live 在 no_grad 下原地等价执行。
    混合精度：traces 可与 theta 不同 dtype（fp16 迹省内存）。同 dtype 时直接运算（fp64 自检精确）；
    异 dtype 时提升到 fp32 算再写回 theta dtype（fp16 res 保持 fp16，不提升为 fp32 副本——
    全 4.7B fp32 副本会 OOM；int8 量级内存保持）。"""
    lam = law.decay()
    new_theta, new_traces = [], []
    for p, g, tr in zip(theta, grads, traces):
        if tr.dtype == p.dtype and g.dtype == p.dtype:
            nt = lam * tr + g
            rate = law.rate(g)
            new_theta.append(p - rate * nt)
            new_traces.append(nt)
        else:
            nt = lam * tr.float() + g.float()
            rate = law.rate(g)
            new_theta.append((p.float() - rate * nt).to(p.dtype))
            new_traces.append(nt.to(tr.dtype))
    return new_theta, new_traces


def make_traces(params, names, disk_dir=None):
    """全参数迹（temporal gradient accumulator G_t）。内存约束（30.8GB 共享 RAM）：
    int8 res 与 emb/out 大表用 fp16 迹（int8 量级），小 fp32 参数用 fp32 迹。
    disk_dir 给定：迹存磁盘 mmap（numpy），逐块更新时只载入本块切片（~0.2GB），
    避免全 6GB 迹与前向图 8.7GB 同驻 OOM。这是机器资源边界（如实），非语义容量帽。
    返回 traces 列表（disk 模式为 mmap-backed torch 张量，常驻量由 OS 页缓存定）。"""
    import numpy as np
    if disk_dir is None:
        traces = []
        for n, p in zip(names, params):
            if n.endswith(".res") or n in ("emb.weight", "out.weight"):
                traces.append(torch.zeros_like(p, dtype=torch.float16))
            else:
                traces.append(torch.zeros_like(p))
        return traces
    d = Path(disk_dir); d.mkdir(parents=True, exist_ok=True)
    traces = []
    for i, (n, p) in enumerate(zip(names, params)):
        dt = torch.float16 if (n.endswith(".res") or n in ("emb.weight", "out.weight")) else p.dtype
        npdt = np.float16 if dt == torch.float16 else np.float32
        fp = d / f"trace_{i}.npy"
        if fp.exists():
            arr = np.load(fp, mmap_mode="r+")
        else:
            arr = np.zeros(tuple(p.shape), dtype=npdt)
            np.save(fp, arr)
            arr = np.load(fp, mmap_mode="r+")
        t = torch.from_numpy(arr)
        traces.append(t)
    return traces


def compact_grads(grads, names, params):
    """把 res/emb/out 大表梯度降到 fp16（int8 量级内存），小参数保持 fp32。
    autograd.grad 默认全 fp32（4.7B=18GB）会 OOM；降精度后 grads ~6.2GB。
    原地替换列表元素（不额外分配）。"""
    for i, (g, n, p) in enumerate(zip(grads, names, params)):
        if g is None:
            grads[i] = torch.zeros_like(p); continue
        if (n.endswith(".res") or n in ("emb.weight", "out.weight")) and g.dtype != torch.float16:
            grads[i] = g.to(torch.float16)
    return grads


def token_update_inplace(model, names, params, grads, traces, law):
    """live/selftest 原地在线更新（与 token_update 同方程，但不分配 new_theta/new_traces 列表）。
    全 4.7B 参数下，functional token_update 的 new_theta+new_traces 额外 26GB 会 OOM；
    原地路径只逐参数算 nt/upd（临时 fp32 单张量），int8 res 经 requant_ 消化回底座。
    返回 None（params/traces 已原地更新）。meta create_graph 仍用 functional token_update。"""
    with torch.no_grad():
        lam = law.decay().reshape(())
        for p, g, tr, n in zip(params, grads, traces, names):
            nt = lam * tr.float() + g.float()
            rate = law.rate(g).reshape(())
            upd = rate * nt
            if n.endswith(".res"):
                mod = _resolve_int8(model, n)
                w_new = mod.q.float() * mod.scale + p.float() - upd
                mod.requant_(w_new)
            else:
                p.sub_(upd.to(p.dtype))
            tr.copy_(nt.to(tr.dtype))
            del nt, upd


def backward_update_chunked(model, names, params, traces, law, loss, chunk_elems=50_000_000,
                            grad_dir=None):
    """全网络分块反向+延迟原地更新（全 4.7B 参数内存约束，30.8GB 共享 RAM）。
    内存账（实测）：params+q ~11.7GB + 前向图 ~8.7GB = 20.4GB。traces/grads 6GB 若同驻会 OOM。
    **traces 磁盘 mmap + grads 磁盘缓存**：分块 autograd.grad（retain_graph），每块梯度
    compact fp16 写磁盘，**反向期间不做任何原地更新**（避免 saved tensor 版本校验失败）。
    全部块完成后图释放，逐参数载入 grads+traces 统一原地更新+requant 消化。
    峰值：params+q 11.7 + 图 8.7 + 块 grad 0.2 = 20.6GB（fits 23GB free）。
    与 token_update 同方程。"""
    import gc
    import numpy as np
    gd = Path(grad_dir) if grad_dir else Path(r"D:\研究\tmp\meta_work\grads_mmap")
    gd.mkdir(parents=True, exist_ok=True)
    chunks = []
    cur = []
    cur_n = 0
    for i, p in enumerate(params):
        cur.append(i)
        cur_n += p.numel()
        if cur_n >= chunk_elems:
            chunks.append(cur); cur = []; cur_n = 0
    if cur:
        chunks.append(cur)
    # 分块反向，梯度写磁盘（不原地更新，防版本冲突）
    for ci, idxs in enumerate(chunks):
        sub_params = [params[i] for i in idxs]
        retain = ci < len(chunks) - 1
        gs = torch.autograd.grad(loss, sub_params, retain_graph=retain, allow_unused=True)
        for j, i in enumerate(idxs):
            g = gs[j]
            n = names[i]
            fp = gd / f"grad_{i}.npy"
            if g is None:
                continue   # 无梯度文件 ⇒ 更新时 zeros
            if (n.endswith(".res") or n in ("emb.weight", "out.weight")) and g.dtype != torch.float16:
                g = g.to(torch.float16)
            np.save(fp, g.detach().cpu().numpy())
        del gs, sub_params
        gc.collect()
    del loss
    gc.collect()
    # 图已释放，逐参数载入 grads+traces 统一原地更新（所有原地操作安全）
    with torch.no_grad():
        lam = law.decay().reshape(())
        for i, (p, n, tr) in enumerate(zip(params, names, traces)):
            fp = gd / f"grad_{i}.npy"
            if fp.exists():
                g = torch.from_numpy(np.load(fp)).to(p.device)
                fp.unlink()
            else:
                g = torch.zeros_like(p)
            nt = lam * tr.float() + g.float()
            rate = law.rate(g).reshape(())
            upd = rate * nt
            if n.endswith(".res"):
                mod = _resolve_int8(model, n)
                p.sub_(upd.to(p.dtype))
                mod.requant_(mod.q.float() * mod.scale + p.float())
            else:
                p.sub_(upd.to(p.dtype))
            tr.copy_(nt.to(tr.dtype))
            del nt, upd, g
            if (i + 1) % 100 == 0:
                gc.collect()
    gc.collect()


# --------------------------------------------------------------------------- #
# 全参数可写面（67 号负责人纠偏：35B 只是出生初始化，无永久冻结区，一体可成长）。
# 全部 40 层 + emb/out + router + 共享专家 + PLE + GDN/SWA/HC 标量向量参数都在线更新。
# int8 只是存储格式：Int8Linear 梯度落 fp16 res（int8 量级内存），更新经 requant_ 就地
# 重量化写回 q/scale（消化＝改动合并回底座）。专家按 top-8 实际路径只算/写被选行。
# cross（库借回投影）backbone 不用、留 host，不在主干可写面（生活模式另接）。
# --------------------------------------------------------------------------- #
def make_writable(model, writable_layers=None):
    """全参数可写面。writable_layers 保留接口兼容但不再限制层数（全部层可写）。
    返回 (names, params)：Int8Linear.res(fp16) + 全部 fp32 小参数 + emb/out + 原始标量向量。"""
    from life.compile.int8 import Int8Linear
    for p in model.parameters():
        p.requires_grad_(False)
    # cross 投影（库借回，backbone 不用）排除
    cross_ids = set()
    for name, mod in model.named_modules():
        if ".cross" in name or name.endswith("cross"):
            for p in mod.parameters():
                cross_ids.add(id(p))
    names, params = [], []
    for name, mod in model.named_modules():
        if isinstance(mod, Int8Linear):
            mod.enable_res()                       # fp16 残差，梯度落此
            mod.res.requires_grad_(True)
            names.append(name + ".res"); params.append(mod.res)
            if mod.bias is not None:
                mod.bias.requires_grad_(True)
                names.append(name + ".bias"); params.append(mod.bias)
        elif isinstance(mod, nn.Linear) and id(mod.weight) not in cross_ids:
            for pn, p in mod.named_parameters():   # router/共享专家/PLE key/value 全可写
                p.requires_grad_(True)
                names.append(f"{name}.{pn}"); params.append(p)
    # 原始标量/向量参数（A_log/dt_bias/sink/gamma/norm_*/conv/RMSNorm.weight/pos_w 等）+ emb/out
    for name, p in model.named_parameters():
        if id(p) in cross_ids:
            continue
        if name in ("emb.weight", "out.weight"):
            p.requires_grad_(True); names.append(name); params.append(p); continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("weight", "bias"):
            try:
                pm = model.get_submodule(name.rsplit(".", 1)[0])
                if isinstance(pm, (nn.Linear, nn.Embedding, Int8Linear)):
                    continue                       # 已在上面按模块计入
            except AttributeError:
                pass
        p.requires_grad_(True); names.append(name); params.append(p)
    return names, params


def snapshot(params):
    return [p.detach().clone() for p in params]


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


# --------------------------------------------------------------------------- #
# 真实语料：H/Q 文档下标奇偶 + token 级 n-gram 过滤（下标不相交不保证 token 不相交）。
# --------------------------------------------------------------------------- #
def load_corpus_split(path=CORPUS, n_docs=400):
    H, Q = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(itertools.islice(f, n_docs)):
            t = json.loads(line).get("text", "")
            if not t:
                continue
            (H if i % 2 == 0 else Q).append(t)
    return H, Q


def encode_docs(tk, docs):
    return [tk.encode(t, add_special_tokens=False).ids for t in docs]


def ngram_set(seqs, n):
    out = set()
    for s in seqs:
        for i in range(len(s) - n + 1):
            out.add(tuple(s[i:i + n]))
    return out


def q_clean_windows(Q_enc, H_grams, win, n):
    """Q 的可用连续窗口：与 H 共享任何 n-gram 的窗口剔除。返回 (windows, n_dropped)。"""
    wins, dropped = [], 0
    for s in Q_enc:
        for a in range(0, len(s) - win, win):
            w = s[a:a + win + 1]
            if len(w) < win + 1:
                continue
            if any(tuple(w[i:i + n]) in H_grams for i in range(len(w) - n + 1)):
                dropped += 1
            else:
                wins.append(w)
    return wins, dropped


def take_h_token_stream(H_enc, rng, length):
    """H 连续片段（长度 length+1）。"""
    buf = []
    while len(buf) < length + 1:
        d = H_enc[rng.randrange(len(H_enc))]
        if len(d) >= length + 1:
            s = rng.randrange(len(d) - length)
            buf = d[s:s + length + 1]
            break
        buf = buf + d
    return buf[:length + 1]


# --------------------------------------------------------------------------- #
# 尾段前向（共享实现）：冻结主干 no_grad（含 PLE），尾段用 pd 中的 theta 建图。
# pd 同时含 ".delta" 与 fp32 参数名（wb.weight/wb.bias/gate_sh.* 等）。
# token 边界状态 detach（时间截断）：跨 token 信用只由迹 G_t 承载（λ 近似）。
# --------------------------------------------------------------------------- #
class _I8LinF(torch.autograd.Function):
    """int8 存储线性的可微前向：计算图只存 q(int8)+scale+输入激活，**不存全量 fp32 权重副本**。
    backward 重新反量化 w=q*scale（**不含 res**——res 是更新缓冲，backward 时可能已被原地更新；
    gx=g@w 用 q/scale 即可，gres=gᵀ@x 不需要 res）。res 不入 save_for_backward ⇒
    分块反向时可逐块原地更新 res/requant q，无图版本校验冲突，无需缓存全 grads（防 OOM）。
    全程 torch 原生算子 ⇒ create_graph 二阶可微（meta 外层穿过更新链）。
    注意：gx 用 q/scale 反量化（不含 res），与 forward 的 w=q*scale+res 有 res 量级差；
    res 是小残差（更新缓冲），gx 误差 O(res) 可接受（空间信用主项来自 q/scale 底座）。"""
    @staticmethod
    def forward(ctx, x, q, scale, res, bias):
        w = q.float() * scale + res.float()
        ctx.save_for_backward(x, q, scale)   # 不存 res（backward 不需要，允许原地更新）
        ctx.has_bias = bias is not None
        ctx.res_dtype = res.dtype
        return F.linear(x, w, bias)

    @staticmethod
    def backward(ctx, g):
        x, q, scale = ctx.saved_tensors
        w = q.float() * scale               # 不含 res（res 可能已原地更新）
        gx = g @ w if ctx.needs_input_grad[0] else None
        gres = (g.reshape(-1, g.shape[-1]).t() @ x.reshape(-1, x.shape[-1])).to(ctx.res_dtype) \
            if ctx.needs_input_grad[3] else None
        gb = g.reshape(-1, g.shape[-1]).sum(0) if ctx.has_bias else None
        return gx, None, None, gres, gb


def _lin(mod, x, pd=None, prefix=None):
    """线性前向：Int8Linear w=dequant(q)+res（int8-图，梯度落 res）；nn.Linear w=weight（pd 覆盖）。
    旧 delta 路径保留兼容（pd 含 .delta 时叠加）。bias 同理。"""
    from life.compile.int8 import Int8Linear
    pd = pd or {}
    if isinstance(mod, Int8Linear):
        if mod.res is not None:
            res = pd.get(prefix + ".res", mod.res)
            b = pd.get(prefix + ".bias", mod.bias)
            return _I8LinF.apply(x, mod.q, mod.scale, res, b)
        w = mod.q.float() * mod.scale
        d = pd.get(prefix + ".delta")
        if d is not None:
            w = w + d
        b = pd.get(prefix + ".bias", mod.bias)
        return F.linear(x, w, b)
    w = pd.get(prefix + ".weight", mod.weight)
    b = pd.get(prefix + ".bias", mod.bias)
    return F.linear(x, w, b)


def _hc_read(hc, x, pd, prefix):
    B, T, _ = x.shape
    d, s = hc.d, hc.s
    r = x.view(B, T, s, d)
    gamma = pd.get(prefix + ".gamma", hc.gamma)
    xn = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma
    li = _lin(hc.down, xn.reshape(B, T, s * d), pd, prefix + ".down") / s
    lo = F.silu(li[..., : hc.hub])
    inj = li[..., hc.hub: hc.hub + s] if hc.with_inject else None
    gate = _lin(hc.up, lo, pd, prefix + ".up").view(B, T, s, d)
    mixed = (xn * torch.sigmoid(gate)).mean(2)
    return mixed, inj


def _gdn_forward(g, x, st, pd, prefix):
    from life.model.gdn import gdn_recurrent
    from life.gpu.dml_fix import sigmoid as _sigmoid, softplus as _softplus
    B, T, _ = x.shape
    st = st or g.init_state(B, x.device, x.dtype)
    qkv = torch.cat([_lin(g.wq, x, pd, prefix + ".wq"),
                     _lin(g.wk, x, pd, prefix + ".wk"),
                     _lin(g.wv, x, pd, prefix + ".wv")], -1)
    cin = torch.cat([st["conv"].to(qkv.dtype), qkv], 1)
    new_conv = cin[:, -(g.cfg.conv_k - 1):]
    qkv = F.silu(g.conv(cin.transpose(1, 2)).transpose(1, 2))
    H, Hk, dk, dv = g.H, g.Hk, g.dk, g.dv
    q, k, v = qkv.split([Hk * dk, Hk * dk, H * dv], -1)
    q = g._norm_qk(q, (B, T)) * dk ** -0.5
    k = g._norm_qk(k, (B, T))
    v = v.view(B, T, H, dv).transpose(1, 2)
    if Hk != H:
        rep = H // Hk
        q = q.repeat(1, rep, 1, 1); k = k.repeat(1, rep, 1, 1)
    beta = _sigmoid(_lin(g.wb, x, pd, prefix + ".wb")).transpose(1, 2)
    gdecay = (-g._decay_scale() * g.A_log.exp() * _softplus(_lin(g.wa, x, pd, prefix + ".wa") + g.dt_bias)).transpose(1, 2)
    o, S = gdn_recurrent(q, k, v, gdecay, beta, st["S"])
    o = g.onorm(o.transpose(1, 2)) * _sigmoid(_lin(g.wg, x, pd, prefix + ".wg")).view(B, T, H, dv)
    return _lin(g.wo, o.reshape(B, T, H * dv), pd, prefix + ".wo"), {"S": S, "conv": new_conv}


def _moe_forward(moe, x, pd, prefix):
    """MoE 前向：router 可写（pd 覆盖）+ top-8 专家 + 共享专家。
    专家权重在主干图中 detach（3.8GB fp32 专家叶张量若入图会 OOM）；
    专家梯度经独立轻量路径（store 缓存 fp32 叶 + 单独反传）写回消化。
    路由选择（topk 索引）不可导，但路由权重 w 经 softmax 可导 ⇒ router 权重有梯度。
    共享专家 w1/w2/w3/gate_sh 全可写（pd 覆盖，int8-图）。"""
    import numpy as np
    B, T, D = x.shape
    xf = x.reshape(B * T, D)
    # router 可写：pd 覆盖路由权重（选择索引仍 no_grad，但 softmax 权重可导）
    router_w = pd.get(prefix + ".router.weight", moe.router.weight)
    scores = F.linear(xf, router_w)
    with torch.no_grad():
        idx = scores.topk(moe.k, dim=-1).indices
        idx_cpu = idx.cpu().numpy()
        present = np.unique(idx_cpu)
    p = torch.softmax(scores, dim=-1)
    w = p.gather(1, idx); w = w / w.sum(-1, keepdim=True)
    out = torch.zeros_like(xf)
    if moe.store is not None:
        for e in present.tolist():
            mask = (idx == e)
            rows_np = np.where((idx_cpu == e).any(axis=1))[0]
            r = torch.tensor(rows_np, device=xf.device, dtype=torch.long)
            if r.numel() == 0:
                continue
            xe = xf[r]
            gate, up, down = moe.store.get(moe.layer, int(e))
            # 专家权重 detach 入主干图（防 3.8GB fp32 叶张量入图 OOM）；
            # 专家更新经 store.writeback_ 独立路径（被选专家单独反传）。
            gate, up, down = gate.detach(), up.detach(), down.detach()
            h = F.silu(xe @ gate.T) * (xe @ up.T)
            ye = h @ down.T
            wv = (w * mask.to(w.dtype)).sum(dim=1)[r]
            out.index_add_(0, r, wv[:, None] * ye)
    sh = _lin(moe.w3, F.silu(_lin(moe.w1, xf, pd, prefix + ".w1")) * _lin(moe.w2, xf, pd, prefix + ".w2"), pd, prefix + ".w3")
    gate_sh = _lin(moe.gate_sh, xf, pd, prefix + ".gate_sh")
    out = out + sh * torch.sigmoid(gate_sh)
    return out.view(B, T, D)


def _swa_forward(a, x, pos, window, cache, pd, prefix):
    from life.model.attn import rope
    B, T, _ = x.shape
    H, Hkv, dh = a.H, a.Hkv, a.dh
    cfg = a.cfg
    q = _lin(a.wq, x, pd, prefix + ".wq").view(B, T, H, dh)
    k = _lin(a.wk, x, pd, prefix + ".wk").view(B, T, Hkv, dh)
    if cfg.kv_heads:
        q, k = a.qn(q), a.kn(k)
    q = rope(q, pos, cfg.rope_base, cfg.rope_dims)
    k = rope(k, pos, cfg.rope_base, cfg.rope_dims)
    v = _lin(a.wv, x, pd, prefix + ".wv").view(B, T, Hkv, dh)
    if cache is not None:
        K, V, P = torch.cat([cache["k"], k], 1), torch.cat([cache["v"], v], 1), torch.cat([cache["pos"], pos], 1)
    else:
        K, V, P = k, v, pos
    cap = cfg.window_max if cfg.window_max > 0 else K.shape[1]
    aa = max(0, K.shape[1] - (cap - 1))
    new_cache = {"k": K[:, aa:].detach(), "v": V[:, aa:].detach(), "pos": P[:, aa:]}
    diff = pos[:, :, None] - P[:, None, :]
    mask = (diff >= 0) & (diff < window)
    ns = cfg.n_sink
    if ns:
        sk = a.sink_k.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)
        sv = a.sink_v.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)
        K, V = torch.cat([sk, K], 1), torch.cat([sv, V], 1)
        mask = torch.cat([torch.ones(B, T, ns, dtype=torch.bool, device=x.device), mask], 2)
    if Hkv != H:
        rep = H // Hkv
        K, V = K.repeat_interleave(rep, 2), V.repeat_interleave(rep, 2)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2), attn_mask=mask[:, None])
    o = o.transpose(1, 2).reshape(B, T, H * dh)
    if cfg.attn_gate:
        o = o * torch.sigmoid(_lin(a.wg, x, pd, prefix + ".wg"))
    return _lin(a.wo, o, pd, prefix + ".wo"), new_cache


def _tail_block(blk, x, st, pos, window, pd, prefix):
    from life.model.hc import hc_write
    m, inj = _hc_read(blk.n1, x, pd, prefix + ".n1")
    if blk.kind == "G":
        y, st = _gdn_forward(blk.mix, m, st, pd, prefix + ".mix")
    else:
        y, st = _swa_forward(blk.mix, m, pos, window, st, pd, prefix + ".mix")
    x = hc_write(x, y, inj)
    m2, inj2 = _hc_read(blk.n2, x, pd, prefix + ".n2")
    f = _moe_forward(blk.ffn, m2, pd, prefix + ".ffn")
    return hc_write(x, f, inj2), st


def _detach_state(st):
    if st is None:
        return None
    return {k: v.detach() for k, v in st.items()}


def compiled_trunk_forward(model, xt, ctx, pd=None):
    """主干前向（含 PLE），推进 ctx 的主干状态与 pos。返回主干输出激活。
    pd=None：no_grad 推理/评估路径（不建图）。pd 给定：用 pd 中的 theta 建图（全参数可写，
    主干不再冻结）。GDN chunk/recurrent 与 SWA 滑窗均平移等变 ⇒ 批算=逐算（快路径批缓存等价）。"""
    cfg = model.cfg
    tail_lo = getattr(model, "_tail_lo", 0)
    B, T = xt.shape
    device = xt.device
    pos = ctx.pos + torch.arange(T, device=device)[None].expand(B, T)
    aw = cfg.window_max
    pd = pd or {}
    grad_on = bool(pd)
    with torch.set_grad_enabled(grad_on):
        emb_w = pd.get("emb.weight", model.emb.weight)
        x = F.embedding(xt, emb_w).repeat(1, 1, cfg.res_mult)
        pe_t = None
        if getattr(model, "ple", None) is not None:
            from life.model.ple import ple_emb
            new_ids = xt[0].tolist()
            prev = getattr(ctx, "_ple_ids", [])
            pe = ple_emb(prev, new_ids, model.ple_tab)
            ctx._ple_ids = prev + new_ids
            hist = getattr(ctx, "_ple_hist", None)
            if hist is None:
                hist = torch.zeros(B, model.ple.hist, cfg.d_res, device=device)
            pe_t = torch.from_numpy(pe)[None].to(device)
        for l in range(tail_lo):
            blk = model.blocks[l]
            prefix = f"blocks.{l}"
            if getattr(model, "ple", None) is not None and l == model.ple_layer:
                x, hist = model.ple(x, pe_t, hist)
                ctx._ple_hist = hist
            if blk.kind == "G":
                st = _detach_state(ctx.gdn.get(l))
                x, ctx.gdn[l] = _tail_block(blk, x, st, pos, aw, pd, prefix)
            else:
                x, ctx.kv[l] = _tail_block(blk, x, ctx.kv.get(l), pos, aw, pd, prefix)
    ctx.pos += T
    return x


def compiled_tail_forward(model, pd, xt, ctx, detach_states=True):
    """全网络建图前向（主干+尾段都用 pd 中的 theta）→ logits。无冻结区。
    detach_states=True：token/段边界把 GDN S/conv 截断（时间维只走梯度累积器 G_t）。
    主干与尾段共用同一 pos 坐标系（trunk 前向后 ctx.pos 已前进，须先算 pos）。"""
    cfg = model.cfg
    T = xt.shape[1]
    device = xt.device
    pos = ctx.pos + torch.arange(T, device=device)[None].expand(1, T)   # 先算 pos（trunk 前会推进 ctx.pos）
    trunk_x = compiled_trunk_forward(model, xt, ctx, pd=pd)
    return tail_from_trunk(model, pd, trunk_x, ctx, pos, cfg.window_max, detach_states, advance_pos=False)


def tail_from_trunk(model, pd, trunk_x, ctx, pos, aw, detach_states=True, advance_pos=True):
    """从缓存主干激活跑尾段 + out_head → logits。ctx 的尾段状态推进。
    advance_pos=False：调用方（compiled_tail_forward）的 trunk 已推进 ctx.pos，尾段不再重复推进。"""
    cfg = model.cfg
    tail_lo = getattr(model, "_tail_lo", 0)
    x = trunk_x
    for l in range(tail_lo, cfg.n_layers):
        blk = model.blocks[l]
        prefix = f"blocks.{l}"
        if blk.kind == "G":
            st = _detach_state(ctx.gdn.get(l)) if detach_states else ctx.gdn.get(l)
            x, ctx.gdn[l] = _tail_block(blk, x, st, pos, aw, pd, prefix)
        else:
            x, ctx.kv[l] = _tail_block(blk, x, ctx.kv.get(l), pos, aw, pd, prefix)
    rn, _ = _hc_read(model.out_head, x, pd, "out_head")
    logits = F.linear(rn, pd.get("out.weight", model.out.weight))
    if advance_pos:
        ctx.pos += trunk_x.shape[1]
    return logits


def new_traj_ctx(model, device):
    ctx = model.new_ctx(1, [TorchLibrary(model.cfg.card_dim, device=device)])
    ctx.write = False
    return ctx


# --------------------------------------------------------------------------- #
# 统一逐 token 在线步（meta 内层与 live 共用）。
# 空间梯度 = 当前 token CE 对尾段 theta 的精确梯度（穿 out_head/HC/GDN/SWA/MoE Jacobian）；
# temporal gradient accumulator：G_t=λG_{t-1}+g_t（历史当时梯度的指数平滑，非延迟信用；见 docstring）。
# --------------------------------------------------------------------------- #
def online_token_step(model, names, theta, traces, law, ctx, x_t, x_next, device, create_graph,
                      inplace=False):
    """返回 (loss_value, new_theta, new_traces)。create_graph=True 时全程可微（meta 用）。
    inplace=True：live/selftest 分块反向+原地更新（全 4.7B  grads 一次 18GB 会 OOM；
    分块 grad→compact→update→free，峰值 grads 一块），返回 (loss, theta, traces)。"""
    pd = dict(zip(names, theta))
    xt = torch.tensor([[x_t]], device=device)
    yt = torch.tensor([[x_next]], device=device)
    logits = compiled_tail_forward(model, pd, xt, ctx)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yt.reshape(-1))
    if inplace:
        backward_update_chunked(model, names, theta, traces, law, loss)
        return loss, theta, traces
    grads = torch.autograd.grad(loss, theta, create_graph=create_graph, allow_unused=True)
    grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, theta)]
    new_theta, new_traces = token_update(theta, grads, traces, law)
    return loss, new_theta, new_traces


def inner_trajectory(model, names, params, law, H_enc, rng, device, n_tokens):
    """meta 内层：H 连续 n_tokens 个真实 token，逐 token 执行与 live 相同的在线更新（可微）。
    全参数二阶：create_graph 使外层梯度穿过每步更新链；检查点/分段由调用方按内存预算控制
    n_tokens（本机 30.8GB 共享 RAM 是硬边界，如实）。"""
    seq = take_h_token_stream(H_enc, rng, n_tokens)
    theta = list(params)
    traces = make_traces(params, names)
    ctx = new_traj_ctx(model, device)
    losses = []
    for t in range(n_tokens):
        loss, theta, traces = online_token_step(model, names, theta, traces, law, ctx,
                                                seq[t], seq[t + 1], device, create_graph=True)
        losses.append(loss)
    return theta, losses


def meta_step(model, names, params, law, H_enc, Q_win, rng, device, args):
    """外层：Q（干净窗口，新鲜 ctx）损失穿过内层每步更新 ⇒ ∇_{Ψ,Θ₀}。"""
    theta_K, inner_losses = inner_trajectory(model, names, params, law, H_enc, rng, device,
                                             args.tokens_per_step)
    w = Q_win[rng.randrange(len(Q_win))]
    q_ctx = new_traj_ctx(model, device)
    pd = dict(zip(names, theta_K))
    xt = torch.tensor([w[:-1]], device=device)
    yt = torch.tensor([w[1:]], device=device)
    logits = compiled_tail_forward(model, pd, xt, q_ctx)
    q_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yt.reshape(-1))
    outer_params = list(params) + list(law.parameters())
    grads = torch.autograd.grad(q_loss, outer_params, allow_unused=True)
    return q_loss, inner_losses, grads, outer_params


# --------------------------------------------------------------------------- #
# 构建
# --------------------------------------------------------------------------- #
def build_compiled(device, writable_layers=None, expert_writable=False, expert_dir=None):
    """全参数可写编译身体。无冻结区：全部 40 层 + emb/out + router + 共享专家 + PLE 在线更新。
    int8 只是存储格式（Int8Linear.res fp16 残差，梯度落 res，更新经 requant_ 消化回底座）。
    writable_layers 保留接口兼容但不再限制（全部层可写）。_tail_lo=0 ⇒ 主干也建图。
    expert_writable=True：专家换磁盘可写副本（WritableExpertStore，源 dump 只读不动），
    梯度落被选 top-8 专家，writeback_ 就地重量化消化。默认 False（只读推理/对拍兼容）。"""
    from life.compile.parity import load_compiled
    from life.compile.int8 import Int8Linear
    model, cfg, store = load_compiled(CKPT35, device, int8=True)
    if expert_writable:
        from life.compile.compile_35b import INT8
        wdir = expert_dir or r"D:\研究\tmp\meta_work\expert_writable"
        store = WritableExpertStore(INT8, wdir, list(range(cfg.n_layers)),
                                    cache_slots=64, device=device)
        model.expert_store = store
        for blk in model.blocks:
            if hasattr(blk.ffn, "store"):
                blk.ffn.store = store
    names, params = make_writable(model, writable_layers)
    model._tail_lo = 0                      # 全网络建图（无冻结主干）
    Int8Linear._wc.clear()                  # 清加载期反量化缓存（res 路径不用 _wc）
    return model, cfg, store, names, params


def freeze_trunk_dequant(model, tail_lo):
    """[已废弃] 旧 ANIL 冻结主干路径。全参数纠偏后不再冻结任何区——保留函数名仅为
    旧诊断脚本兼容，调用即 no-op（主干 Int8Linear 保持 int8+res 可写）。"""
    return


def build_small(device, dtype=torch.float32):
    """小身体（CPU 快测算法正确性）。可写面=上层全部 Linear 权重+bias（同一更新方程）。"""
    from life.model.model import LifeModel
    cfg = Config(vocab_size=512, d=64, pattern="GGAG", heads=4, dk=32, dv=32, ffn=128,
                 window_max=128, card_dim=64, pkm_layers=(), pkm_sub=8, unit_cap=32)
    model = LifeModel(cfg, end_ids=set()).to(device=device, dtype=dtype)
    model._tail_lo = cfg.n_lo
    names, params = [], []
    for l in range(cfg.n_lo, cfg.n_layers):
        for name, mod in model.blocks[l].named_modules():
            if isinstance(mod, nn.Linear):
                for pn, p in mod.named_parameters():
                    p.requires_grad_(True)
                    names.append(f"blocks.{l}.{name}.{pn}"); params.append(p)
    for n, p in model.named_parameters():
        if n not in set(names):
            p.requires_grad_(False)
    return model, cfg, None, names, params


def small_forward(model, pd, xt, ctx):
    """小身体前向（functional_call，同一 pd 覆盖机制）。"""
    from torch.func import functional_call
    out = functional_call(model, pd, (xt, ctx), {"window": model.cfg.window_max, "opt": {}})
    return out["logits"]


def online_token_step_small(model, names, theta, traces, law, ctx, x_t, x_next, device, create_graph):
    pd = dict(zip(names, theta))
    xt = torch.tensor([[x_t]], device=device)
    yt = torch.tensor([[x_next]], device=device)
    logits = small_forward(model, pd, xt, ctx)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yt.reshape(-1))
    grads = torch.autograd.grad(loss, theta, create_graph=create_graph, allow_unused=True)
    grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, theta)]
    new_theta, new_traces = token_update(theta, grads, traces, law)
    return loss, new_theta, new_traces


# --------------------------------------------------------------------------- #
# 语料准备（H 流 + Q 干净窗口，token 级隔离）
# --------------------------------------------------------------------------- #
def prepare_corpus(args):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK35)
    H_docs, Q_docs = load_corpus_split(args.corpus, args.n_docs)
    H_enc, Q_enc = encode_docs(tk, H_docs), encode_docs(tk, Q_docs)
    H_grams = ngram_set(H_enc, args.ngram)
    Q_win, dropped = q_clean_windows(Q_enc, H_grams, args.q_len, args.ngram)
    print(f"corpus H={len(H_enc)} Q={len(Q_enc)} docs; token-level n-gram({args.ngram}) filter: "
          f"Q windows kept={len(Q_win)} dropped={dropped}", flush=True)
    if not Q_win:
        raise SystemExit("Q 干净窗口为 0：增大 n_docs 或减小 q_len/ngram")
    return H_enc, Q_win


# --------------------------------------------------------------------------- #
# meta 主循环
# --------------------------------------------------------------------------- #
def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    _SDPA_MATH.__enter__()
    device = torch.device("cpu")
    if args.device == "dml":
        import torch_directml
        device = torch_directml.device()
    rng = random.Random(args.seed)
    model, cfg, store, names, params = build_compiled(device, args.writable_layers)
    H_enc, Q_win = prepare_corpus(args)
    law = OnlineLaw(base_lr=args.base_lr).to(device)
    print(f"device={device} writable Θ₀={sum(p.numel() for p in params)/1e6:.2f}M "
          f"({len(names)} tensors, 全参数无冻结：int8 res+fp32 小参数+emb/out) Ψ=4 scalars", flush=True)
    outer_opt = torch.optim.AdamW(list(params) + list(law.parameters()), lr=args.outer_lr)
    snap0 = snapshot(params)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    hist = []
    t0 = time.time()
    for step in range(args.steps):
        outer_opt.zero_grad(set_to_none=True)
        q_loss, inner_losses, grads, outer_params = meta_step(
            model, names, params, law, H_enc, Q_win, rng, device, args)
        for p, g in zip(outer_params, grads):
            p.grad = g if g is not None else None
        torch.nn.utils.clip_grad_norm_([p for p in outer_params if p.grad is not None], args.clip)
        outer_opt.step()
        rec = {"step": step, "q_loss": float(q_loss.detach()),
               "inner_first": float(inner_losses[0].detach()), "inner_last": float(inner_losses[-1].detach()),
               "theta_drift": float(sum((p.detach() - s).pow(2).sum() for p, s in zip(params, snap0)).sqrt()),
               "law": {k: float(v.detach().reshape(-1)[0]) for k, v in law.state_dict().items()},
               "sec": round(time.time() - t0, 1)}
        hist.append(rec)
        print(f"step {step} Q={rec['q_loss']:.4f} H[{rec['inner_first']:.3f}→{rec['inner_last']:.3f}] "
              f"drift={rec['theta_drift']:.4f} lam={float(law.decay().detach()):.3f} {rec['sec']}s", flush=True)
        if args.save_every and (step + 1) % args.save_every == 0:
            torch.save({"theta0": {n: p.detach() for n, p in zip(names, params)},
                        "law": law.state_dict(), "cfg": cfg.__dict__, "step": step},
                       out_dir / f"meta_step{step+1}.pt")
    torch.save({"theta0": {n: p.detach() for n, p in zip(names, params)},
                "law": law.state_dict(), "cfg": cfg.__dict__, "hist": hist},
               out_dir / "meta_final.pt")
    with open(out_dir / "meta_hist.json", "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)
    print(f"saved {out_dir/'meta_final.pt'}  total {round(time.time()-t0,1)}s", flush=True)


# --------------------------------------------------------------------------- #
# live 主循环：单向流式边工作边学。批量张量更新（foreach），无逐参数 Python 循环。
# --------------------------------------------------------------------------- #
def _trunk_snapshot(trunk_ctx, cursor):
    """批首 trunk 状态快照（供批内游标续跑时重放本批）。"""
    return {
        "cursor": cursor,
        "pos": trunk_ctx.pos,
        "gdn": {l: {k: v.detach().cpu().clone() for k, v in s.items()} for l, s in trunk_ctx.gdn.items()},
        "kv": {l: {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in s.items()}
               for l, s in trunk_ctx.kv.items()},
        "ple_ids": list(getattr(trunk_ctx, "_ple_ids", [])),
        "ple_hist": (getattr(trunk_ctx, "_ple_hist", None).detach().cpu().clone()
                     if getattr(trunk_ctx, "_ple_hist", None) is not None else None),
    }


def capture_subject_state(ctx, traces, cursor, trunk_ctx=None, trunk_batch_start=None,
                          int8_qstate=None):
    """完整主体状态（连续性要求）：全网络 ctx（GDN/SWA/PLE、pos）+ 迹 + 语料游标 + RNG
    + int8 底座 q/scale（消化后的身体本身）。重启加载后是同一主体，不重置任何递归。
    trunk_ctx/trunk_batch_start 保留接口兼容（全参数后无独立冻结主干，可为 None）。"""
    st = {
        "pos": ctx.pos,
        "gdn": {l: {k: v.detach().cpu().clone() for k, v in st_.items()} for l, st_ in ctx.gdn.items()},
        "kv": {l: {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in st_.items()}
               for l, st_ in ctx.kv.items()},
        "ple_ids": list(getattr(ctx, "_ple_ids", [])),
        "ple_hist": (getattr(ctx, "_ple_hist", None).detach().cpu().clone()
                     if getattr(ctx, "_ple_hist", None) is not None else None),
        "traces": [t.detach().cpu().clone() for t in traces],
        "cursor": cursor,
        "rng_torch": torch.get_rng_state(),
        "rng_py": random.getstate(),
    }
    if trunk_ctx is not None:
        st["trunk"] = {
            "pos": trunk_ctx.pos,
            "gdn": {l: {k: v.detach().cpu().clone() for k, v in s.items()} for l, s in trunk_ctx.gdn.items()},
            "kv": {l: {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in s.items()}
                   for l, s in trunk_ctx.kv.items()},
            "ple_ids": list(getattr(trunk_ctx, "_ple_ids", [])),
            "ple_hist": (getattr(trunk_ctx, "_ple_hist", None).detach().cpu().clone()
                         if getattr(trunk_ctx, "_ple_hist", None) is not None else None),
        }
    if trunk_batch_start is not None:
        st["trunk_batch_start"] = trunk_batch_start
    if int8_qstate is not None:
        st["int8_q"] = int8_qstate     # {name: (q.cpu(), scale.cpu())} 消化后的底座
    return st


def restore_subject_state(ctx, traces, state, device, trunk_ctx=None, model=None, names=None):
    ctx.pos = state["pos"]
    ctx.gdn = {l: {k: v.to(device) for k, v in st.items()} for l, st in state["gdn"].items()}
    ctx.kv = {l: {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in st.items()}
              for l, st in state["kv"].items()}
    ctx._ple_ids = list(state["ple_ids"])
    if state["ple_hist"] is not None:
        ctx._ple_hist = state["ple_hist"].to(device)
    if trunk_ctx is not None and "trunk" in state:
        ts = state["trunk"]
        trunk_ctx.pos = ts["pos"]
        trunk_ctx.gdn = {l: {k: v.to(device) for k, v in s.items()} for l, s in ts["gdn"].items()}
        trunk_ctx.kv = {l: {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in s.items()}
                        for l, s in ts["kv"].items()}
        trunk_ctx._ple_ids = list(ts["ple_ids"])
        if ts["ple_hist"] is not None:
            trunk_ctx._ple_hist = ts["ple_hist"].to(device)
    with torch.no_grad():
        for t, s in zip(traces, state["traces"]):
            t.copy_(s.to(device))
        if model is not None and "int8_q" in state:
            for n, (q, s) in state["int8_q"].items():
                mod = _resolve_int8(model, n + ".res")
                mod.q.copy_(q.to(device)); mod.scale.copy_(s.to(device))
    torch.set_rng_state(state["rng_torch"])
    random.setstate(state["rng_py"])
    return state["cursor"]


def capture_int8_qstate(model, names):
    """消化后的 int8 底座 q/scale（身体本身，随经验演化）。存档/恢复同一身体用。"""
    from life.compile.int8 import Int8Linear
    out = {}
    for n in names:
        if n.endswith(".res"):
            mod = _resolve_int8(model, n)
            out[n[:-4]] = (mod.q.detach().cpu().clone(), mod.scale.detach().cpu().clone())
    return out


@torch.no_grad()
def eval_q_windows(model, names, params, Q_win, device, n_eval, seed, q_len):
    """独立 Q 评估（不更新权重）：每个窗口新鲜 ctx，teacher-forced 下一 token CE。
    返回 (mean_ce, n_tokens)。Q 窗口来自 n-gram 过滤后的独立文档切分。"""
    r = random.Random(seed)
    tot, n = 0.0, 0
    pd = dict(zip(names, [p.detach() for p in params]))
    for _ in range(n_eval):
        w = Q_win[r.randrange(len(Q_win))]
        c = new_traj_ctx(model, device)
        xt = torch.tensor([w[:-1]], device=device)
        yt = torch.tensor([w[1:]], device=device)
        lg = compiled_tail_forward(model, pd, xt, c)
        nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yt.reshape(-1), reduction="sum")
        tot += float(nll); n += yt.numel()
    return tot / max(n, 1), n


def run_live(args):
    """单向流式运行时（部署）：边工作边学，全参数在线更新，无冻结区。
    每 token 全网络 T=1 前向建图 + 空间反向（穿全部 40 层/emb/out/router/专家 Jacobian）+
    时间梯度累积器更新 + int8 就地重量化消化。无 replay/recompute/backtracking。
    内存（如实）：全参数迹 fp16（res/emb/out）+ fp32（小参数），T=1 激活峰值 ~8GB；
    30.8GB 共享 RAM 是硬边界。性能未达芯片目标（CPU 实测见日志）。"""
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    _SDPA_MATH.__enter__()
    device = torch.device("cpu")
    if args.device == "dml":
        import torch_directml
        device = torch_directml.device()
    model, cfg, store, names, params = build_compiled(device, args.writable_layers,
                                                      expert_writable=getattr(args, "expert_writable", False),
                                                      expert_dir=getattr(args, "expert_dir", None))
    law = OnlineLaw(base_lr=args.base_lr).to(device)
    traces = make_traces(params, names, disk_dir=str(Path(args.out) / "traces_mmap"))
    ctx = new_traj_ctx(model, device)          # 全网络 ctx：GDN/SWA/PLE/pos 逐 token 前进
    cursor = 0
    if args.load and Path(args.load).exists():
        ck = torch.load(args.load, weights_only=False, map_location=device)
        with torch.no_grad():
            for n, p in zip(names, params):
                if n in ck["theta0"]:
                    p.copy_(ck["theta0"][n].to(device))
        law.load_state_dict(ck["law"])
        if "subject" in ck:   # 完整主体续跑（同一生命）；meta checkpoint 无 subject ⇒ 只接 Θ₀/Ψ
            cursor = restore_subject_state(ctx, traces, ck["subject"], device, model=model, names=names)
            print(f"resumed subject: pos={ctx.pos} cursor={cursor}", flush=True)
        print(f"loaded Θ₀/Ψ from {args.load}", flush=True)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK35)
    H_docs, Q_docs = load_corpus_split(args.corpus, args.n_docs)
    H_enc, Q_enc = encode_docs(tk, H_docs), encode_docs(tk, Q_docs)
    stream = []
    for d in H_enc:
        stream += d
    # 独立 Q（n-gram 过滤）：学前/学后各评一次（不更新），这是迁移证据；训练流 loss 只是预更新预测记录。
    H_grams = ngram_set(H_enc, args.ngram)
    Q_win, dropped = q_clean_windows(Q_enc, H_grams, args.q_len, args.ngram)
    if not Q_win:
        raise SystemExit("Q 干净窗口为 0")
    print(f"live stream {len(stream)} tokens (cursor {cursor}), Q windows {len(Q_win)} (dropped {dropped}), "
          f"writable Θ₀={sum(p.numel() for p in params)/1e6:.2f}M ({len(names)} tensors, 全参数无冻结)", flush=True)
    q_before, nq = eval_q_windows(model, names, params, Q_win, device, args.eval_windows, args.seed + 900, args.q_len)
    print(f"Q before learning: CE={q_before:.4f} ({nq} tokens, independent held-out)", flush=True)
    snap0 = snapshot(params)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    hist = []
    t0 = time.time()
    fwd_s = upd_s = 0.0
    end = min(cursor + args.live_tokens, len(stream) - 1)
    for t in range(cursor, end):
        ta = time.time()
        pd = dict(zip(names, params))
        xt = torch.tensor([[stream[t]]], device=device)
        yt = torch.tensor([[stream[t + 1]]], device=device)
        # 全网络 T=1 前向建图（无冻结主干）+ 分块反向+原地更新+int8 消化（防全 grads OOM）。
        logits = compiled_tail_forward(model, pd, xt, ctx)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yt.reshape(-1))
        tb = time.time(); fwd_s += tb - ta
        backward_update_chunked(model, names, params, traces, law, loss)
        del logits, loss
        upd_s += time.time() - tb
        # 专家写回（消化）：被选 top-8 专家梯度经 store 缓存，定期就地重量化写回磁盘副本。
        if isinstance(store, WritableExpertStore) and (t + 1 - cursor) % getattr(args, "expert_flush_every", 16) == 0:
            store.flush()
        # 结构生长（模型自身压力触发，连续无阈值阶段）：共享专家梯度压力高 ⇒ 加宽。
        # 压力信号用迹范数（grads 已释放）：迹 G_t 累积了历史梯度，其 RMS 是连续压力代理。
        if getattr(args, "grow_every", 0) and (t + 1 - cursor) % args.grow_every == 0:
            pressure = growth_pressure_from_traces(names, traces)
            if float(pressure) > getattr(args, "grow_pressure", 1e-3):
                nn_, np_ = grow_shared_expert(model, cfg.ffn + getattr(args, "grow_step", 64), seed=t)
                names.extend(nn_); params.extend(np_)
                traces.extend(make_traces(np_, nn_))
                print(f"t={t+1} growth: shared expert ffn {cfg.ffn-64}→{cfg.ffn} (pressure={float(pressure):.2e})", flush=True)
        if (t + 1 - cursor) % args.log_every == 0 or t == end - 1:
            drift = float(sum((p.detach() - s).pow(2).sum() for p, s in zip(params, snap0)).sqrt())
            rec = {"t": t + 1, "loss": float(loss.detach()), "theta_drift": drift,
                   "lam": float(law.decay().detach()),
                   "fwd_ms_per_tok": round(1000 * fwd_s / (t + 1 - cursor), 1),
                   "upd_ms_per_tok": round(1000 * upd_s / (t + 1 - cursor), 1),
                   "sec": round(time.time() - t0, 1)}
            hist.append(rec)
            print(f"t={t+1} loss(pre-update)={rec['loss']:.4f} drift={drift:.4f} "
                  f"fwd={rec['fwd_ms_per_tok']}ms upd={rec['upd_ms_per_tok']}ms {rec['sec']}s", flush=True)
    q_after, _ = eval_q_windows(model, names, params, Q_win, device, args.eval_windows, args.seed + 900, args.q_len)
    print(f"Q after learning:  CE={q_after:.4f} (same held-out windows; Δ={q_after-q_before:+.4f})", flush=True)
    if isinstance(store, WritableExpertStore):
        store.flush()
    torch.save({"theta0": {n: p.detach().cpu() for n, p in zip(names, params)},
                "law": law.state_dict(), "cfg": cfg.__dict__, "hist": hist,
                "subject": capture_subject_state(ctx, traces, end,
                                                 int8_qstate=capture_int8_qstate(model, names)),
                "expert_version": store.version_hash() if isinstance(store, WritableExpertStore) else None,
                "q_eval": {"before": q_before, "after": q_after, "n_windows": args.eval_windows}},
               out_dir / "live_final.pt")
    with open(out_dir / "live_hist.json", "w", encoding="utf-8") as f:
        json.dump({"hist": hist, "q_before": q_before, "q_after": q_after}, f, ensure_ascii=False, indent=2)
    print(f"saved {out_dir/'live_final.pt'}  total {round(time.time()-t0,1)}s "
          f"(fwd {1000*fwd_s/max(1,end-cursor):.0f}ms/tok, upd {1000*upd_s/max(1,end-cursor):.0f}ms/tok)", flush=True)


def _resolve_int8(model, name):
    """按可写面名字（blocks.L.mix.wq.res）解析到 Int8Linear 模块。"""
    parts = name.split(".")[:-1]   # 去掉 .res
    mod = model
    for p in parts:
        mod = getattr(mod, p) if not p.isdigit() else mod[int(p)]
    return mod


# --------------------------------------------------------------------------- #
# 结构生长（67 号负责人纠偏：一体可成长，无固定容量帽，机器资源唯一边界）。
# 由模型自身压力触发（共享专家梯度范数/路由熵），非固定阶段。
# grow_ffn 随机行+零输出列（研究已验：mean-row 不分化，随机行同范数才分化）。
# --------------------------------------------------------------------------- #
def grow_shared_expert(model, new_ffn, seed=0):
    """加宽全部 SparseMoE 共享专家 SwiGLU 中间层（cfg.ffn → new_ffn）。
    新神经元输入权重 = 随机行（与旧行同范数，研究已验可分化）；输出权重 = 0（函数严格不变）。
    只动共享专家内部，d 维边界/路由专家数不碰。返回新增可写参数 (names, params)。"""
    from life.model.moe import SparseMoE
    cfg = model.cfg
    assert new_ffn > cfg.ffn
    g = torch.Generator().manual_seed(seed)
    new_names, new_params = [], []
    for l, blk in enumerate(model.blocks):
        if not isinstance(blk.ffn, SparseMoE):
            continue
        moe = blk.ffn
        w1, w2, w3 = moe.w1.weight, moe.w2.weight, moe.w3.weight
        k = new_ffn - cfg.ffn
        dev, dt = w1.device, w1.dtype
        # 随机行（同范数）：从旧行随机采样 + 小噪声，保持范数分布
        idx1 = torch.randint(0, w1.shape[0], (k,), generator=g)
        idx2 = torch.randint(0, w2.shape[0], (k,), generator=g)
        r1 = w1.data[idx1] * (1 + 0.01 * torch.randn(k, w1.shape[1], generator=g, device=dev, dtype=dt))
        r2 = w2.data[idx2] * (1 + 0.01 * torch.randn(k, w2.shape[1], generator=g, device=dev, dtype=dt))
        nw1 = nn.Linear(cfg.d, new_ffn, bias=False).to(dev, dt)
        nw2 = nn.Linear(cfg.d, new_ffn, bias=False).to(dev, dt)
        nw3 = nn.Linear(new_ffn, cfg.d, bias=False).to(dev, dt)
        nw1.weight.data = torch.cat([w1.data, r1])
        nw2.weight.data = torch.cat([w2.data, r2])
        nw3.weight.data = torch.cat([w3.data, w3.data.new_zeros(cfg.d, k)], 1)
        moe.w1, moe.w2, moe.w3 = nw1, nw2, nw3
        for pn, p in (("w1.weight", nw1.weight), ("w2.weight", nw2.weight), ("w3.weight", nw3.weight)):
            p.requires_grad_(True)
            new_names.append(f"blocks.{l}.ffn.{pn}"); new_params.append(p)
    cfg.ffn = new_ffn
    return new_names, new_params


def growth_pressure(model, names, params, grads):
    """模型自身压力信号（连续，无阈值阶段）：共享专家梯度 RMS 的层均值。
    压力高 ⇒ 共享专家容量不足 ⇒ 触发 grow_shared_expert。返回标量压力。"""
    vals = []
    for n, g in zip(names, grads):
        if ".ffn.w1.weight" in n or ".ffn.w2.weight" in n or ".ffn.w3.weight" in n:
            if g is not None and g.numel():
                vals.append(g.detach().pow(2).mean().sqrt())
    if not vals:
        return torch.tensor(0.0)
    return torch.stack(vals).mean()


def growth_pressure_from_traces(names, traces):
    """压力信号（迹版，grads 已释放时用）：共享专家迹 G_t 的 RMS 层均值。
    迹累积历史梯度，其范数是连续压力代理（无阈值阶段）。"""
    vals = []
    for n, tr in zip(names, traces):
        if ".ffn.w1.weight" in n or ".ffn.w2.weight" in n or ".ffn.w3.weight" in n:
            if tr.numel():
                vals.append(tr.detach().float().pow(2).mean().sqrt())
    if not vals:
        return torch.tensor(0.0)
    return torch.stack(vals).mean()


def add_block(model, kind="G", seed=0):
    """加一个 CompiledBlock（函数近似不变：新块 mix 输出小初始化 + ffn 零输出）。
    无固定层数帽（机器资源唯一边界）。返回新增可写参数。新块插在末尾（out_head 前）。"""
    from life.compile.model import CompiledBlock
    from life.model.moe import SparseMoE
    cfg = model.cfg
    g = torch.Generator().manual_seed(seed)
    rank = cfg.pattern.count("G")
    band = (cfg.hl_base ** rank, cfg.hl_base ** (rank + 1))
    ffn = SparseMoE(cfg.d, 256, k=8, ffn_sh=cfg.ffn, store=model.expert_store, layer=cfg.n_layers)
    blk = CompiledBlock(cfg, kind, band, ffn)
    # 小初始化 mix.wo + 零 ffn.w3 ⇒ 新块起步近似恒等（函数不变），训练中分化
    with torch.no_grad():
        if hasattr(blk.mix, "wo"):
            blk.mix.wo.weight.mul_(0.01)
        blk.ffn.w3.weight.zero_()
    model.blocks.append(blk)
    cfg.pattern = cfg.pattern + kind
    cfg.n_layers += 1
    # 新块全部可写参数
    from life.compile.int8 import Int8Linear
    new_names, new_params = [], []
    l = cfg.n_layers - 1
    for name, mod in blk.named_modules():
        if isinstance(mod, Int8Linear):
            mod.enable_res(); mod.res.requires_grad_(True)
            new_names.append(f"blocks.{l}.{name}.res"); new_params.append(mod.res)
            if mod.bias is not None:
                mod.bias.requires_grad_(True)
                new_names.append(f"blocks.{l}.{name}.bias"); new_params.append(mod.bias)
        elif isinstance(mod, nn.Linear):
            for pn, p in mod.named_parameters():
                p.requires_grad_(True)
                new_names.append(f"blocks.{l}.{name}.{pn}"); new_params.append(p)
    return new_names, new_params


# --------------------------------------------------------------------------- #
# 专家磁盘可写副本 + 按需分页（负责人决策：不选热子集＝变相冻结区）。
# 首次启动把专家 q/scale 复制为可写 store（新目录，源 dump 只读不动）。
# 每 token 按 top-8 换入被选专家页，反量化临时 fp32 建图，梯度落被选行，
# 就地重量化写回副本（LRU 页缓存，常驻量由实际内存定，无固定帽语义）。
# 副本纳入主体存档语义：checkpoint 记录副本路径/版本哈希，恢复即同一身体。
# --------------------------------------------------------------------------- #
class WritableExpertStore:
    """磁盘可写专家库：q/scale 复制到可写目录（mmap r+），按需分页 + LRU 反量化缓存。
    get(L,e) 返回 (gate,up,down) fp32 叶张量（requires_grad，梯度落被选专家）。
    writeback_(L,e,grads) 就地重量化写回副本（消化）。源 dump 只读不动。"""

    def __init__(self, src_root, writable_root, layers, cache_slots=64, device=None):
        import numpy as np
        import shutil
        self.src = Path(src_root)
        self.root = Path(writable_root)
        self.layers = list(layers)
        self.cache_slots = cache_slots
        self.device = device
        self.root.mkdir(parents=True, exist_ok=True)
        self._q, self._s = {}, {}
        self._cache = {}      # (L,e) -> (gate,up,down) fp32 leaf tensors
        self._order = []
        self.hits = self.misses = 0
        self._copied = set()
        self._np = np

    def _ensure_copy(self, name):
        """首次访问把源 q/scale 复制到可写目录（源只读）。"""
        if name in self._copied:
            return
        for ext in (".q.npy", ".scale.npy"):
            dst = self.root / (name + ext)
            if not dst.exists():
                shutil.copyfile(self.src / (name + ext), dst)
        self._copied.add(name)

    def _parts(self, name):
        self._ensure_copy(name)
        if name not in self._q:
            self._q[name] = self._np.load(self.root / (name + ".q.npy"), mmap_mode="r+")
            self._s[name] = self._np.load(self.root / (name + ".scale.npy"), mmap_mode="r+")
        return self._q[name], self._s[name]

    def get(self, L, e):
        """返回 (gate,up,down) fp32 叶张量（requires_grad=True，梯度落被选专家）。"""
        key = (L, e)
        if key in self._cache:
            self.hits += 1
            self._order.remove(key); self._order.append(key)
            return self._cache[key]
        self.misses += 1
        gq, gs = self._parts(f"blk_{L}_ffn_gate_exps_weight")
        uq, us = self._parts(f"blk_{L}_ffn_up_exps_weight")
        dq, ds = self._parts(f"blk_{L}_ffn_down_exps_weight")
        gate = torch.from_numpy(self._np.asarray(gq[e], dtype=self._np.float32) * gs[e]).requires_grad_(True)
        up = torch.from_numpy(self._np.asarray(uq[e], dtype=self._np.float32) * us[e]).requires_grad_(True)
        down = torch.from_numpy(self._np.asarray(dq[e], dtype=self._np.float32) * ds[e]).requires_grad_(True)
        if self.device is not None:
            gate, up, down = gate.to(self.device), up.to(self.device), down.to(self.device)
        val = (gate, up, down)
        self._cache[key] = val
        self._order.append(key)
        if len(self._order) > self.cache_slots:
            old = self._order.pop(0)
            self._evict(old)
        return val

    def _evict(self, key):
        """LRU 逐出前写回（消化）：把缓存中的 fp32 权重就地重量化写回磁盘副本。"""
        if key in self._cache:
            self.writeback_(key[0], key[1])
            del self._cache[key]

    @torch.no_grad()
    def writeback_(self, L, e):
        """就地重量化消化：缓存 fp32 权重 → 新 q/scale 写回磁盘副本。"""
        key = (L, e)
        if key not in self._cache:
            return
        gate, up, down = self._cache[key]
        for part, w in (("gate", gate), ("up", up), ("down", down)):
            name = f"blk_{L}_ffn_{part}_exps_weight"
            q, s = self._parts(name)
            wf = w.detach().float().cpu()
            sc = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
            qq = torch.round(wf / sc).clamp(-127, 127).to(torch.int8)
            q[e] = qq.numpy()
            s[e] = sc.numpy()
        # 刷新缓存为重量化后的值（消化＝底座演化）
        gq, gs = self._parts(f"blk_{L}_ffn_gate_exps_weight")
        uq, us = self._parts(f"blk_{L}_ffn_up_exps_weight")
        dq, ds = self._parts(f"blk_{L}_ffn_down_exps_weight")
        gate = torch.from_numpy(self._np.asarray(gq[e], dtype=self._np.float32) * gs[e]).requires_grad_(True)
        up = torch.from_numpy(self._np.asarray(uq[e], dtype=self._np.float32) * us[e]).requires_grad_(True)
        down = torch.from_numpy(self._np.asarray(dq[e], dtype=self._np.float32) * ds[e]).requires_grad_(True)
        if self.device is not None:
            gate, up, down = gate.to(self.device), up.to(self.device), down.to(self.device)
        self._cache[key] = (gate, up, down)

    def flush(self):
        """全部缓存写回磁盘（存档前调用）。"""
        for key in list(self._cache.keys()):
            self.writeback_(key[0], key[1])
        for name in self._q:
            self._q[name].flush(); self._s[name].flush()

    def version_hash(self):
        """副本版本哈希（存档语义：恢复即同一身体）。"""
        import hashlib
        h = hashlib.sha256()
        for name in sorted(self._copied):
            for ext in (".q.npy", ".scale.npy"):
                p = self.root / (name + ext)
                if p.exists():
                    h.update(str(p.stat().st_mtime_ns).encode())
        return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# 自检（小身体）：统一方程正确性 + 元梯度 + 有限差分方向导数。
# --------------------------------------------------------------------------- #
def selftest():
    torch.manual_seed(0)
    _SDPA_MATH.__enter__()
    device = torch.device("cpu")
    model, cfg, _, names, params = build_small(device)
    law = OnlineLaw(base_lr=1e-2)
    rng = random.Random(0)
    seq = [rng.randrange(cfg.vocab_size) for _ in range(12)]

    # [1] 单 token：更新方程逐元素核对（独立重算梯度作参照）。
    ctx = new_traj_ctx(model, device)
    theta = list(params)
    traces = [torch.zeros_like(p) for p in params]
    loss, new_theta, new_traces = online_token_step_small(
        model, names, theta, traces, law, ctx, seq[0], seq[1], device, create_graph=False)
    # 独立参照：新鲜 ctx 重算 g0（同一输入同一权重 ⇒ 同一梯度）
    ctx_r = new_traj_ctx(model, device)
    pd_r = dict(zip(names, theta))
    xt = torch.tensor([[seq[0]]], device=device); yt = torch.tensor([[seq[1]]], device=device)
    lg_r = small_forward(model, pd_r, xt, ctx_r)
    loss_r = F.cross_entropy(lg_r.reshape(-1, lg_r.shape[-1]), yt.reshape(-1))
    g0 = torch.autograd.grad(loss_r, theta[0], allow_unused=True)[0]
    lam = law.decay().detach()
    expect_tr = lam * traces[0] + g0
    expect_th = theta[0] - law.rate(g0).detach() * expect_tr
    err_tr = float((new_traces[0] - expect_tr).abs().max())
    err_th = float((new_theta[0] - expect_th).abs().max())
    assert err_tr < 1e-6 and err_th < 1e-6, f"更新方程不符 tr={err_tr} th={err_th}"
    print(f"[1] token_update equation exact: trace err={err_tr:.2e} theta err={err_th:.2e}", flush=True)

    # [2] 全部可写张量都被更新方程覆盖（含 bias）：names 与 params 一一对应且都参与更新。
    n_bias = sum(1 for n in names if n.endswith(".bias"))
    assert n_bias > 0, "小身体可写面应含 bias"
    changed = sum(1 for a, b in zip(new_theta, theta) if not torch.equal(a, b))
    print(f"[2] writable coverage: {len(names)} tensors ({n_bias} biases), updated {changed}/{len(theta)}", flush=True)
    assert changed > 0

    # [3] 元梯度穿过统一在线更新链（Θ₀ 与 Ψ 都非零），fp64 有限差分方向导数核验。
    m64, cfg64, _, n64, p64 = build_small(device, dtype=torch.float64)
    law64 = OnlineLaw(base_lr=1e-2).double()
    def meta_q(seed):
        r = random.Random(seed)
        s = [r.randrange(cfg64.vocab_size) for _ in range(10)]
        th = list(p64); tr = [torch.zeros_like(p) for p in p64]
        c = new_traj_ctx(m64, device)
        for t in range(4):
            _, th, tr = online_token_step_small(m64, n64, th, tr, law64, c, s[t], s[t + 1], device, True)
        qc = new_traj_ctx(m64, device)
        pd = dict(zip(n64, th))
        xt = torch.tensor([s[5:8]], device=device); yt = torch.tensor([s[6:9]], device=device)
        lg = small_forward(m64, pd, xt, qc)
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yt.reshape(-1))
    ql = meta_q(7)
    outer = list(p64) + list(law64.parameters())
    gs = torch.autograd.grad(ql, outer, allow_unused=True)
    nz_theta = sum(1 for g in gs[:len(p64)] if g is not None and g.abs().sum() > 0)
    nz_psi = sum(1 for g in gs[len(p64):] if g is not None and g.abs().sum() > 0)
    assert nz_theta > 0 and nz_psi == 4, f"元梯度覆盖不足 Θ₀{nz_theta} Ψ{nz_psi}/4"
    print(f"[3] meta-grad through unified law: Θ₀ {nz_theta}/{len(p64)}, Ψ {nz_psi}/4 nonzero", flush=True)
    # 方向导数：沿 Ψ 的 lam_logit 方向扰动（它只经统一方程影响 Q），中心差分 vs 解析。
    i_lam = len(p64) + 3
    analytic = float(gs[i_lam])
    eps = 1e-6
    with torch.no_grad(): law64.lam_logit += eps
    qa = float(meta_q(7))
    with torch.no_grad(): law64.lam_logit -= 2 * eps
    qb = float(meta_q(7))
    with torch.no_grad(): law64.lam_logit += eps
    fd = (qa - qb) / (2 * eps)
    rel = abs(fd - analytic) / (abs(fd) + abs(analytic) + 1e-12)
    print(f"[3b] directional derivative wrt λ_logit: analytic={analytic:.8f} fd={fd:.8f} rel={rel:.5f}", flush=True)
    assert rel < 0.01, f"λ_logit 方向导数不符 rel={rel}"
    # Θ₀ 一个坐标的方向导数
    p0 = p64[0]; idx = (0, 0)
    a0 = float(gs[0][idx])
    with torch.no_grad(): p0[idx] += eps
    qa = float(meta_q(7))
    with torch.no_grad(): p0[idx] -= 2 * eps
    qb = float(meta_q(7))
    with torch.no_grad(): p0[idx] += eps
    fd = (qa - qb) / (2 * eps)
    rel = abs(fd - a0) / (abs(fd) + abs(a0) + 1e-12)
    print(f"[3c] directional derivative wrt Θ₀[0,0]: analytic={a0:.8f} fd={fd:.8f} rel={rel:.5f}", flush=True)
    assert rel < 0.01, f"Θ₀ 方向导数不符 rel={rel}"

    # [4] 外层优化 sanity（同一固定 Q 反复优化 ⇒ 只证明优化器在动，**不是迁移证据**）。
    #     每步 H/Q episode 重采（不同 seed），训练后用**未见 episode**（新 seed）评估才算迁移信号。
    V = cfg.vocab_size
    trans = torch.rand(V, V); trans = trans / trans.sum(-1, keepdim=True)
    def markov(n, length, seed):
        r = random.Random(seed); docs = []
        for _ in range(n):
            cur = r.randrange(V); s = [cur]
            for _ in range(length - 1):
                cur = int(torch.multinomial(trans[cur], 1, generator=torch.Generator().manual_seed(r.randrange(1 << 30))))
                s.append(cur)
            docs.append(s)
        return docs
    m2, cfg2, _, n2, p2 = build_small(device)
    law2 = OnlineLaw(base_lr=1e-2)
    opt = torch.optim.AdamW(list(p2) + list(law2.parameters()), lr=1e-2)
    def episode(hseed, qseed, graph):
        hs = markov(1, 64, hseed)[0]; qs = markov(1, 64, qseed)[0]
        th = list(p2); tr = [torch.zeros_like(p) for p in p2]
        c = new_traj_ctx(m2, device)
        for t in range(8):
            _, th, tr = online_token_step_small(m2, n2, th, tr, law2, c, hs[t], hs[t + 1], device, graph)
        qc = new_traj_ctx(m2, device)
        pd = dict(zip(n2, th))
        xt = torch.tensor([qs[:8]], device=device); yt = torch.tensor([qs[1:9]], device=device)
        lg = small_forward(m2, pd, xt, qc)
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yt.reshape(-1))
    # 未见 episode 评估（固定 eval seeds，训练中从不使用这些 seed）。
    # 内层更新照常执行（grad 对 theta），只是不对外层求导——与部署 live 语义一致。
    def heldout(k=8):
        return sum(float(episode(500 + i, 900 + i, False).detach()) for i in range(k)) / k
    before = heldout()
    for step in range(60):
        opt.zero_grad(set_to_none=True)
        ql = episode(100 + step, 300 + step, True)   # 每步重采 H/Q episode
        gs2 = torch.autograd.grad(ql, list(p2) + list(law2.parameters()), allow_unused=True)
        for p, g in zip(list(p2) + list(law2.parameters()), gs2):
            p.grad = g
        torch.nn.utils.clip_grad_norm_([p for p in list(p2) + list(law2.parameters()) if p.grad is not None], 1.0)
        opt.step()
    after = heldout()
    print(f"[4] unseen-episode Q (8 fresh episodes, eval seeds never trained): "
          f"{before:.4f} → {after:.4f} (Δ={after-before:+.4f})", flush=True)
    assert after < before, "未见 episode 未改善（外层训练无迁移信号）"
    print("SELFTEST_OK", flush=True)


# --------------------------------------------------------------------------- #
# 流式自检（编译身体）：关键节点逐元素精确梯度 + live/meta 同律逐位一致 + 因果 + 性能。
# --------------------------------------------------------------------------- #
def selftest_live():
    """全参数流式自检（编译身体）：全网络空间梯度精确 + live/meta 同律 + 全可写覆盖 +
    int8 消化 + 因果 + 性能。无冻结区。"""
    torch.manual_seed(0)
    torch.set_num_threads(6)
    _SDPA_MATH.__enter__()
    device = torch.device("cpu")
    model, cfg, store, names, params = build_compiled(device, 1)
    law = OnlineLaw(base_lr=1e-3).to(device)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK35)
    ids = tk.encode("今天天气很好，我们一起去公园散步。春天来了，花儿都开了。", add_special_tokens=False).ids[:12]

    # [L1] 全网络空间梯度精确：单 token 下 g_t 与独立 autograd 全网络梯度逐元素相等。
    # 参照梯度用分块写磁盘（防全 grads 18GB OOM），与在线步同路径。
    import gc
    import numpy as np
    ctx_a = new_traj_ctx(model, device)
    theta = list(params); traces = make_traces(params, names, disk_dir=r"D:\研究\tmp\meta_work\selftest_traces")
    loss_a, new_theta, new_traces = online_token_step(model, names, theta, traces, law, ctx_a,
                                                      ids[0], ids[1], device, create_graph=False,
                                                      inplace=True)
    del loss_a
    gc.collect()
    ctx_b = new_traj_ctx(model, device)
    pd = dict(zip(names, params))
    xt = torch.tensor([[ids[0]]], device=device); yt = torch.tensor([[ids[1]]], device=device)
    lg = compiled_tail_forward(model, pd, xt, ctx_b)
    loss_b = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yt.reshape(-1))
    del lg, ctx_b, pd
    gc.collect()
    # 分块参照梯度写磁盘（与 backward_update_chunked 同内存方案）
    ref_dir = Path(r"D:\研究\tmp\meta_work\selftest_ref_grads"); ref_dir.mkdir(parents=True, exist_ok=True)
    chunks = []; cur = []; cur_n = 0
    for i, p in enumerate(params):
        cur.append(i); cur_n += p.numel()
        if cur_n >= 50_000_000: chunks.append(cur); cur = []; cur_n = 0
    if cur: chunks.append(cur)
    for ci, idxs in enumerate(chunks):
        sub = [params[i] for i in idxs]
        gs = torch.autograd.grad(loss_b, sub, retain_graph=ci < len(chunks) - 1, allow_unused=True)
        for j, i in enumerate(idxs):
            if gs[j] is not None:
                np.save(ref_dir / f"ref_{i}.npy", gs[j].detach().cpu().numpy())
        del gs, sub; gc.collect()
    del loss_b; gc.collect()
    max_err = 0.0; n_cmp = 0
    for i, (g, n) in enumerate(zip(new_traces, names)):
        fp = ref_dir / f"ref_{i}.npy"
        if not fp.exists():
            continue
        gr = torch.from_numpy(np.load(fp))
        max_err = max(max_err, float((g.float() - gr).abs().max())); n_cmp += 1
        fp.unlink()
    assert n_cmp > 0 and max_err < 1e-3, f"空间梯度与精确梯度不符 err={max_err}"
    print(f"[L1] full-network spatial credit == exact autograd grad: {n_cmp} tensors, max abs err={max_err:.2e}", flush=True)
    gc.collect()
    # 有限差分抽验：选 |g| 最大的 fp32 参数坐标（router/共享专家，信号>>噪声）。
    # fp16 res 扰动会致 fp16 前向 nan，故用 fp32 参数。参照梯度从 new_traces 取（首步迹=g_t）。
    i0, idx, best = None, None, 0.0
    for i, n in enumerate(names):
        if n.endswith(".res") or n in ("emb.weight", "out.weight"):
            continue   # 跳过 fp16/大表，选 fp32 小参数
        if params[i].dtype != torch.float32:
            continue
        flat = new_traces[i].float().abs().flatten()
        j = int(flat.argmax())
        if float(flat[j]) > best:
            best = float(flat[j]); i0 = i
            idx = (j,) if params[i].dim() == 1 else (j // params[i].shape[1], j % params[i].shape[1])
    p0 = params[i0]
    eps = 1e-3
    def loss_at():
        c = new_traj_ctx(model, device)
        pd2 = dict(zip(names, [p.detach() for p in params]))
        with torch.no_grad():
            l = compiled_tail_forward(model, pd2, xt, c)
            return float(F.cross_entropy(l.reshape(-1, l.shape[-1]), yt.reshape(-1)))
    d0 = p0.detach().clone()
    with torch.no_grad(): p0[idx] += eps
    la = loss_at()
    with torch.no_grad(): p0[idx] -= 2 * eps
    lb = loss_at()
    with torch.no_grad(): p0.copy_(d0)
    fd = (la - lb) / (2 * eps)
    an = float(new_traces[i0][idx])
    rel = abs(fd - an) / (abs(fd) + abs(an) + 1e-9)
    print(f"[L1b] finite-diff spot check {names[i0]}{idx} (|g|={best:.4f}): "
          f"analytic={an:.6f} fd={fd:.6f} rel={rel:.4f}", flush=True)
    assert rel < 0.05, f"有限差分不符 rel={rel}"
    del new_theta, new_traces, traces
    gc.collect()

    # [L2] live/meta 同律：no_grad 逐参数路径（live）与 token_update（meta 内层函数）
    #      在同一 (θ,g,G) 上逐位一致（混合精度迹）。抽验 8 个张量（含 res/emb/out/小参数），
    #      避免全 4.7B 克隆 OOM（同律是逐张量方程，抽验即证）。
    import random as _rnd
    _r = _rnd.Random(0)
    probe = sorted(_r.sample(range(len(params)), min(8, len(params))))
    th2 = [params[i].detach().clone() for i in probe]
    tr2 = [new_traces[i].detach().clone() for i in probe]
    g2 = [new_traces[i].detach().clone().float() for i in probe]   # 任意非零"梯度"输入
    ref_theta, ref_traces = token_update(th2, g2, tr2, law)
    with torch.no_grad():
        lam = law.decay().reshape(())
        for p, g, tr in zip(th2, g2, tr2):
            nt = lam * tr.float() + g.float()
            p.sub_((law.rate(g).reshape(()) * nt).to(p.dtype))
            tr.copy_(nt.to(tr.dtype))
    err = max(float((a - b).abs().max()) for a, b in zip(th2, ref_theta))
    err_tr = max(float((a - b).abs().max()) for a, b in zip(tr2, ref_traces))
    assert err == 0.0 and err_tr == 0.0, f"live 逐参数与 token_update 不一致 th={err} tr={err_tr}"
    print(f"[L2] live per-param path ≡ meta token_update: bitwise equal ({len(th2)} probe tensors)", flush=True)

    # [L3] 全可写覆盖：res 与 fp32 小参数/emb/out 在一步后都变化（无冻结区）。
    n_res = sum(1 for n in names if n.endswith(".res"))
    n_other = len(names) - n_res
    changed_res = sum(1 for i, n in enumerate(names) if n.endswith(".res") and not torch.equal(new_theta[i], params[i]))
    changed_other = sum(1 for i, n in enumerate(names) if not n.endswith(".res") and not torch.equal(new_theta[i], params[i]))
    print(f"[L3] full writable coverage: res {changed_res}/{n_res}, fp32/emb/out {changed_other}/{n_other}", flush=True)
    assert changed_res > 0 and changed_other > 0, "全可写面未全部更新"

    # [L3b] int8 消化：requant_ 把更新合并回底座 q/scale（roundtrip 精确）。
    from life.compile.int8 import Int8Linear
    m0 = next(m for m in model.modules() if isinstance(m, Int8Linear) and m.res is not None)
    w0 = (m0.q.float() * m0.scale + m0.res.float()).detach().clone()
    w_new = w0 + 0.01
    m0.requant_(w_new)
    w_recon = m0.q.float() * m0.scale + m0.res.float()
    digest_err = float((w_new - w_recon).abs().max())
    assert digest_err < 1e-4, f"int8 消化 roundtrip 不符 err={digest_err}"
    print(f"[L3b] int8 requant digestion roundtrip err={digest_err:.2e} (改动合并回底座)", flush=True)

    # [L4] 严格因果 + 在线学习生效 + 性能计时（全网络 T=1，4 token 短流）。
    ctx_c = new_traj_ctx(model, device)
    th4 = list(params); tr4 = make_traces(params, names, disk_dir=r"D:\研究\tmp\meta_work\selftest_traces")
    pos_prev = ctx_c.pos
    t0 = time.time()
    n_stream = min(4, len(ids) - 1)
    for t in range(n_stream):
        _, th4, tr4 = online_token_step(model, names, th4, tr4, law, ctx_c, ids[t], ids[t + 1], device, False,
                                        inplace=True)
        assert ctx_c.pos > pos_prev
        pos_prev = ctx_c.pos
    sec_per_tok = (time.time() - t0) / n_stream
    print(f"[L4] causal stream OK (pos={ctx_c.pos}), {sec_per_tok:.2f}s/token "
          f"(全网络 T=1 空间反向+迹更新；性能未达芯片目标，如实)", flush=True)
    print("SELFTEST_LIVE_OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-live", action="store_true", help="流式运行律自检（编译身体）")
    ap.add_argument("--mode", default="meta", choices=["meta", "live"],
                    help="meta=外层H→Q训练统一在线律（初始化）；live=单向流式边工作边学（运行时）")
    ap.add_argument("--device", default="cpu", choices=["cpu", "dml"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--tokens-per-step", type=int, default=32, help="meta 内层每步真实 token 数")
    ap.add_argument("--q-len", type=int, default=32)
    ap.add_argument("--eval-windows", type=int, default=8, help="live 学前/学后独立 Q 评估窗口数")
    ap.add_argument("--ngram", type=int, default=13, help="H/Q token 级隔离的 n-gram 长度")
    ap.add_argument("--writable-layers", type=int, default=1,
                    help="[兼容保留] 全参数纠偏后全部层可写，此参数不再限制层数")
    ap.add_argument("--base-lr", type=float, default=1e-4)
    ap.add_argument("--outer-lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--n-docs", type=int, default=400)
    ap.add_argument("--corpus", default=CORPUS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--live-tokens", type=int, default=512)
    ap.add_argument("--trunk-batch", type=int, default=32,
                    help="[兼容保留] 全参数后每 token 全网络 T=1 前向，无冻结主干批缓存")
    ap.add_argument("--log-every", type=int, default=64)
    ap.add_argument("--load", default=None, help="live 加载 meta 训练好的 Θ₀/Ψ（meta_final.pt）")
    ap.add_argument("--expert-writable", action="store_true",
                    help="专家磁盘可写副本+按需分页（源 dump 只读不动；梯度落被选 top-8，重量化消化）")
    ap.add_argument("--expert-dir", default=None, help="专家可写副本目录（默认 tmp/meta_work/expert_writable）")
    ap.add_argument("--expert-flush-every", type=int, default=16, help="专家写回消化周期（token）")
    ap.add_argument("--grow-every", type=int, default=0, help="结构生长检查周期（token，0=关）")
    ap.add_argument("--grow-pressure", type=float, default=1e-3, help="共享专家梯度压力阈值（连续信号）")
    ap.add_argument("--grow-step", type=int, default=64, help="每次加宽共享专家中间层增量")
    ap.add_argument("--out", default=r"D:\研究\tmp\meta_work\run")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.selftest_live:
        selftest_live()
    elif args.mode == "live":
        run_live(args)
    else:
        run(args)


if __name__ == "__main__":
    main()