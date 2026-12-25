# -*- coding: utf-8 -*-
"""ai-1 一条创新流 —— 单一入口。方程与推导见同目录 理论.md。

用法（用 C:\\权重研究\\gpu_env\\Scripts\\python.exe）：
  python ai.py                 训练；已有 latest.pt 则从它续跑
  python ai.py --fresh         从出生重新开始
  python ai.py --quick --fresh --steps 12 --save-at 6   小配置：第 6 步保存后退出
  python ai.py --quick --steps 12                        小配置：从保存点续跑到第 12 步
  python ai.py --probe [--cpu]                           固定小批上打印损失与各参数梯度和
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
ZH = r"D:\语料\zh_clean\clean_c.jsonl"
CODE = r"D:\语料\四类预训练语料_最终整理\03_代码语料\01_代码主料\GPT-4-Magicoder去污染代码\data-evol_instruct-decontaminated.jsonl"

SEED = 1            # 出生快照：整个出生状态由这一个数生成
D = 128             # 磁盘上分配的通道数
DSEED = 16          # 出生时打开的通道数
KMAX = 2            # 磁盘上分配的思考层数
NX = 9              # 事件编码：8 个字节位 + 1 个「新文档开始」位
NF = 15             # 时钟频率数（周期 2^1 … 2^15 拍）
NCLS = 257          # 下一事件：256 个字节 + 边界
HFUT = 16           # 「之后多久的内容方向」的窗口
SQRT2 = math.sqrt(2.0)
SUB = 4             # 训练时时间与内容方向的读出每几个位置读一次

B = 128             # 并行的流数
T = 256             # 每块的拍数（截断梯度的跨度）
HOLD_EVERY = 16     # 每 16 篇文档留出 1 篇，从不训练
PRE_DOCS = 4096     # 开头先划出留出集所读的文档数（其中的训练文档不进流）
EVAL_ROWS = 16
EVAL_EVERY = 100
CHECK_EVERY = 2     # 步长稳定后每几步实测一次下降比
PHASE1_SEC = 70 * 60
TOTAL_SEC = 150 * 60
COUNT_UNTIL = 1 << 22


def class_bits():
    """257 个类别各自的位编码（固定，由字节本身决定）。"""
    c = np.zeros((NCLS, NX), np.float32)
    ids = np.arange(256, dtype=np.uint8)
    c[:256, :8] = ((ids[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1).astype(np.float32) * 2 - 1
    c[:256, 8] = -1
    c[256, 8] = 1
    return c


def doc_text(obj):
    if isinstance(obj, str):
        return obj
    for k in ("text", "content", "output", "response", "answer"):
        v = obj.get(k)
        if isinstance(v, str) and v:
            return v
    for k in ("messages", "conversations"):
        m = obj.get(k)
        if isinstance(m, list):
            parts = [t.get("content") or t.get("value") for t in m if isinstance(t, dict)]
            parts = [p for p in parts if isinstance(p, str) and p]
            if parts:
                return "\n".join(parts)
    return None


def doc_positions(data):
    """一篇文档 → 事件位置：边界事件 + 每个字节一个事件。返回 (位编码, 下一事件类别, 已过, 还剩)。"""
    a = np.frombuffer(data, np.uint8)
    n = a.shape[0]
    bits = np.zeros((n + 1, NX), np.int8)
    bits[0, NX - 1] = 1
    bits[1:, :8] = (((a[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1).astype(np.int16) * 2 - 1).astype(np.int8)
    bits[1:, NX - 1] = -1
    cls = np.concatenate([[256], a.astype(np.int64), [256]]).astype(np.int64)
    el = np.arange(n + 1, dtype=np.int64)
    rem = np.concatenate([[n + 1], n - np.arange(n, dtype=np.int64)])
    return bits, cls[1:], el, rem


class Source:
    """顺序读一个 jsonl；文档序号是 16 的倍数的留给留出集。永不回头。"""

    def __init__(self, path):
        self.f = open(path, "rb")
        self.index = 0

    def state(self):
        return {"offset": self.f.tell(), "index": self.index}

    def load(self, st):
        self.f.seek(st["offset"])
        self.index = st["index"]

    def _read(self):
        line = self.f.readline()
        if not line:
            return None, None
        i = self.index
        self.index += 1
        try:
            obj = json.loads(line)
        except ValueError:
            return i, ""
        return i, doc_text(obj)

    def reserve(self, n_docs, keep):
        while self.index < n_docs:
            i, text = self._read()
            if text and i % HOLD_EVERY == 0:
                keep.append(text)

    def next_train(self):
        while True:
            i, text = self._read()
            if text is None:
                return None
            if text and i % HOLD_EVERY != 0:
                return text.encode("utf-8")


class Feeder:
    """B 条流。每条流按顺序吃文档；第二阶段中文与代码文档交替。"""

    def __init__(self):
        self.zh, self.code = Source(ZH), Source(CODE)
        self.hold_zh, self.hold_code = [], []
        self.zh.reserve(PRE_DOCS, self.hold_zh)
        self.code.reserve(PRE_DOCS, self.hold_code)
        self.doc = [None] * B
        self.ptr = [0] * B
        self.raw = [None] * B
        self.pending = [None] * B
        self.count = 0
        self.cls_count = np.zeros(NCLS, np.int64)
        self.counted = 0

    def _next_doc(self, phase):
        self.count += 1
        if phase == 1 or self.count % 2 == 1:
            return self.zh.next_train()
        return self.code.next_train()

    def _fill(self, b, n, phase):
        cols = []
        if self.pending[b] is not None:
            cols.append(self.pending[b])
        need = n + 1                      # 多取一个位置，留作下一块的首位置
        while sum(c[1].shape[0] for c in cols) < need:
            if self.doc[b] is None or self.ptr[b] >= self.doc[b][1].shape[0]:
                while True:
                    raw = self._next_doc(phase)
                    if raw is None:
                        raise RuntimeError("语料读完")
                    pos = doc_positions(raw)
                    if pos[1].shape[0] > 1:
                        break
                self.doc[b], self.ptr[b], self.raw[b] = pos, 0, raw
            bits, tgt, el, rem = self.doc[b]
            take = min(need - sum(c[1].shape[0] for c in cols), tgt.shape[0] - self.ptr[b])
            p = self.ptr[b]
            cols.append((bits[p:p + take], tgt[p:p + take], el[p:p + take], rem[p:p + take]))
            self.ptr[b] += take
        out = [np.concatenate([c[i] for c in cols]) for i in range(4)]
        self.pending[b] = tuple(o[n:n + 1] for o in out)
        return [o[:n] for o in out]

    def block(self, phase):
        parts = [self._fill(b, T, phase) for b in range(B)]
        bits = np.stack([p[0] for p in parts]).astype(np.float32)
        tgt = np.stack([p[1] for p in parts])
        el = np.stack([p[2] for p in parts])
        rem = np.stack([p[3] for p in parts])
        if self.counted < COUNT_UNTIL:
            self.cls_count += np.bincount(tgt.ravel(), minlength=NCLS)
            self.counted += tgt.size
        return bits, tgt, el, rem

    def state(self):
        return {"zh": self.zh.state(), "code": self.code.state(), "count": self.count,
                "slots": [[self.raw[b], self.ptr[b], self.pending[b]] for b in range(B)],
                "cls_count": self.cls_count.tolist(), "counted": self.counted}

    def load(self, st):
        self.zh.load(st["zh"])
        self.code.load(st["code"])
        self.count = st["count"]
        for b, (raw, ptr, pend) in enumerate(st["slots"]):
            self.doc[b] = doc_positions(raw) if raw else None
            self.ptr[b], self.raw[b], self.pending[b] = ptr, raw, pend
        self.cls_count = np.array(st["cls_count"], np.int64)
        self.counted = st["counted"]


def holdout_arrays(docs, n_pos):
    cols = [doc_positions(d.encode("utf-8")) for d in docs if d]
    bits = np.concatenate([c[0] for c in cols])
    tgt = np.concatenate([c[1] for c in cols])
    el = np.concatenate([c[2] for c in cols])
    rem = np.concatenate([c[3] for c in cols])
    n = min(n_pos, tgt.shape[0])
    return bits[:n].astype(np.float32), tgt[:n], el[:n], rem[:n]


def psi_table(t0, n):
    j = np.arange(1, NF + 1, dtype=np.float64)
    ang = 2.0 * math.pi * (t0 + np.arange(n, dtype=np.float64))[:, None] / (2.0 ** j)[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], 1).astype(np.float32)


def scale_of(params):
    """参数自身的尺度：各非零参数张量均方根的平均。"""
    vals = [float(p.detach().pow(2).mean().sqrt()) for p in params]
    vals = [v for v in vals if v > 0]
    return sum(vals) / len(vals)


class Life:
    def __init__(self, dev):
        g = torch.Generator().manual_seed(SEED)

        def init(*shape):
            fan = shape[-1]
            return ((torch.rand(*shape, generator=g) * 2 - 1) / math.sqrt(fan)).to(dev)

        self.W = init(2 * D, 2 * D + 2 * NF + NX).requires_grad_()
        self.b = torch.zeros(2 * D, device=dev).requires_grad_()
        self.Bx = init(D, 2 * NX).requires_grad_()
        self.bx = torch.zeros(D, device=dev).requires_grad_()
        self.E = torch.zeros(D, device=dev)
        self.E[:DSEED] = 1.0
        self.E.requires_grad_()
        self.Wo = init(NCLS, D).requires_grad_()
        self.bo = torch.zeros(NCLS, device=dev).requires_grad_()
        self.Wt = init(4, D).requires_grad_()
        self.bt = torch.zeros(4, device=dev).requires_grad_()
        self.Wf = init(NX, D).requires_grad_()
        self.params = [self.W, self.b, self.Bx, self.bx, self.E, self.Wo, self.bo, self.Wt, self.bt, self.Wf]
        self.C = torch.from_numpy(class_bits()).to(dev)
        self.gen = torch.Generator().manual_seed(SEED)       # Fisher 抽样用的随机源，它的状态随检查点保存
        self.WT, self.WoT, self.BxT, self.WtT, self.WfT = [p.T for p in (self.W, self.Wo, self.Bx, self.Wt, self.Wf)]
        self.alpha = 1.0                       # 出生步长 = 对角牛顿步本身
        self.dev = dev
        self.tr_eval = None

    @staticmethod
    def _lse(x):
        # 最大值只是数值稳定项，当常数看梯度不变；DML 上三维 max 的反传会出错，所以不回传
        m = x.max(1, keepdim=True).values.detach()
        return m[:, 0] + torch.log(torch.exp(x - m).sum(1))

    def _nll(self, lg, o):
        lse = self._lse(lg)
        return lse, lse - (lg * o).sum(1)

    def forward(self, bt, oh, ty, fut, fm, psi, carry, xi, tr, levels, exec_all, upd_tr, reset_each=False, collect=False):
        """唯一的方程在整块上走一遍。
        exec_all：每一层都执行（训练态，以及学习律的复算）；否则由迹决定每条流走不走（预测态）。
        upd_tr：是否用实测收益更新迹（只有训练态）。
        返回 (每行损失 (B,), 新状态, 新预期, 读数)。"""
        s = carry
        nb, tt = bt.shape[0], bt.shape[1]
        dev = bt.device
        zD = torch.zeros(nb, D, device=dev)
        nl = len(levels) + 1
        acc = torch.zeros(7 + KMAX, device=dev)   # 0 最终层CE 1 执行的流×层 2 时间NLL 3 剩余NLL 4 未来MSE 5 位置数 6.. 各层CE
        acc[5] = nb * tt
        tot = None
        pairs, esh, outs = [], [], []   # 学习律的材料：每次线性映射的 (权重序号, 偏差序号, 输入, 输出)，每次 E⊙s 的 (输出, 原状态)，以及每个读出 (输出, 种类)
        for t in range(tt):
            if reset_each:
                s, xi = torch.zeros_like(s), torch.zeros_like(xi)
            clock = psi[t].expand(nb, 2 * NF)
            sh = self.E * s
            if collect:
                sh.retain_grad()
                esh.append((sh, s))
            ax = torch.cat([bt[:, t], xi], 1)
            px = ax @ self.BxT + self.bx
            x = torch.tanh(px)
            if collect:
                px.retain_grad()
                pairs.append((2, 3, ax, px))
            ae = torch.cat([sh, x, clock, xi], 1)
            pre = ae @ self.WT + self.b
            if collect:
                pre.retain_grad()
                pairs.append((0, 1, ae, pre))
            ge = torch.sigmoid(pre[:, D:])
            s = s + ge * (torch.tanh(pre[:, :D]) - s)
            sh = self.E * s
            if collect:
                sh.retain_grad()
                esh.append((sh, s))
            lg = sh @ self.WoT + self.bo
            if collect:
                lg.retain_grad()
                pairs.append((5, 6, sh, lg))
                outs.append((lg, 0))
            lse, ll = self._nll(lg, oh[:, t])
            r = (1.0 - ge).mean(1).detach()
            acc[6] += ll.sum().detach()
            lsum, ll_f, lg_f, lse_f = ll, ll, lg, lse
            prev = None
            for k in levels:
                ak = torch.cat([sh, zD, clock, xi], 1)
                prek = ak @ self.WT + self.b
                if collect:
                    prek.retain_grad()
                    pairs.append((0, 1, ak, prek))
                ck = torch.tanh(prek[:, :D])
                if exec_all:
                    s = ck                               # 执行标量为 1：状态即提议
                else:
                    m = (tr[:, k] > 0) if prev is None else (prev & (tr[:, k] > 0))
                    s = s + m.float()[:, None] * (ck - s)
                sh = self.E * s
                if collect:
                    sh.retain_grad()
                    esh.append((sh, s))
                lgk = sh @ self.WoT + self.bo
                if collect:
                    lgk.retain_grad()
                    pairs.append((5, 6, sh, lgk))
                    outs.append((lgk, 0))
                lsek, lk = self._nll(lgk, oh[:, t])
                if exec_all:
                    if upd_tr:
                        tr[:, k] = r * tr[:, k] + (ll_f - lk).detach()
                    lsum = lsum + lk
                    acc[1] += nb
                else:
                    ll_f = torch.where(m, lk, ll_f)
                    lg_f = lgk if prev is None else torch.where(m[:, None], lgk, lg_f)
                    lse_f = torch.where(m, lsek, lse_f)
                    acc[1] += m.sum()
                    prev = m
                ll_f = lk if exec_all else ll_f
                acc[7 + k] += lk.sum().detach()
            if exec_all:
                lg_f = lgk
                lse_f = lsek
            p = torch.exp(lg_f - lse_f[:, None]).detach()
            xi = (p @ self.C).detach()
            acc[0] += ll_f.sum().detach()
            row = lsum / nl if exec_all else ll_f
            if not exec_all or t % SUB == 0:
                lt = sh @ self.WtT + self.bt
                yf = sh @ self.WfT
                if collect:
                    lt.retain_grad()
                    pairs.append((7, 8, sh, lt))
                    outs.append((lt, 1))
                    yf.retain_grad()
                    pairs.append((9, None, sh, yf))
                    outs.append((yf, 2))
                y = ty[:, t]
                n1 = 0.5 * ((y[:, 0] - lt[:, 0]) * torch.exp(-lt[:, 1])) ** 2 + lt[:, 1]
                n2 = 0.5 * ((y[:, 1] - lt[:, 2]) * torch.exp(-lt[:, 3])) ** 2 + lt[:, 3]
                e = ((yf - fut[:, t]) ** 2).sum(1) * fm[:, t, 0]
                if exec_all:
                    row = row + (n1 + n2 + e) * SUB     # 每 SUB 个位置读一次，按 SUB 加权
                acc[2] += n1.sum().detach()
                acc[3] += n2.sum().detach()
                acc[4] += e.sum().detach()
            tot = row if tot is None else tot + row
        if collect:
            self._pairs, self._esh, self._outs = pairs, esh, outs
        return tot, s.detach(), xi, acc.tolist()


def prep(bits, tgt, el, rem, dev):
    """把一块经历变成设备上的张量。"""
    nb, tt = bits.shape[0], bits.shape[1]
    oh = np.zeros((nb, tt, NCLS), np.float32)
    np.put_along_axis(oh, tgt[:, :, None], 1.0, axis=2)
    ty = np.stack([np.log1p(el.astype(np.float32)), np.log1p(rem.astype(np.float32))], 2)
    bt = torch.from_numpy(bits).to(dev)
    cs = torch.cumsum(bt, 1)
    fut = torch.zeros_like(bt)
    fm = torch.zeros(nb, tt, 1, device=dev)
    if tt > HFUT:
        fut[:, :tt - HFUT] = (cs[:, HFUT:] - torch.cat([torch.zeros_like(cs[:, :1]), cs[:, :tt - HFUT - 1]], 1)) / HFUT
        fm[:, :tt - HFUT, 0] = 1.0
    return [bt, torch.from_numpy(oh).to(dev), torch.from_numpy(ty).to(dev), fut, fm]


def psi_dev(t0, tt, dev):
    return torch.from_numpy(psi_table(t0, tt)).to(dev)


def prefix_levels(tr):
    """预测态：从第 0 层起迹为正的层依次执行，遇第一条非正的迹即停。"""
    pos = (tr > 0).cpu().numpy()
    return [k for k in range(KMAX) if pos[:, :k + 1].all(1).any()]


def update(life, loss, reeval):
    """学习律。reeval：用更新后的参数在同一批经历上复算损失。"""
    l0 = float(loss.item())
    for p in life.params:
        p.grad = None
    loss.backward(retain_graph=bool(life._pairs))
    grads = [p.grad.detach().clone() for p in life.params]
    # Fisher 信息的对角元 = 模型自己的分布下梯度的二阶矩。每个读出位置按模型自己的分布抽一个样本，反传一次，
    # 每次线性映射的输出上就得到「每个位置的样本梯度」，按位置平方再求和：
    # 线性映射 w_ij 在一个位置上的梯度是 (输出_i × 输入_j)，平方和就是 (输出²)ᵀ(输入²)；E_i 的是 (对 E⊙s 的梯度_i × s_i)
    F = [torch.zeros_like(p) for p in life.params]
    if life._pairs:
        samples = []
        for y, kind in life._outs:
            z = torch.randn(y.shape, dtype=y.dtype, device=y.device, generator=life.gen)
            if kind == 0:                       # 下一事件的分布：均值为 0、协方差为 diag(p) − p pᵀ
                q = torch.exp(y.detach() - y.detach().max(1, keepdim=True).values)
                q = q / q.sum(1, keepdim=True)
                r = q.sqrt() * z
                samples.append(r - q * r.sum(1, keepdim=True))
            elif kind == 1:                     # 高斯负对数似然对 (μ, log σ) 的 Fisher 对角元是 (1/σ², 2)
                samples.append(torch.stack([z[:, 0] * torch.exp(-y[:, 1].detach()), z[:, 1] * SQRT2,
                                            z[:, 2] * torch.exp(-y[:, 3].detach()), z[:, 3] * SQRT2], 1))
            else:                               # 平方误差对其输出的 Fisher 是 2
                samples.append(z * SQRT2)
        for _, _, a, y in life._pairs:
            y.grad = None
        for sh, _ in life._esh:
            sh.grad = None
        for p in life.params:
            p.grad = None
        torch.autograd.backward([y for y, _ in life._outs], grad_tensors=samples)
        for wi, bi, a, y in life._pairs:
            d2 = y.grad ** 2
            F[wi] += d2.T @ (a * a)
            if bi is not None:
                F[bi] += d2.sum(0)
        for sh, s_raw in life._esh:
            F[4] += ((sh.grad * s_raw) ** 2).sum(0)
    life._pairs, life._esh, life._outs = [], [], []
    dmax = torch.zeros((), device=life.dev)
    dirs = []
    for p, g, fi in zip(life.params, grads, F):
        # 对角牛顿步：这一块经历上的梯度 ÷ 同一块经历上 Fisher 对角元的估计
        d = torch.where(fi > 0, g / fi.clamp_min(1e-30), torch.zeros_like(g))
        dirs.append(d)
        dmax = torch.maximum(dmax, d.abs().max())
    if float(dmax.item()) == 0.0:
        return l0, None
    scale = scale_of(life.params)            # 每个坐标单步至多移动参数自身的尺度
    steps = [(life.alpha * d).clamp(-scale, scale) for d in dirs]
    pred = torch.zeros((), device=life.dev)
    for g, st in zip(grads, steps):
        pred = pred + (g * st).sum()
    pv = float(pred.item())
    backup = [p.detach().clone() for p in life.params] if reeval else None
    with torch.no_grad():
        for p, st in zip(life.params, steps):
            p.add_(-st)
    rho = None
    if reeval:
        l1 = float(reeval().item())
        if math.isfinite(l1):
            rho = (l0 - l1) / pv
            if rho <= 0:
                with torch.no_grad():
                    for p, q in zip(life.params, backup):
                        p.copy_(q)
            if rho < 1:                       # 没看到曲率（ρ≥1）时不外推，步长不变
                life.alpha = life.alpha / (2.0 * (1.0 - rho))
        else:                                  # 复算不是有限数：这一步不保留，信任减半
            with torch.no_grad():
                for p, q in zip(life.params, backup):
                    p.copy_(q)
            life.alpha = life.alpha / 2.0
    return l0, rho


def save(name, life, carry, xi, tr, feeder, step, tokens, run_sec, calibrated):
    path = os.path.join(ROOT, name + ".pt")
    tmp = path + ".tmp"
    torch.save({"params": [p.detach().cpu() for p in life.params], "gen": life.gen.get_state(),
                "alpha": life.alpha, "calibrated": calibrated, "carry": carry.cpu(), "xi": xi.cpu(), "tr": tr.cpu(),
                "feeder": feeder.state(), "step": step, "tokens": tokens, "run_sec": run_sec}, tmp)
    os.replace(tmp, path)


def load(name, life, dev):
    ck = torch.load(os.path.join(ROOT, name + ".pt"), weights_only=False)
    with torch.no_grad():
        for p, q in zip(life.params, ck["params"]):
            p.copy_(q.to(dev))
    life.gen.set_state(ck["gen"])
    life.alpha = float(ck["alpha"])
    return ck


def evaluate(life, hold, dev, with_reset=True):
    """固定留出集、预测态。正常前向，以及「每个事件前清零状态和预期」的前向。"""
    bits, tgt, el, rem = hold
    n = (bits.shape[0] - 1) // T
    rows, reps = EVAL_ROWS, max(n // EVAL_ROWS, 1)
    tr = life.tr_eval
    out = {}
    for mode in (("full", "reset") if with_reset else ("full",)):
        s = torch.zeros(rows, D, device=dev)
        xi = torch.zeros(rows, NX, device=dev)
        acc = np.zeros(7 + KMAX)
        for row in range(reps):
            idx = [(r * reps + row) * T for r in range(rows)]
            batch = prep(*[np.stack([a[i:i + T] for i in idx]) for a in (bits, tgt, el, rem)], dev)
            with torch.no_grad():
                _, s, xi, a = life.forward(*batch, psi_dev(0, T, dev), s, xi, tr, prefix_levels(tr), False, False,
                                           reset_each=(mode == "reset"))
            acc += np.array(a)
        n_pos = acc[5]
        out[mode] = {"ce": acc[0] / n_pos, "levels": acc[1] / n_pos, "time": acc[2] / n_pos, "remain": acc[3] / n_pos,
                     "fut": acc[4] / n_pos}
    return out


def probe(dev):
    """固定小批上的一次前向反传：打印损失、出生步长、各参数梯度和与梯度范数，用于 CPU 对 DML。"""
    life = Life(dev)
    rng = np.random.default_rng(3)
    nb, tt = 2, 4
    bits = rng.integers(-1, 2, (nb, tt, NX)).astype(np.float32)
    tgt = rng.integers(0, NCLS, (nb, tt))
    el = np.arange(tt)[None, :].repeat(nb, 0) + 3
    rem = el[:, ::-1] + 3
    batch = prep(bits, tgt, el, rem, dev)
    s = torch.zeros(nb, D, device=dev)
    xi = torch.zeros(nb, NX, device=dev)
    tr = torch.ones(nb, KMAX, device=dev)
    loss, *_ = life.forward(*batch, psi_dev(0, tt, dev), s, xi, tr, list(range(KMAX)), True, True)
    loss.sum().backward()
    out = [float(loss.sum().item()), life.alpha] + [float(p.grad.sum().item()) for p in life.params]
    out += [float(p.grad.pow(2).sum().sqrt().item()) for p in life.params]
    print(json.dumps({"dev": str(dev), "vals": ["%.8e" % x for x in out]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--save-at", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--batch", type=int, default=0)
    args = ap.parse_args()

    global B, T, KMAX, EVAL_EVERY, PRE_DOCS, PHASE1_SEC, TOTAL_SEC
    if args.cpu:
        dev = torch.device("cpu")
    else:
        import torch_directml
        dev = torch_directml.device()
    torch.set_num_threads(8)
    if args.probe:
        probe(dev)
        return
    if args.batch:
        B = args.batch

    suffix = "quick" if args.quick else "latest"
    logname = "check.log" if args.quick else "train.log"
    if args.quick:
        B, T, KMAX, EVAL_EVERY, PRE_DOCS = 4, 32, 2, 6, 256
    if args.minutes:
        PHASE1_SEC, TOTAL_SEC = args.minutes * 60 * 0.47, args.minutes * 60

    life = Life(dev)
    feeder = Feeder()
    hold = {}
    hz = holdout_arrays(feeder.hold_zh, EVAL_ROWS * T * 2 + 1)
    hc = holdout_arrays(feeder.hold_code, EVAL_ROWS * T * 2 + 1)
    step, tokens, run_sec, calibrated = 0, 0, 0.0, False
    s = torch.zeros(B, D, device=dev)
    xi = torch.zeros(B, NX, device=dev)
    tr = torch.zeros(B, KMAX, device=dev)
    path = os.path.join(ROOT, suffix + ".pt")
    log = open(os.path.join(ROOT, logname), "a", encoding="utf-8")
    if not args.fresh and os.path.exists(path):
        ck = load(suffix, life, dev)
        feeder.load(ck["feeder"])
        s, xi, tr = ck["carry"].to(dev), ck["xi"].to(dev), ck["tr"].to(dev)
        step, tokens, run_sec = int(ck["step"]), int(ck["tokens"]), float(ck["run_sec"])
        calibrated = bool(ck.get("calibrated", False))
        log.write(json.dumps({"event": "resume", "step": step, "tokens": tokens, "alpha": life.alpha}) + "\n")
    elif not args.quick:
        with open(os.path.join(ROOT, "birth.json"), "w", encoding="utf-8") as f:
            json.dump({"seed": SEED, "D": D, "DSEED": DSEED, "KMAX": KMAX, "B": B, "T": T,
                       "alpha_birth": life.alpha}, f)

    npar = sum(p.numel() for p in life.params)
    t_start = time.time()
    last_rho = None
    max_steps = args.steps if args.steps else 10 ** 9
    levels = list(range(KMAX))
    while step < max_steps:
        elapsed = run_sec + (time.time() - t_start)
        if elapsed > TOTAL_SEC:
            break
        phase = 1 if elapsed < PHASE1_SEC else 2
        bits, tgt, el, rem = feeder.block(phase)
        batch = prep(bits, tgt, el, rem, dev)
        psi = psi_dev(step * T, T, dev)
        loss, s_n, xi_n, st = life.forward(*batch, psi, s, xi, tr, levels, True, True, collect=True)
        reeval = (step % CHECK_EVERY == 0) or (not calibrated)
        l0, rho = update(life, loss.sum() / (B * T), (lambda: life.forward(*batch, psi, s, xi, tr, levels, True, False)[0].sum() / (B * T)) if reeval else None)
        s, xi = s_n, xi_n
        if rho is not None:
            last_rho = rho
            calibrated = calibrated or rho > 0
        if args.quick:
            log.write(json.dumps({"step": step + 1, "loss": repr(l0), "rho": rho, "alpha": life.alpha}) + "\n")
            log.flush()
        step += 1
        tokens += B * T
        if step % EVAL_EVERY == 0 or step == max_steps:
            wall = time.time() - t_start
            life.tr_eval = tr[:EVAL_ROWS].clone()
            rec = {"step": step, "tokens": tokens, "phase": phase, "alpha": life.alpha, "rho": last_rho,
                   "sec": round(run_sec + wall, 1), "tok_s": round(tokens / max(run_sec + wall, 1e-6), 1),
                   "params": npar, "width": float(life.E.abs().sum()),
                   "train_lvl": [round(x / (B * T), 4) for x in st[6:7 + KMAX]]}
            if not args.quick:
                rec["zh"], rec["code"] = evaluate(life, hz, dev), evaluate(life, hc, dev, with_reset=False)
                if feeder.counted >= COUNT_UNTIL and "unigram" not in hold:
                    p = (feeder.cls_count + 0.5) / (feeder.cls_count.sum() + 0.5 * NCLS)
                    lp = np.log(p)
                    hold["unigram"] = [float(-lp[hz[1]].mean()), float(-lp[hc[1]].mean())]
                rec["uniform"] = math.log(NCLS)
                if "unigram" in hold:
                    rec["unigram_zh"], rec["unigram_code"] = hold["unigram"]
                if "time_base" not in hold:
                    base = []
                    for h in (hz, hc):
                        ye, yr = np.log1p(h[2].astype(np.float64)), np.log1p(h[3].astype(np.float64))
                        base.append([0.5 * math.log(2 * math.pi * ye.var()) + 0.5, 0.5 * math.log(2 * math.pi * yr.var()) + 0.5])
                    hold["time_base"] = base
                rec["time_base_zh"], rec["time_base_code"] = hold["time_base"]
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if not args.quick:
                save("latest", life, s, xi, tr, feeder, step, tokens, run_sec + wall, calibrated)
        if args.save_at and step == args.save_at:
            save(suffix, life, s, xi, tr, feeder, step, tokens, run_sec + time.time() - t_start, calibrated)
            log.write(json.dumps({"event": "saved", "step": step}) + "\n")
            log.flush()
            if args.quick:
                break
    log.write(json.dumps({"event": "stop", "step": step, "tokens": tokens}) + "\n")
    log.close()


if __name__ == "__main__":
    main()
