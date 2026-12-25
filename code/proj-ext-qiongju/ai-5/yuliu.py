# -*- coding: utf-8 -*-
"""余流：只让「没被预测到的部分」流动。一个状态 x、一套方程、单一入口。

运行：C:\\权重研究\\gpu_env\\Scripts\\python.exe yuliu.py --minutes 150
"""
import argparse
import io
import json
import math
import os
import time

import numpy as np
import torch

ROOT = r'D:\语料\四类预训练语料_最终整理'
ZH_TRAIN = [
    r'01_中文语料\01_基础语言主料\18_CNewSum_原生现代中文长文\CNewSum_训练集_仅文章正文.jsonl',
    r'01_中文语料\01_基础语言主料\12_Chinese-Instruct_Firefly强教师中文\严格语言.jsonl',
    r'01_中文语料\01_基础语言主料\10_DeepSeek-V3-0324_GX中文语言\严格语言.jsonl',
    r'01_中文语料\01_基础语言主料\21_LCCC_自然社交多轮_强过滤\01_train\lccc_natural_dialogue_train.jsonl',
    r'01_中文语料\01_基础语言主料\13_Kimi-K2.5_SmolTalkCN\严格语言.jsonl',
    r'01_中文语料\01_基础语言主料\04_Qwen3-235B中文语言写作\中文语言_严格无CoT.jsonl',
]
ZH_VAL = r'01_中文语料\01_基础语言主料\05_GPT4o-Magpie中文语言表达\中文语言_严格.jsonl'
EN_TRAIN = [r'02_英文语料\01_基础语言主料\04_Gutenberg_CET6_B2C1_HumanProse\cet6_prose_00.jsonl',
            r'02_英文语料\01_基础语言主料\04_Gutenberg_CET6_B2C1_HumanProse\cet6_prose_01.jsonl']
EN_VAL = r'02_英文语料\01_基础语言主料\04_Gutenberg_CET6_B2C1_HumanProse\cet6_prose_02.jsonl'
VOCAB = r'D:\生命循环\vocab_stage1_fixed.json'
LOOK = 4096
BIRTH = 30.0      # 出生时每条迹的初值：logistic(30)=1，新生儿认为每一拍都最值得想，算满预算
BLK = 16          # 显卡一次并行的最小行数
TINY = torch.finfo(torch.float32).tiny     # 数值保护：只挡住概率下溢到 0 后取对数，取 float32 最小正规数


def text_of(rec):
    best = ''
    for v in rec.values():
        if isinstance(v, str) and len(v) > len(best):
            best = v
    return best


def make_enc(vocab):
    cmap = np.full(0x110000, -1, np.int64)
    for i, ch in enumerate(vocab):
        if len(ch) == 1:
            cmap[ord(ch)] = i
    def enc(t):
        a = cmap[np.frombuffer(t.encode('utf-32-le'), dtype=np.uint32)]
        return a[a >= 0]
    return enc


def soft(lg):
    c = lg.detach().max(1, keepdim=True).values
    p = torch.exp(lg - c)
    return p / p.sum(1, keepdim=True)


def timing(ids, nl):
    """流自身的两个时间真值：到下一个事件（换行）还隔几个输入；这个字上次出现距现在隔几个输入。"""
    B, T1 = ids.shape
    T = T1 - 1
    ar = np.arange(T)
    d1 = np.empty((B, T), np.float32)
    d2 = np.empty((B, T), np.float32)
    for b in range(B):
        row = ids[b]
        nlpos = np.nonzero(row[1:] == nl)[0]
        if len(nlpos):
            j = np.searchsorted(nlpos, ar, side='left')
            hit = j < len(nlpos)
            dist = np.where(hit, nlpos[np.minimum(j, len(nlpos) - 1)] - ar + 1, T - ar + LOOK)
        else:
            dist = T - ar + LOOK
        d1[b] = np.log1p(dist)
        last = {}
        age = np.empty(T, np.float64)
        for t in range(T):
            c = row[t]
            age[t] = t - last[c] if c in last else t + 1
            last[c] = t
        d2[b] = np.log1p(age)
    return d1, d2


def laplace_base(g):
    """时间的常数基线：不依赖任何上下文时，拉普拉斯负对数似然的最小值（纳特）。"""
    r = np.abs(g - np.median(g))
    return float(np.log(r.mean()) + 1.0)


class Docs:
    """真实语料的只读游标：各文件轮流取下一篇，取过的不再回头。"""

    def __init__(self, paths):
        self.files = [io.open(p, 'r', encoding='utf-8', errors='replace') for p in paths]
        self.i = 0

    def next(self):
        for _ in range(4 * len(self.files)):
            f = self.files[self.i]
            self.i = (self.i + 1) % len(self.files)
            line = f.readline()
            if not line:
                continue
            try:
                t = text_of(json.loads(line))
            except ValueError:
                continue
            if len(t) >= 20:
                return t
        return None

    def add(self, paths):
        self.files += [io.open(p, 'r', encoding='utf-8', errors='replace') for p in paths]


class Flow:
    """B 条并行的经历流；每条流内文档首尾相接，状态与时间痕迹跨文档延续。"""

    def __init__(self, B, T, docs, enc, V, nl):
        self.B, self.T, self.docs, self.enc, self.nl = B, T, docs, enc, nl
        self.buf = [np.zeros(0, np.int64) for _ in range(B)]
        self.last = [np.full(V, -1, np.int64) for _ in range(B)]
        self.pos = np.zeros(B, np.int64)

    def chunk(self):
        B, T, nl = self.B, self.T, self.nl
        ids = np.zeros((B, T + 1), np.int64)
        for s in range(B):
            while len(self.buf[s]) < T + 1 + LOOK:
                self.buf[s] = np.concatenate([self.buf[s], self.enc(self.docs.next() or ''), [nl]])
            ids[s] = self.buf[s][:T + 1]
        d1, d2 = timing(ids, nl)
        for s in range(B):
            p = self.pos[s] + np.arange(T)
            cur = ids[s, :T]
            last = self.last[s]
            age = p - last[cur]
            d2[s] = np.log1p(np.where(age < 0, p + 1, age))
            last[cur] = p
            self.pos[s] += T
            self.buf[s] = self.buf[s][T:]
        return ids, d1, d2

    def state(self):
        return {'buf': self.buf, 'last': self.last, 'pos': self.pos.copy(),
                'marks': [f.tell() for f in self.docs.files], 'idx': self.docs.i}

    def load(self, s):
        self.buf, self.last, self.pos = s['buf'], s['last'], s['pos']
        for f, m in zip(self.docs.files, s['marks']):
            f.seek(m)
        self.docs.i = s['idx']


def build_val(path, enc, nl, n_seq, L):
    a = []
    with io.open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            t = text_of(json.loads(line))
            if len(t) >= 200:
                a.append(np.concatenate([enc(t), [nl]]))
            if sum(len(x) for x in a) > n_seq * (L + 1):
                break
    a = np.concatenate(a)
    n = min(n_seq, len(a) // (L + 1))
    ids = np.stack([a[i * (L + 1):(i + 1) * (L + 1)] for i in range(n)])
    d1, d2 = timing(ids, nl)
    return ids, d1, d2


def needs(h):
    """need[:,c] 是第 c+1 拍的必要性 = 前面每一拍的保留因子连乘。"""
    out = [torch.ones_like(h[:, :1])]
    for j in range(h.shape[1] - 1):
        out.append(out[-1] * h[:, j:j + 1])
    return torch.cat(out, 1)


def policy(G, Khw):
    """E6：由每条流自己的迹给出这一块的思考计划。"""
    h = torch.sigmoid(G)
    nd = needs(h)
    w = nd / nd.sum(1, keepdim=True)
    hl = h[:, -1]
    tail = torch.where(hl < 1, nd[:, -1] * hl / (1 - hl), torch.full_like(hl, 1e30))
    C = nd.sum(1) + tail
    K = torch.maximum(torch.minimum(torch.floor(C + 0.5), torch.full_like(C, float(Khw))), torch.ones_like(C))
    return w, K, C


def plan(Kc):
    """E6 的批量执行：按要算的拍数把流从大到小排。ck[k]＝真正需要第 k 拍的行数；nk[k]＝补齐到整块后实际算的行数。"""
    Ks = Kc.cpu().tolist()
    order = sorted(range(len(Ks)), key=lambda i: -Ks[i])
    Ks = [Ks[i] for i in order]
    ck = [sum(1 for k in Ks if k > j) for j in range(int(Ks[0]))]
    nk = [min(len(Ks), int(math.ceil(c / BLK) * BLK)) for c in ck]
    ends = [len(Ks)] + ck
    parts = [(k, ends[k + 2], ends[k + 1]) for k in range(len(ck) - 1) if ends[k + 2] < ends[k + 1]]
    parts.append((len(ck) - 1, 0, ends[-1]))
    return np.array(order), nk, ck, parts


def trace_update(G, F, ce, bias, Kc, T):
    """E6 的迹：实测换算的权重与迹当前权重相差多少，就改多少；首次实测直接填入。"""
    J = G.shape[1]
    comp = torch.arange(J, device=G.device)[None, :] < Kc[:, None]
    CE = torch.where(comp, ce / T, torch.zeros_like(ce))
    prev = torch.cat([(bias / T)[:, None], CE[:, :-1]], 1)
    m = torch.where(comp, prev - CE, torch.zeros_like(CE))
    hold, hm = torch.sigmoid(G), torch.sigmoid(torch.where(comp, m, G))
    wo, wm = needs(hold), needs(hm)
    beta = 0.5 * (wm / wm.sum(1, keepdim=True) - wo / wo.sum(1, keepdim=True)).abs().sum(1, keepdim=True)
    return torch.where(comp, torch.where(F > 0, G + beta * (m - G), m), G), torch.where(comp, torch.ones_like(F), F), m


class YuLiu:
    """一个状态 x；t 里是全部可写的量（没有任何冻结区）。"""

    def __init__(self, V, d, B, dev):
        self.V, self.d, self.dev = V, d, dev
        g = 1.0 / math.sqrt(d)
        def rn(*s):
            return (torch.randn(*s) * g).to(dev)
        z = lambda *s: torch.zeros(*s).to(dev)
        self.t = {'E': rn(V, d), 'Wr': rn(d, d), 'Wc': rn(d, d), 'Wg': rn(d, d), 'Ur': rn(d, d), 'Uc': rn(d, d),
                  'wD': z(d), 'vD': z(d), 'br': z(d), 'bc': z(d), 'Wo': rn(V, d), 'bo': z(V), 'Wt': z(d, 4), 'bt': z(4)}
        for p in self.t.values():
            p.requires_grad_(True)
        self.x = z(B, d)

    def grow(self, n):
        """E8：保功能零扩——新坐标读出侧全零，输入侧小随机，生长前后的预测逐位相同。"""
        d0, d1, V = self.d, self.d + n, self.V
        g = 1.0 / math.sqrt(d1)
        def rr(*s):
            return (torch.randn(*s) * g).to(self.dev)
        zz = lambda *s: torch.zeros(*s).to(self.dev)
        with torch.no_grad():
            for name in ('Wr', 'Wc', 'Wg', 'Ur', 'Uc'):
                W = self.t[name].data
                self.t[name].data = torch.cat([torch.cat([W, rr(d0, n)], 1), torch.cat([rr(n, d0), rr(n, n)], 1)], 0)
            for name in ('E', 'Wo'):
                self.t[name].data = torch.cat([self.t[name].data, zz(V, n)], 1)
            self.t['Wt'].data = torch.cat([self.t['Wt'].data, zz(n, 4)], 0)
            for name in ('wD', 'vD'):
                self.t[name].data = torch.cat([self.t[name].data, rr(n)])
            for name in ('br', 'bc'):
                self.t[name].data = torch.cat([self.t[name].data, zz(n)])
            self.x = torch.cat([self.x, zz(self.x.shape[0], n)], 1)
        self.d = d1

    def read(self, x):
        t = self.t
        return (x * torch.sigmoid(x @ t['Wg'])) @ t['Wo'].T + t['bo']

    def run(self, ids, x, nk, ck, parts, ik, dtr, lrel, graph):
        """E3：同一个式子逐位推进。graph=True 只建状态链的计算图，字表大小的量留到反传重算。"""
        t = self.t
        kp = ik[:, None]
        rows_all, phats = [], []
        for i in range(ids.shape[1] - 1):
            e = t['E'][ids[:, i]]
            eps = e if not phats else e - phats[-1]
            row = []
            for k, n in enumerate(nk):
                xin = x[:n] if k == 0 else row[k - 1][:n]
                pre = xin @ t['Wr'] + t['br']
                cand = xin @ t['Wc'] + t['bc']
                if k == 0:
                    pre = pre + eps[:n] @ t['Ur'] + lrel * t['wD']
                    cand = cand + eps[:n] @ t['Uc'] + lrel * t['vD']
                a = torch.exp(-(dtr * kp[:n]) * torch.exp(pre))
                row.append(a * xin + (1.0 - a) * torch.tanh(cand))
            xf = torch.cat([row[k][lo:hi] for k, lo, hi in parts], 0)
            with torch.no_grad():
                phat = soft(self.read(xf)) @ t['E']
            if graph:
                phats.append(phat.requires_grad_(True))
                x = xf.detach().requires_grad_(True)      # 下一位置的输入叶子：位置之间梯度显式接力
                rows_all.append((row, xf, x))
            else:
                phats.append(phat)
                rows_all.append((row, xf))
                x = xf
        self.x_next = x.detach()
        return rows_all, phats

    def time_head(self, xf, d1, d2, gN):
        """E5 的时间头：μ、logσ 由状态给出，返回这一位的两项纳特数（求和）。"""
        mu = xf @ self.t['Wt'] + self.t['bt']
        e1, e2 = d1 - mu[:, 0], d2 - mu[:, 2]
        s1, s2 = torch.exp(-mu[:, 1]), torch.exp(-mu[:, 3])
        n = (mu[:, 1] + e1.abs() * s1).sum() + (mu[:, 3] + e2.abs() * s2).sum()
        if gN is not None:
            torch.autograd.backward(mu, torch.stack([-torch.sign(e1) * s1, 1.0 - e1.abs() * s1,
                                                     -torch.sign(e2) * s2, 1.0 - e2.abs() * s2], 1) / gN)
        return n

    def learn(self, rows_all, phats, ids, d1, d2, w, ck, Kc):
        """E5 的反传；同时得到每条流每一拍的 CE（给 E6 的迹用）。"""
        t = self.t
        E = t['E']
        dev = self.dev
        y = ids[:, 1:]
        B, T = y.shape
        J = w.shape[1]
        N = float(B * T)
        d1, d2 = d1.to(dev), d2.to(dev)
        d1, d2 = d1.to(dev), d2.to(dev)
        ce = torch.zeros(B, J, device=dev, dtype=torch.float32)
        mix, nll = torch.zeros((), device=dev, dtype=torch.float32), torch.zeros((), device=dev, dtype=torch.float32)
        with torch.no_grad():
            pb = torch.softmax(t['bo'], 0)
            bias_rows = -torch.log(pb.gather(0, y.reshape(-1))).reshape(B, T).sum(1)
        for i in range(T - 1, -1, -1):
            row, xf, xleaf = rows_all[i]
            yi = y[:, i]
            Py = torch.zeros(B, device=dev, dtype=torch.float32)
            xl, r_all, pv = [], [], []
            for k, n in enumerate(ck):
                with torch.no_grad():
                    p = soft(self.read(row[k][:n]))
                    py = p.gather(1, yi[:n][:, None])[:, 0]
                    Py[:n] = Py[:n] + w[:n, k] * py
                    ce[:n, k] = ce[:n, k] - torch.log(py)
                    pv.append((p, py))
            with torch.no_grad():
                for k, n in enumerate(ck):
                    p, py = pv[k]
                    onehot = (torch.arange(self.V, device=dev) == yi[:n][:, None]).float()
                    r_all.append((w[:n, k] * py / Py[:n])[:, None] * (p - onehot) / N)
            for k, n in enumerate(ck):
                a = row[k][:n].detach().requires_grad_(True)
                self.read(a).backward(r_all[k])
                xl.append(a)
            with torch.no_grad():
                mix = mix - torch.log(torch.maximum(Py, torch.full_like(Py, TINY))).sum()
            a = xf.detach().requires_grad_(True)
            g = phats[i].grad
            if g is not None:
                (soft(self.read(a)) @ E).backward(g)
            with torch.no_grad():
                nll = nll + self.time_head(a, d1[:, i], d2[:, i], None)
            self.time_head(a, d1[:, i], d2[:, i], N)
            gx = a.grad if i == T - 1 else a.grad + xleaf.grad
            grads = []
            for q, r_ in zip(xl, row):
                grads.append(q.grad if q.grad.shape[0] == r_.shape[0]
                             else torch.cat([q.grad, torch.zeros(r_.shape[0] - q.grad.shape[0], self.d, device=dev, dtype=torch.float32)]))
            torch.autograd.backward(list(row) + [xf], grads + [gx])
            rows_all[i] = None
        return ce, bias_rows, mix, nll

    def foresee(self, ids, d1, d2, Khw, dtr, lrel):
        """留出集：每条序列是一个新问题。第一个数据块迹为空，算满预算并实测；之后按自己的迹执行。两块分开记。"""
        dev = self.dev
        N, T1 = ids.shape
        T = T1 - 1
        half = T // 2
        ids = torch.as_tensor(np.asarray(ids)).to(dev)
        d1 = torch.as_tensor(np.asarray(d1, dtype=np.float32))
        d2 = torch.as_tensor(np.asarray(d2, dtype=np.float32))
        pb = torch.softmax(self.t['bo'].detach(), 0)
        G = torch.full((N, Khw + 1), BIRTH, device=dev, dtype=torch.float32)
        F = torch.zeros_like(G)
        out = []
        for lo, hi in ((0, half), (half, T)):
            w, K, _ = policy(G, Khw)
            order, nk, ck, parts = plan(K + 1)
            o = torch.from_numpy(order).to(dev)
            inv = torch.from_numpy(np.argsort(order)).to(dev)
            wo, Ko = w[o], K[o]
            ik = torch.from_numpy(1.0 / np.asarray(K.cpu())[order]).to(dev).float()
            ids_o = ids[o]
            d1_o, d2_o = d1[torch.from_numpy(order)].to(dev), d2[torch.from_numpy(order)].to(dev)
            rows_all, _ = self.run(ids_o[:, lo:hi + 1], torch.zeros(N, self.d, device=dev, dtype=torch.float32), nk, ck, parts, ik, dtr,
                                   lrel, False)
            ce = torch.zeros(N, Khw + 1, device=dev, dtype=torch.float32)
            bias_rows = torch.zeros(N, device=dev, dtype=torch.float32)
            mix, nll = torch.zeros((), device=dev, dtype=torch.float32), torch.zeros((), device=dev, dtype=torch.float32)
            with torch.no_grad():
                for j, (row, xf) in enumerate(rows_all):
                    yi = ids_o[:, lo + j + 1]
                    Py = torch.zeros(N, device=dev, dtype=torch.float32)
                    for k, n in enumerate(ck):
                        p = soft(self.read(row[k][:n]))
                        py = p.gather(1, yi[:n][:, None])[:, 0]
                        Py[:n] = Py[:n] + wo[:n, k] * py
                        ce[:n, k] = ce[:n, k] - torch.log(py)
                    bias_rows = bias_rows - torch.log(pb.gather(0, yi))
                    mix = mix - torch.log(torch.maximum(Py, torch.full_like(Py, TINY))).sum()
                    nll = nll + self.time_head(xf, d1_o[:, lo + j], d2_o[:, lo + j], None)
                G, F, _ = trace_update(G, F, ce[inv], bias_rows[inv], K + 1, hi - lo)
                eff = (wo.sum(1)) ** 2 / (wo * wo).sum(1)
            n = float(N * (hi - lo))
            out.append({'ce': mix.item() / n, 'ce_bias': bias_rows.sum().item() / n, 't1t2': nll.item() / n,
                        'rows_passes': int(sum(nk) * (hi - lo)), 'K_eff': eff.mean().item(),
                        'K_hist': np.bincount((K + 1).cpu().numpy().astype(np.int64), minlength=Khw + 2).tolist()})
        return {'first': out[0], 'rest': out[1]}


def consequence(a, delta, reg, bm, cap):
    """E7 的后果。把自己每一步记下来：步长 a，以及它转移到下一步经历上的效果 delta（每个输入少付的纳特，可为负）。
    迁移遵循过原点的二次律 delta = Sf·a − q·a²：用加权最小二乘拟合，下一步取这条曲线的最高点。
    旧经历的权重按方向自身的变动 bm 遗忘。cap 是步长的上界（出生步长）。返回步长倍数。"""
    f, a2, a3, a4, ad, a2d = 1.0 - bm, *reg
    a2, a3, a4, ad, a2d = a2 * f + a * a, a3 * f + a ** 3, a4 * f + a ** 4, ad * f + a * delta, a2d * f + a * a * delta
    reg = [a2, a3, a4, ad, a2d]
    det = a2 * a4 - a3 * a3
    if det > 1e-9 * a2 * a4:                 # 数值保护：经历里出现过不同的步长（否则行列式只是舍入误差）
        q = (a3 * ad - a2 * a2d) / det
        sf = (ad + a3 * q) / a2
        if q > 0 and sf > 0:
            return min(sf / (2.0 * q), cap) / a, reg, 'fit'
    mean = ad / a2                            # 只经历过一个步长：看它平均能不能迁移；最多到上界
    return min(2.0 * a, cap) / a if mean > 0 else 0.5, reg, 'explore'


class Step:
    """E7：对每个张量同一条律。方向＝自己梯度史里一致的部分；步长由上一步的实测后果校正。"""

    def __init__(self, model):
        self.s = {name: {} for name in model.t}
        sq, cnt = torch.zeros((), device=model.dev, dtype=torch.float32), 0
        with torch.no_grad():
            for p in model.t.values():
                sq = sq + (p * p).sum()
                cnt += p.numel()
        self.birth = (sq / cnt).item()   # 出生步长＝权重的均方：一步最多让一个预激活改变约一个单位
        self.alpha = {name: self.birth for name in model.t}

    def slope(self, model):
        """用这一批的梯度更新各张量自己的迹并给出方向；返回沿整步的斜率（每个输入的纳特数）和方向自身的相对变动。"""
        S = torch.zeros((), device=model.dev, dtype=torch.float32)
        move, size = torch.zeros((), device=model.dev, dtype=torch.float32), torch.zeros((), device=model.dev,
                                                                                          dtype=torch.float32)
        with torch.no_grad():
            for name, p in model.t.items():
                s, g = self.s[name], p.grad
                if not s:
                    m, v = g, g * g
                else:
                    beta = s['dn'] / torch.where(s['nrm'] > 0, s['nrm'], torch.ones_like(s['nrm']))
                    m, v = (1 - beta) * s['m'] + beta * g, (1 - beta) * s['v'] + beta * g * g
                    move = move + (m - s['m']).norm()
                size = size + m.norm()
                D = torch.where(v > 0, m * torch.rsqrt(torch.where(v > 0, v, torch.ones_like(v))), torch.zeros_like(v))
                S = S + self.alpha[name] * (g * D).sum()
                s.update(m=m, v=v, D=D)
        return S.item(), (move / size).item()

    def apply(self, model):
        with torch.no_grad():
            for name, p in model.t.items():
                s = self.s[name]
                dth = -self.alpha[name] * s['D']
                p.add_(dth)
                s.update(dn=(dth * dth).sum().sqrt(), nrm=(p * p).sum().sqrt())

    def scale(self, mu):
        for name in self.alpha:
            self.alpha[name] *= mu

    def pad(self, name, shape):
        for k, v in list(self.s[name].items()):
            if v.shape and tuple(v.shape) != tuple(shape):
                new = torch.zeros(shape, device=v.device, dtype=torch.float32)
                new[tuple(slice(0, s) for s in v.shape)] = v
                self.s[name][k] = new

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=150)
    ap.add_argument('--B', type=int, default=64)
    ap.add_argument('--T', type=int, default=128)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--K', type=int, default=4, help='硬件预算：用于预测的最大思考拍数（显存/时间，不是模型常数）')
    ap.add_argument('--en-after', type=float, default=60, help='多少分钟后英文进入经历流')
    ap.add_argument('--every', type=int, default=25, help='每隔多少块量一次留出集')
    ap.add_argument('--log', default=r'D:\穷举\ai-5\训练.log')
    ap.add_argument('--body', default=r'D:\穷举\ai-5\body')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--device', default='dml', help='在哪条计算路径上跑：dml 或 cpu（运行参数，取当时实测更快的一条）')
    a = ap.parse_args()
    dev = torch_directml.device() if a.device == 'dml' else a.device
    torch.manual_seed(5)
    vocab = json.load(io.open(VOCAB, 'r', encoding='utf-8'))
    V, nl = len(vocab), vocab.index('\n')
    enc = make_enc(vocab)
    J = a.K + 1
    log = io.open(a.log, 'a', encoding='utf-8')

    def put(rec):
        log.write(json.dumps(rec, ensure_ascii=False) + '\n')
        log.flush()

    docs = Docs([os.path.join(ROOT, p) for p in ZH_TRAIN])
    flow = Flow(a.B, a.T, docs, enc, V, nl)
    val = build_val(os.path.join(ROOT, ZH_VAL), enc, nl, 64, 256)
    enval = build_val(os.path.join(ROOT, EN_VAL), enc, nl, 64, 256)
    for name, (ids, d1, d2) in (('zh', val), ('en', enval)):
        put({'val_set': name, 'seq': int(ids.shape[0]), 'tok': int(ids.size),
             't1_base': [laplace_base(d1[:, :128]), laplace_base(d1[:, 128:])],
             't2_base': [laplace_base(d2[:, :128]), laplace_base(d2[:, 128:])]})
    model = YuLiu(V, a.d, a.B, dev)
    opt = Step(model)
    G = torch.full((a.B, J), BIRTH, device=dev, dtype=torch.float32)
    F = torch.zeros_like(G)
    cnt = {'c': 0, 'tok': 0, 'dt_sum': 0.0, 'dt_n': 0, 'u_sum': 0.0, 'best_u': 1e30, 'u_grow': None,
           'grow': 0, 'en': False, 'S': 0.0, 'L': 0.0, 'bm': 0.0, 'a': 0.0, 'reg': [0.0] * 5}
    if a.resume:
        ck = torch.load(a.body + '.pt')
        model.d = ck['d']
        model.t = {k: v.to(dev).requires_grad_(True) for k, v in ck['t'].items()}
        model.x = ck['x'].to(dev)
        opt.s = {n: {k: v.to(dev) for k, v in s.items()} for n, s in ck['opt'].items()}
        opt.alpha = ck['alpha']
        G, F, cnt = ck['G'].to(dev), ck['F'].to(dev), ck['cnt']
        if cnt['en']:
            docs.add([os.path.join(ROOT, p) for p in EN_TRAIN])
        flow.load(ck['flow'])
        put({'resume': True, 'chunk': cnt['c'], 'tok': cnt['tok'], 'd': model.d})
    else:
        torch.save({'t': {k: v.cpu() for k, v in model.t.items()}, 'd': model.d}, a.body + '_出生.pt')

    def snapshot():
        ck = {'t': {k: v.detach().cpu() for k, v in model.t.items()}, 'd': model.d, 'x': model.x.detach().cpu(),
              'opt': {n: {k: v.cpu() for k, v in s.items()} for n, s in opt.s.items()}, 'alpha': dict(opt.alpha),
              'G': G.cpu(), 'F': F.cpu(), 'cnt': dict(cnt), 'flow': flow.state()}
        torch.save(ck, a.body + '.tmp')
        os.replace(a.body + '.tmp', a.body + '.pt')

    put({'start': time.strftime('%Y-%m-%d %H:%M:%S'), 'B': a.B, 'T': a.T, 'd': a.d, 'V': V, 'K_hw': a.K,
         'resume': a.resume, 'params': sum(p.numel() for p in model.t.values())})
    t_start = time.perf_counter()
    dtr = cnt.get('dtr', 1.0)
    reg = cnt['reg']
    while (time.perf_counter() - t_start) / 60 < a.minutes:
        if not cnt['en'] and (time.perf_counter() - t_start) / 60 >= a.en_after:
            docs.add([os.path.join(ROOT, p) for p in EN_TRAIN])
            cnt['en'] = True
            put({'english_enters_stream': True, 'chunk': cnt['c'], 'tok': cnt['tok']})
        c0 = time.perf_counter()
        ids, d1, d2 = flow.chunk()
        w, K, C = policy(G, a.K)
        order, nk, ck, parts = plan(K + 1)
        o = torch.from_numpy(order).to(dev)
        ids_o = torch.from_numpy(ids[order]).to(dev)
        d1_o = torch.from_numpy(d1[order])
        d2_o = torch.from_numpy(d2[order])
        Ko = K[o]
        ik = torch.from_numpy(1.0 / np.asarray(K.cpu())[order]).to(dev).float()
        with torch.no_grad():
            G, F, model.x = G[o], F[o], model.x[o]
        rows_all, phats = model.run(ids_o, model.x, nk, ck, parts, ik, dtr, math.log(dtr), True)
        model.x = model.x_next
        ce, bias_rows, mix, nll = model.learn(rows_all, phats, ids_o, d1_o, d2_o, w[o], ck, Ko + 1)
        n = float(a.B * a.T)
        here = mix.item() / n        # E7 的后果用字损失来量：时间项在相邻两批间随文档排版波动数纳特，淹没了步子的效果
        if cnt['c'] > 1 and cnt['S'] > 0:
            mu, reg, kind = consequence(cnt['a'], cnt['L'] - here, reg, cnt['bm'], opt.birth)
            opt.scale(mu)
        else:
            mu, kind = 1.0, 'birth'
        S, bm = opt.slope(model)
        if S > 0:
            opt.apply(model)
        cnt.update(S=S, L=here, bm=bm, a=opt.alpha[next(iter(opt.alpha))], reg=reg)
        secs = time.perf_counter() - c0
        dt = secs / a.T
        cnt['c'] += 1
        cnt['tok'] += int(a.B * a.T)
        cnt['dt_sum'] += dt
        cnt['dt_n'] += 1
        with torch.no_grad():
            G, F, _ = trace_update(G, F, ce, bias_rows, Ko + 1, a.T)
            comp = torch.arange(J, device=dev)[None, :] < (Ko + 1)[:, None]
            ce_f, bias_f, mix_f, nll_f = (ce / a.T).sum().item() / a.B, bias_rows.sum().item() / n, \
                mix.item() / n, nll.item() / n
            u = mix_f / bias_f
            rho = torch.minimum(torch.maximum((C[o] - a.K) / C[o], torch.zeros_like(C)),
                                torch.ones_like(C)).mean().item()
            alive = bool(torch.isfinite(mix).item() and torch.isfinite(ce).all().item()
                         and torch.isfinite(nll).item())
            grew = 0
            stall, paid = u >= cnt['u_sum'] / max(cnt['c'] - 1, 1), cnt['u_grow'] is None or cnt['best_u'] < cnt['u_grow']
            if alive and rho > 0 and stall and paid and cnt['c'] > 1:
                grew = int(math.ceil(model.d * rho))
                model.grow(grew)
                for name, p in model.t.items():
                    if opt.s[name]:
                        opt.pad(name, p.shape)
                cnt['grow'] += 1
                cnt['u_grow'] = cnt['best_u']
                put({'grow': grew, 'd': model.d, 'chunk': cnt['c'], 'rho': rho})
            cnt['u_sum'] += u
            cnt['best_u'] = min(cnt['best_u'], u)
            dtr = dt / (cnt['dt_sum'] / cnt['dt_n'])
            cnt['dtr'] = dtr
            inv = torch.from_numpy(np.argsort(order)).to(dev)
            G, F, model.x = G[inv], F[inv], model.x[inv]
        rec = {'c': cnt['c'], 'tok': cnt['tok'], 'secs': round(secs, 3), 'dt': dt, 'ce': mix_f, 'ce_bias': bias_f,
               'u': u, 't1t2': nll_f, 'rows_passes': int(sum(nk)), 'C': C.mean().item(), 'rho': rho,
               'S': S, 'mu': mu, 'kind': kind, 'alpha': opt.alpha[next(iter(opt.alpha))],
               'ce_j': [round(v, 4) for v in (ce / a.T).sum(0).tolist()],
               'rows_j': [int(v) for v in comp.sum(0).tolist()],
               'K_hist': np.bincount((Ko + 1).cpu().numpy().astype(np.int64), minlength=J + 1).tolist(), 'd': model.d,
               'finite': alive}
        if cnt['c'] % a.every == 0 or cnt['c'] == 1:
            rec.update({'val': model.foresee(val[0], val[1], val[2], a.K, dtr, math.log(dtr)),
                        'val_en': model.foresee(enval[0], enval[1], enval[2], a.K, dtr, math.log(dtr)),
                        'alpha': [round(opt.alpha[n_], 9) for n_ in model.t], 'birth': opt.birth,
                        'tok_s': cnt['tok'] / (time.perf_counter() - t_start),
                        'params': sum(p.numel() for p in model.t.values())})
            snapshot()
        put(rec)
        if not alive:
            put({'stop': 'non-finite', 'chunk': cnt['c']})
            break
    put({'end': time.strftime('%Y-%m-%d %H:%M:%S'), 'chunk': cnt['c'], 'tok': cnt['tok'], 'd': model.d})


if __name__ == '__main__':
    import torch_directml
    main()
