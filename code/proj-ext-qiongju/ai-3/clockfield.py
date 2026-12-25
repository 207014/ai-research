# -*- coding: utf-8 -*-
"""时钟场（ai-3）：一条规律的直接书写，单一入口。
python clockfield.py --tag 正式 --budget 6000   正式训练
python clockfield.py --tag 正式 --resume        从 最新.pt 原样续跑
"""
import sys, os, json, time, math, argparse, glob
import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
LAM = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
CORPUS = r'D:\语料\四类预训练语料_最终整理'
SRC = {
    'zh': [(CORPUS + r'\01_中文语料\01_基础语言主料\18_CNewSum_原生现代中文长文\CNewSum_训练集_仅文章正文.jsonl', 300e6),
           (CORPUS + r'\01_中文语料\01_基础语言主料\21_LCCC_自然社交多轮_强过滤\01_train\lccc_natural_dialogue_train.jsonl', 120e6),
           (CORPUS + r'\01_中文语料\01_基础语言主料\01_手写高质量中文\*.jsonl', 30e6)],
    'code': [(CORPUS + r'\03_代码语料\01_代码主料\Claude-Fable-5.1长程代码推理\fable5.1_5k_train.jsonl', 110e6)],
    'en': [(CORPUS + r'\02_英文语料\01_基础语言主料\04_Gutenberg_CET6_B2C1_HumanProse\cet6_prose_00.jsonl', 110e6)],
}
P, LAM0, CFG = {}, {}, {}
DEV = None
CK = T = B = 0
HOD = []
ONES = {}
ARV = P1 = TP1 = None
LOG = None


# ---------------- 语料：单向流，文档级留出 ----------------
def doc_text(o):
    t = o.get('text')
    if isinstance(t, str) and t:
        return t
    ms = o.get('messages')
    if isinstance(ms, list):
        return '\n'.join(str(m.get('content', '')) for m in ms if isinstance(m, dict))
    return None


def load_domain(files, cap_total):
    docs, n = [], 0
    for pat, cap in files:
        for path in (sorted(glob.glob(pat)) if '*' in pat else [pat]):
            if n >= cap_total or not os.path.exists(path):
                continue
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if n >= min(cap, cap_total):
                        break
                    try:
                        t = doc_text(json.loads(line))
                    except Exception:
                        continue
                    b = t.encode('utf-8') if t else b''
                    if len(b) >= 200:
                        docs.append(b)
                        n += len(b)
    return docs


def build_corpus(B, Be, T, nw, capmul):
    lanes, evals, meta = {}, {}, {}
    for dom in ('zh', 'code', 'en'):
        docs = load_domain([(p, c * capmul) for p, c in SRC[dom]], 300e6 * capmul)
        hold = [b for j, b in enumerate(docs) if j % 16 == 7]
        train = [b for j, b in enumerate(docs) if j % 16 != 7]
        lanes[dom] = [[b for j, b in enumerate(train) if j % B == i] for i in range(B)]
        buf = b''.join(b + b'\n' for b in hold[:4000])
        evals[dom] = None
        if len(buf) >= T * 4:
            nb = min(Be, (len(buf) - 1) // (T * nw))
            evals[dom] = np.frombuffer(buf[:nb * T * nw], dtype=np.uint8).reshape(nb, T * nw).copy()
        meta[dom] = {'docs': len(docs), 'train_bytes': sum(len(b) for b in train),
                     'eval_bytes': 0 if evals[dom] is None else int(evals[dom].size)}
    return lanes, evals, meta


def eval_baselines(arr):
    """同一留出流上的参照：前一半窗口数出字节频率与相邻字节条件频率，在后一半（模型读数的同一批位置）上计损失。"""
    a = arr.reshape(-1)
    n = (a.size // (2 * T)) * T
    tr, te = a[:n], a[n:]
    cu = np.bincount(tr, minlength=256).astype(np.float64)
    pu = (cu + 1.0) / (cu.sum() + 256.0)
    big = np.zeros((256, 256))
    np.add.at(big, (tr[:-1], tr[1:]), 1.0)
    pb = (big + pu[None, :]) / (big.sum(1)[:, None] + 1.0)
    return {'unigram': float(-np.log(pu[te]).mean()), 'bigram': float(-np.log(pb[te[:-1], te[1:]]).mean())}


def cjk_ce(ce, ids):
    a = ids.astype(np.uint16)
    lead = (a >= 0xE4) & (a <= 0xE9)
    cont = (a >= 0x80) & (a <= 0xBF)
    ok = lead[:-2] & cont[1:-1] & cont[2:]
    if ok.sum() == 0:
        return float('nan')
    return float(np.mean(ce[:-2][ok] + ce[1:-1][ok] + ce[2:][ok]))


def auc(score, label):
    n1 = int(label.sum()); n = len(label); n0 = n - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort'); s = score[order]
    ranks = np.empty(n); i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fetch(lanes, ls, B, T, dom):
    out = np.full((B, T), 10, dtype=np.uint8)
    for i in range(B):
        buf, st = ls['buf'][i], ls['st'][i]
        while len(buf) - st['pos'] < T:
            b = None
            for dm in [dom] + [x for x in ('zh', 'code', 'en') if x != dom]:
                c = st['cur'].get(dm, 0)
                if c < len(lanes[dm][i]):
                    b = lanes[dm][i][c]; st['cur'][dm] = c + 1
                    break
            if b is None:
                break
            buf += b + b'\n'
        seg = bytes(buf[st['pos']:st['pos'] + T])
        out[i, :len(seg)] = np.frombuffer(seg, dtype=np.uint8)
        st['pos'] += len(seg)
        if st['pos'] > 1 << 20:
            del buf[:st['pos']]; st['pos'] = 0
    return out


def log(**kw):
    def f(x):
        if isinstance(x, (np.floating, np.integer)):
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        return str(x)
    with open(LOG, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(kw, ensure_ascii=False, default=f) + '\n')


# ---------------- 种子 ----------------
def seed_params(d, m, d0, K, gen):
    g = lambda a, b: (torch.randn(a, b, generator=gen) / math.sqrt(b)).to(DEV).requires_grad_(True)
    E = torch.randn(256, d, generator=gen).to(DEV) / math.sqrt(d0)
    E[:, d0:] = 0
    P.clear(); LAM0.clear()
    P['E'] = E.requires_grad_(True)
    for k in range(K):
        P[f'Win{k}'] = g(d, d); P[f'Wg{k}'] = g(d + 1, d); P[f'W1{k}'] = g(d + 1, m); P[f'W2{k}'] = g(m, d)
    for j, kh in HOD:
        P[f'D{j}'] = g(d + 1, d)


def seed_clocks(K, d, dtau0, gen):
    for k in range(K):
        P[f'a{k}'] = (math.log(dtau0) + torch.rand(d, generator=gen) * math.log(T)).to(DEV).requires_grad_(True)


def measure_lam0():
    """E8 的先验方差：初始化后该参数的实测方差。岭系数＝本块误差信号的均方 ÷ 它。"""
    for n, t in P.items():
        x = t.detach().cpu().double()
        v = float(x.pow(2).mean() - x.mean() ** 2)
        LAM0[n] = v if v > 0 else 1.0


def new_carry(Bb, d, K):
    z = lambda *s: torch.zeros(*s, device=DEV)
    return {'H': [z(Bb, d) for _ in range(K)], 'D': [torch.ones(Bb, d, device=DEV) for _ in range(K)],
            'xp': [z(Bb, d) for _ in range(K)], 'xpl': z(Bb, d),
            'tn': z(Bb, K - 1), 'td': z(Bb, K - 1), 'rn': z(Bb, K - 1)}


def ones(n):
    if n not in ONES:
        ONES[n] = torch.ones(n, T, 1, device=DEV)
    return ONES[n]


def cache(Bb, Tt):
    global ARV, P1, TP1, HOD
    ARV = torch.arange(256, device=DEV).view(1, 1, 256)
    t = torch.arange(Tt, device=DEV, dtype=torch.float32)
    P1 = (t[:, None] - t[None, :]).clamp(min=0)
    TP1 = t + 1
    HOD = [(j, kh) for j, kh in enumerate(LAM) if kh < Tt]
    ONES.clear()


# ---------------- 前向：E1–E7 ----------------
def trace(r, k, H0, D0, dtau):
    """E2–E3：时钟归一叠加，逐拍递推 h_t=c⊙h_{t-1}+(1-c)⊙u_t 的并行闭式。"""
    Bb, Tt, d = r.shape
    rW = r @ P[f'Win{k}']
    pg = torch.cat([r, ones(Bb)], -1) @ P[f'Wg{k}']
    g = torch.sigmoid(pg)
    u = rW * g
    lc = -dtau * torch.exp(-P[f'a{k}'])
    cbb = torch.exp(lc).expand(Bb, Tt, d)
    lct = torch.log(cbb)[0].t()
    M = torch.exp(P1[None] * lct[:, :, None])
    N = torch.bmm(M, u.permute(2, 1, 0))
    cp = torch.exp(lct * TP1[None, :])
    N = N + cp[:, :, None] * H0.t()[:, None, :]
    Dn = M.sum(2)[:, :, None] + cp[:, :, None] * D0.t()[:, None, :]
    h = torch.cat([(H0 / D0)[:, None, :], (N[:, :-1] / Dn[:, :-1]).permute(2, 1, 0)], 1)
    return h, rW, g, u, pg, cbb, lc, N[:, -1, :].t(), Dn[:, -1, :].t()


def lse(x):
    m = x.max(-1, keepdim=True).values.detach()
    return m + (x - m).exp().sum(-1, keepdim=True).log()


def forward(ids, carry, dtau, cpos):
    Bb, Tt = ids.shape
    d, K = P['E'].shape[1], CK
    E = P['E']
    oh = (ids.unsqueeze(-1) == ARV).to(E.dtype)
    e = oh @ E
    ohg = oh[:, 1:]
    m0 = float(e.detach().pow(2).sum(-1).mean())
    r, Z, tk = e, 0.0, []
    for k in range(K):
        h, rW, g, u, pg, cbb, lc, Nl, Dl = trace(r, k, carry['H'][k], carry['D'][k], dtau)
        pre = torch.cat([h, ones(Bb)], -1) @ P[f'W1{k}']; q = Fn.silu(pre); fin = q @ P[f'W2{k}']; z = fin @ E.t()
        Z = z if k == 0 else Z + z
        ls = lse(Z)
        p = (Z - ls).exp()
        Ep = p @ E
        l = ls[:, :-1, 0] - (Z[:, :-1] * ohg).sum(-1)
        tk.append(dict(h=h, r=r, rW=rW, g=g, u=u, pg=pg, cbb=cbb, lc=lc, pre=pre, q=q, fin=fin, z=z, Z=Z,
                       l=l, rho=((e - Ep) ** 2).sum(-1) / m0, Ep=Ep,
                       Hn=torch.exp(lc)[None] * Nl + u[:, -1], Dn=torch.exp(lc)[None] * Dl + 1.0))
        if k < K - 1:
            r = e - torch.cat([carry['xp'][k][:, None, :], Ep[:, :-1]], 1)
    ce = sum(t_['l'].mean() for t_ in tk)            # 每一拍的累计预测都被真实后续打分（分层：浅拍自身就是完整预测）
    y = torch.cat([tk[0]['h'], ones(Bb)], -1)
    lh, preds = 0.0, []
    for j, kh in HOD:
        prod = y[:, :Tt - kh] @ P[f'D{j}']
        tgt = tk[0]['h'][:, kh:].detach()
        lh = lh + (prod - tgt).pow(2).mean() / float((tgt - tgt.mean((0, 1))).pow(2).mean())
        preds.append(prod)
    lh = lh / len(HOD)                                   # 时间流项对位移取平均：采样多少个位移不改变两类预测的相对分量
    ent = float((ls[:, :-1, 0] - (Z[:, :-1] * p[:, :-1]).sum(-1)).detach().mean())
    with torch.no_grad():
        ms = [float(t_['rho'].mean()) for t_ in tk]
        ret = torch.stack([torch.exp(tk[k + 1]['lc']).mean() for k in range(K - 1)])
        wgt = ret[:, None] ** (Tt - 2 - torch.arange(Tt - 1, device=DEV).to(E.dtype))[None, :]
        ben = torch.stack([(tk[k]['l'] - tk[k + 1]['l']).detach() for k in range(K - 1)])
        far = (ret ** Tt)[:, None]
        tn = far * carry['tn'].t() + (ben * wgt[:, None, :]).sum(-1)
        td = far * carry['td'].t() + wgt.sum(-1)[:, None].expand(K - 1, Bb)
        rn = far * carry['rn'].t() + (tk[0]['rho'].detach()[:, :Tt - 1][None] * wgt[:, None, :]).sum(-1)
        tr = (tn / td.clamp(min=1e-30)).t()
    return dict(L=ce + lh, ce=float(ce.detach()), ce_last=float(tk[-1]['l'].mean().detach()), tk=tk, e=e, oh=oh, ohg=ohg,
                y=y, preds=preds,
                Z=tk[-1]['Z'], ent=ent, m=ms, bens=ben.mean(-1).t(), tr=tr, tn=tn.t(), td=td.t(), rn=rn.t(),
                ret=ret, depth=1 + (tr > cpos).float().sum(1))


def carry_from(S):
    cn = new_carry(B, P['E'].shape[1], CK)
    with torch.no_grad():
        for k in range(CK):
            cn['H'][k] = S['tk'][k]['Hn'].detach()
            cn['D'][k] = S['tk'][k]['Dn'].detach()
            cn['xp'][k] = S['tk'][k]['Ep'][:, -1].detach()
        cn['tn'], cn['td'], cn['rn'] = S['tn'].detach(), S['td'].detach(), S['rn'].detach()
    return cn


# ---------------- E8：一条更新律 ----------------
def invs(A, lam):
    n = A.shape[0]
    return torch.linalg.inv(A.double().cpu() + lam * torch.eye(n, dtype=torch.float64)).to(A.device, A.dtype)


def solve(X, dY, s02):
    """岭回归解：d=-(XᵀX+λI)⁻¹Xᵀδ(δᵀδ+λI)⁻¹，λ＝本块误差信号的均方 ÷ 本块参数的实测方差（噪声方差 ÷ 先验方差）。
    先验方差在初始化后实测，不是手敲的数。
    单位步＝本块自己的先验尺度：方向的均方根不超过种子实测标准差。"""
    lam = float(dY.detach().pow(2).mean()) / s02
    dd = -invs(X.t() @ X, lam) @ (X.t() @ dY) @ invs(dY.t() @ dY, lam)
    r = float(dd.detach().pow(2).mean().sqrt())      # 单位步＝本块自己的先验尺度（种子实测标准差）
    dd = dd * (math.sqrt(s02) / r) if r > math.sqrt(s02) else dd
    return dd


def direction(S):
    """每个线性块解自己的岭回归：d=-(XᵀX+λI)⁻¹Xᵀδ(δᵀδ+λI)⁻¹。返回方向 D 与梯度 G。"""
    tk, K, D, G = S['tk'], CK, {}, {}
    E = P['E']; d = E.shape[1]
    r2 = lambda x, n: x.reshape(-1, n)
    tg = [t['z'] for t in tk] + [t['u'] for t in tk] + [t['cbb'] for t in tk] + S['preds'] + [E]
    gr = torch.autograd.grad(S['L'], tg)
    dz, du, dc = gr[0:K], gr[K:2 * K], gr[2 * K:3 * K]
    dprod, gE = gr[3 * K:3 * K + len(S['preds'])], gr[-1]
    de = torch.zeros_like(S['e'])
    for k in range(K):        # 每一拍的输入 r^k 都是 e 的回环：δe＝Σ_k（迹路＋门路），由 δu 和前向值直接写出
        t = tk[k]
        de = de + (du[k] * t['g']) @ P[f'Win{k}'].t() + (du[k] * t['rW'] * t['g'] * (1 - t['g'])) @ P[f'Wg{k}'][:d].t()
    oh2 = r2(S['oh'], 256); de2 = r2(de, d)
    finc = torch.cat([r2(t['fin'], d) for t in tk]); dzc = torch.cat([r2(dz[k], 256) for k in range(K)])
    D['E'] = solve(oh2, de2, LAM0['E']) + solve(finc, dzc, LAM0['E']).t()
    G['E'] = gE
    for k in range(K):
        t = tk[k]
        sg = torch.sigmoid(t['pre'])
        dq = dz[k] @ E
        dpre = dq * sg * (1 + t['pre'] * (1 - sg))
        df, dpg = du[k] * t['g'], du[k] * t['rW'] * t['g'] * (1 - t['g'])
        Xq, Xh, Xr = r2(t['q'], t['q'].shape[-1]), r2(torch.cat([t['h'], ones(t['h'].shape[0])], -1), d + 1), r2(t['r'], d)
        Xg = r2(torch.cat([t['r'], ones(t['r'].shape[0])], -1), d + 1)
        Yq, Yh, Yr, Yg = r2(dq, d), r2(dpre, dpre.shape[-1]), r2(df, d), r2(dpg, d)
        for n, X, Y in ((f'W2{k}', Xq, Yq), (f'W1{k}', Xh, Yh), (f'Win{k}', Xr, Yr), (f'Wg{k}', Xg, Yg)):
            G[n] = X.t() @ Y
            D[n] = solve(X, Y, LAM0[n])
        da = dc[k][0] * torch.exp(t['lc'])[None] * (-t['lc'])[None]
        lac = float(da.detach().pow(2).mean()) / LAM0[f'a{k}']
        G[f'a{k}'] = da.sum(0)
        dd = -G[f'a{k}'] / ((da.pow(2).sum(0) + lac) * (T + lac))
        mx = float(dd.abs().max())
        D[f'a{k}'] = dd / mx if mx > 1 else dd
    for i, (j, kh) in enumerate(HOD):
        Xj = r2(torch.cat([tk[0]['h'][:, :T - kh], ones(tk[0]['h'].shape[0])[:, :T - kh]], -1), d + 1)
        Yj = r2(dprod[i], d)
        G[f'D{j}'] = Xj.t() @ Yj
        D[f'D{j}'] = solve(Xj, Yj, LAM0[f'D{j}'])
    return D, G


def first_order(F0, F1):
    """下一窗口上沿方向的一阶改变量与 Fisher 曲率（由两次前向精确算出，不需反传）。"""
    p0 = (F0['Z'][:, :-1] - lse(F0['Z'][:, :-1])).exp()
    dZ = F1['Z'][:, :-1] - F0['Z'][:, :-1]
    mu = (p0 * dZ).sum(-1, keepdim=True)
    num = -((p0 - F0['ohg']) * dZ).sum()
    cur = (p0 * (dZ - mu).pow(2)).sum()
    for i, (j, kh) in enumerate(HOD):
        tgt = F0['tk'][0]['h'][:, kh:].detach()
        var = float((tgt - tgt.mean((0, 1))).pow(2).mean())
        dpr = F1['preds'][i] - F0['preds'][i]
        num = num - (2.0 / (dpr.numel() * var * len(HOD))) * ((F0['preds'][i] - tgt) * dpr).sum()
        cur = cur + (2.0 / (dpr.numel() * var * len(HOD))) * dpr.pow(2).sum()
    return float(num), float(cur)


def train_step(ids, nxt, carry, dtau, cpos):
    """方向来自当前窗口；长度在下一窗口（方向没见过的经历）上量。
    抛物线最小点与高斯–牛顿长度取小，且不超过探针点（只在量过的线段以内走）；要走的那一点再量一次，更低才走。"""
    S = forward(ids, carry, dtau, cpos)
    D, G = direction(S)
    old = {n: P[n].detach().clone() for n in P}
    with torch.no_grad():
        cB = carry_from(S)

        def at(a):
            for n in P:
                P[n].copy_(old[n] + a * D[n])
            return forward(nxt, cB, dtau, cpos)

        SB = at(0.0)
        L0 = float(SB['L'])
        unit = 1.0
        while True:
            Sp = at(unit)
            L1 = float(Sp['L'])
            if math.isfinite(L1) or unit < 1e-290:      # 探针点越出有限范围：对半回退到第一个有限点
                break
            unit *= 0.5
        num, cur = first_order(SB, Sp)
        a_gn = num / cur if cur > 0 else float('inf')
        a_gn = a_gn if (a_gn > 0 and math.isfinite(a_gn)) else float('inf')
        Lp = -num * unit                                 # 下一窗口上沿探针方向的一阶改变量（精确）
        h = 2.0 * (L1 - L0 - Lp)
        a_sec = -Lp / h if h > 0 else float('inf')
        if Lp >= 0:
            alpha = 0.0
        elif h > 0:
            alpha = min(a_sec, a_gn, 1.0) * unit
        else:
            alpha = unit if L1 < L0 else 0.0
        Lq = None
        if alpha > 0 and not (alpha == unit and L1 < L0):   # 要走的点没量过：量它，更低才走
            Sq = at(alpha)
            Lq = float(Sq['L'])
            if not Lq < L0:
                alpha = 0.0
        at(alpha)
    return S, dict(ce=S['ce_last'], ce_depths=S['ce'], L=float(S['L']), L0=L0, L1=L1, Lq=Lq, Lp=float(Lp), a_gn=a_gn,
                   a_sec=a_sec, alpha=alpha, unit=unit, ent=S['ent'],
                   m=S['m'], bens=S['bens'].cpu().numpy().mean(0).tolist(), tr=S['tr'].cpu().numpy().mean(0).tolist(),
                   depth_stream=S['depth'].cpu().numpy().tolist(), ret=S['ret'].cpu().numpy().tolist())


def width_eff():
    lam = P['E'].detach().pow(2).sum(0)
    return float(lam.sum() ** 2 / lam.pow(2).sum())


def nparams():
    return int(sum(t.numel() for t in P.values()))


# ---------------- 预测态：按每条流的迹决定实际执行的思绪拍（E7） ----------------
def run_live(ids, cl, dtau, cpos):
    with torch.no_grad():
        Bb, Tt = ids.shape
        d, K, E = P['E'].shape[1], CK, P['E']
        oh = (ids.unsqueeze(-1) == ARV).to(E.dtype)
        e = oh @ E
        m0 = float(e.pow(2).sum(-1).mean())
        xpl = cl['xpl']
        ret = torch.stack([torch.exp(-dtau * torch.exp(-P[f'a{k + 1}'])).mean() for k in range(K - 1)])
        tr = cl['tn'] / cl['td'].clamp(min=1e-30)
        rb = cl['rn'] / cl['td'].clamp(min=1e-30)
        EpCur = e.new_zeros(Bb, Tt, d)
        Z = e.new_zeros(Bb, Tt, 256)
        active = torch.ones(Bb, Tt, dtype=torch.bool, device=DEV)
        ohf = oh.reshape(-1, 256)
        tn = (ret[:, None] ** Tt) * cl['tn'].t()
        td = (ret[:, None] ** Tt) * cl['td'].t()
        rn = torch.zeros(K - 1, Bb, device=DEV)
        rn[0] = (ret[0] ** Tt) * cl['rn'][:, 0]
        r = torch.cat([e[:, :1] - xpl[:, None, :], e[:, 1:] - EpCur[:, :-1]], 1)
        nks, ms = [], []
        for k in range(K):
            h, rW, g, u, pg, cbb, lc, Nl, Dl = trace(r, k, cl['H'][k], cl['D'][k], dtau)
            cl['H'][k] = torch.exp(lc)[None] * Nl + u[:, -1]
            cl['D'][k] = torch.exp(lc)[None] * Dl + 1.0
            if k == 0:
                hall0 = h
            nks.append(active.sum(1).cpu().numpy())
            idx = active.reshape(-1).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                ms.append(ms[-1]); continue
            hr = h.reshape(-1, d)[idx]
            z = Fn.silu(torch.cat([hr, torch.ones(idx.numel(), 1, device=DEV)], -1) @ P[f'W1{k}']) @ P[f'W2{k}'] @ E.t()
            Zv = Z.view(-1, 256)
            Zb = Zv[idx].clone()
            Zv[idx] += z
            Zi = Zv[idx]
            Ep = (Zi - lse(Zi)).exp() @ E
            EpCur.view(-1, d)[idx] = Ep
            rho = ((e.reshape(-1, d)[idx] - Ep) ** 2).sum(-1) / m0
            ms.append(float(rho.mean()))
            tp = idx % Tt
            vm = tp < Tt - 1
            if vm.any():
                oht = ohf[idx[vm] + 1]
                w = ret[max(k - 1, 0)] ** (Tt - 2 - tp[vm].to(E.dtype))
                bv = idx[vm] // Tt
                if k > 0:
                    lprev = lse(Zb[vm])[..., 0] - (Zb[vm] * oht).sum(-1)
                    lnew = lse(Zi[vm])[..., 0] - (Zi[vm] * oht).sum(-1)
                    tn[k - 1].index_add_(0, bv, w * (lprev - lnew)); td[k - 1].index_add_(0, bv, w)
                else:
                    rn[0].index_add_(0, bv, w * rho[vm])
            if k < K - 1:
                b = idx // Tt
                ratio = rho / rb[b, k].clamp(min=1e-30)
                # 迹里还没有这一拍的证据（新流）：先想，想过了才有迹可循
                active.view(-1)[idx] = (cl['td'][b, k] == 0) | (tr[b, k] * ratio > cpos)
            r = torch.cat([e[:, :1] - xpl[:, None, :], e[:, 1:] - EpCur[:, :-1]], 1)
        Zv = Z[:, :-1]
        ls = lse(Zv)
        ce = (ls[..., 0] - (Zv * oh[:, 1:]).sum(-1)).cpu().numpy()
        ent = float((ls[..., 0] - (Zv * (Zv - ls).exp()).sum(-1)).mean())
        y = torch.cat([hall0, ones(Bb)], -1)
        preds = [(y[:, :Tt - kh] @ P[f'D{j}']).cpu().numpy() for j, kh in HOD]
        newc = new_carry(Bb, d, K)
        newc['xpl'] = EpCur[:, -1].clone()
        for k in range(K):
            newc['H'][k] = cl['H'][k]; newc['D'][k] = cl['D'][k]
        newc['tn'], newc['td'], newc['rn'] = tn.t(), td.t(), rn.t()
    return dict(ce=ce, preds=preds, nks=np.stack(nks), ms=ms, ent=ent, cl=newc, hall0=hall0)


def evaluate(evals, dtau, cpos):
    out = {}
    d = P['E'].shape[1]
    for dom, arr in evals.items():
        if arr is None:
            continue
        Be, L = arr.shape
        cl = new_carry(Be, d, CK)
        nw = L // T
        ces, tgs, mm, r2, sc, lb, en = [], [], [], [], [], [], []
        nk = np.zeros((CK, Be))
        for w in range(L // T):
            ids = torch.tensor(arr[:, w * T:(w + 1) * T], device=DEV)
            o = run_live(ids, cl, dtau, cpos)
            cl = o['cl']
            if w < nw // 2:          # 前一半窗口：新流的迹从零积累，不计入读数
                continue
            ces.append(o['ce']); tgs.append(arr[:, w * T + 1:(w + 1) * T])
            nk += o['nks']; mm.append(o['ms']); en.append(o['ent'])
            for i, (j, kh) in enumerate(HOD):
                pr = o['preds'][i]
                tg = o['hall0'][:, kh:].cpu().numpy()
                r2.append((kh, 1.0 - float(((pr - tg) ** 2).mean() / ((tg - tg.mean((0, 1))) ** 2).mean())))
                if kh >= 2:
                    sc.append((kh, (pr * (P['E'][10].detach() - P['E'].detach().mean(0)).cpu().numpy()).sum(-1).reshape(-1)))
                    lb.append((kh, (arr[:, kh - 1:T - 1] == 10).reshape(-1)))
        ce = np.concatenate([c.reshape(-1) for c in ces]); tg = np.concatenate([t.reshape(-1) for t in tgs])
        out[dom] = {'ce_byte': float(ce.mean()), 'ce_cjk': cjk_ce(ce, tg), 'bytes': int(ce.size),
                    'r2': {str(k): round(v, 5) for k, v in r2},
                    'auc_nl': {str(k): round(auc(s, l), 4) for (k, s), (_, l) in zip(sc, lb)},
                    'exec_per_pred': float(nk.sum() / nk[0].sum()),
                    'exec_stream': [round(float(x), 4) for x in nk.sum(0) / (T * (nw - nw // 2))],
                    'exec_rows': [int(x) for x in nk.sum(1)],
                    'tr_stream': [[round(float(v), 4) for v in row] for row in cl['tn'].cpu().numpy() / cl['td'].clamp(min=1e-30).cpu().numpy()],
                    'macs_readout_per_pred': float(nk.sum() / nk[0].sum() * (2 * d * P['W10'].shape[1] + d * 256)),
                    'm': [round(float(x), 5) for x in np.mean(mm, 0)], 'ent': float(np.mean(en)), 'c_pos': cpos,
                    'baseline': eval_baselines(arr)}
    return out


# ---------------- 快照与续跑 ----------------
def _cp(x):
    return x.detach().cpu().clone()


def snapshot(path, carry, clock, ls, step, sched, pending):
    torch.save({'P': {n: _cp(t) for n, t in P.items()}, 'LAM0': LAM0,
                'carry': {k: ([_cp(x) for x in v] if isinstance(v, list) else _cp(v)) for k, v in carry.items()},
                'clock': clock, 'ls': {'buf': [bytes(b) for b in ls['buf']], 'st': ls['st']},
                'step': step, 'sched': sched, 'CFG': CFG, 'pending': pending}, path)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    ok = all(torch.equal(P[n].detach().cpu(), ck['P'][n]) for n in P) and \
        all(torch.equal(x.detach().cpu(), y) for k in carry for x, y in zip(carry[k], ck['carry'][k])) and \
        all(torch.equal(carry[k].detach().cpu(), ck['carry'][k]) for k in ('xpl', 'tn', 'td', 'rn'))
    return bool(ok)


def restore(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    for n, t in ck['P'].items():
        P[n] = t.to(DEV).requires_grad_(True)
    LAM0.update(ck['LAM0'])
    carry = {k: ([x.to(DEV) for x in v] if isinstance(v, list) else v.to(DEV)) for k, v in ck['carry'].items()}
    return ck, carry


def grad_vec(dev, ids_np, dtau):
    global DEV
    DEV = dev
    cache(ids_np.shape[0], ids_np.shape[1])
    gen = torch.Generator().manual_seed(3)
    seed_params(CFG['d'], CFG['m'], CFG['d0'], CK, gen)
    seed_clocks(CK, CFG['d'], 1e-4, gen)
    S = forward(torch.tensor(ids_np, device=DEV), new_carry(ids_np.shape[0], CFG['d'], CK), dtau, 0.01)
    names = [f'u{k}' for k in range(CK)] + [f'z{k}' for k in range(CK)] + [f'cbb{k}' for k in range(CK)] + \
        [f'prod{k}' for k in range(len(S['preds']))] + ['e_autograd', 'E']
    tg = [t['u'] for t in S['tk']] + [t['z'] for t in S['tk']] + [t['cbb'] for t in S['tk']] + S['preds'] + [S['e'], P['E']]
    g = torch.autograd.grad(S['L'], tg, retain_graph=True)
    out = {n: v.detach().cpu().numpy() for n, v in zip(names, g)}
    de = torch.zeros_like(S['e'])
    for k in range(CK):
        t = S['tk'][k]
        de = de + (g[k] * t['g']) @ P[f'Win{k}'].t() + (g[k] * t['rW'] * t['g'] * (1 - t['g'])) @ P[f'Wg{k}'][:CFG['d']].t()
    out['e'] = de.detach().cpu().numpy()
    return out, float(S['L'])


def main():
    global DEV, CK, T, B, LOG
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='正式'); ap.add_argument('--budget', type=float, default=6000)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--device', default='dml')
    ap.add_argument('--tiny', action='store_true'); ap.add_argument('--gradcheck', action='store_true')
    ap.add_argument('--steps', type=int, default=-1)
    ap.add_argument('--B', type=int, default=24); ap.add_argument('--T', type=int, default=256)
    ap.add_argument('--d', type=int, default=256); ap.add_argument('--m', type=int, default=256)
    ap.add_argument('--d0', type=int, default=64); ap.add_argument('--K', type=int, default=3)
    ap.add_argument('--eval_every', type=int, default=60); ap.add_argument('--snap_every', type=int, default=150)
    ap.add_argument('--probe_steps', type=int, default=40)
    a = ap.parse_args()
    if a.tiny:
        a.B, a.T, a.d, a.m, a.d0, a.K, a.eval_every, a.snap_every, a.probe_steps = 4, 32, 32, 32, 8, 3, 2, 5, 3
    CK, T, B = a.K, a.T, a.B
    LOG = os.path.join(HERE, f'train_{a.tag}.log')
    dml = __import__('torch_directml')
    DEV = torch.device('cpu') if a.device == 'cpu' else dml.device()
    CFG.clear(); CFG.update(dict(B=B, T=T, d=a.d, m=a.m, d0=a.d0, K=CK))
    lanes, evals, meta = build_corpus(B, 8, T, 6 if not a.tiny else 4, 1.0 if not a.tiny else 0.02)
    if a.gradcheck:
        ids_np = fetch(lanes, {'buf': [bytearray() for _ in range(B)], 'st': [{'pos': 0, 'cur': {}} for _ in range(B)]}, B, T, 'zh')
        g1, L1 = grad_vec(torch.device('cpu'), ids_np, 1e-4)
        g2, L2 = grad_vec(dml.device(), ids_np, 1e-4)
        rel = {n: float(np.max(np.abs(g1[n] - g2[n])) / (np.max(np.abs(g1[n])) + 1e-30)) for n in g1}
        log(type='gradcheck', L_cpu=L1, L_dml=L2, max_rel=max(rel.values()), rel=rel)
        print('gradcheck', L1, L2, max(rel.values()), flush=True)
        return
    gen = torch.Generator().manual_seed(3)
    ls = {'buf': [bytearray() for _ in range(B)], 'st': [{'pos': 0, 'cur': {}} for _ in range(B)]}
    cache(B, T)
    if a.resume:
        ck, carry = restore(os.path.join(HERE, '最新.pt'))
        ls = {'buf': [bytearray(b) for b in ck['ls']['buf']], 'st': ck['ls']['st']}
        step, sched, clock, ent_prev = ck['step'] + 1, ck['sched'], ck['clock'], ck['clock']['ent']
        log(type='resume', step=step, params=nparams())
    else:
        seed_params(a.d, a.m, a.d0, CK, gen)
        for k in range(CK):
            P[f'a{k}'] = torch.zeros(a.d, device=DEV).requires_grad_(True)
        ids0 = torch.tensor(fetch(lanes, ls, B, T, 'zh'), device=DEV)
        with torch.no_grad():
            t0 = time.perf_counter()
            forward(ids0, new_carry(B, a.d, CK), 1.0, 1.0)
            _ = torch.ones(1, device=DEV).cpu()
            warm = time.perf_counter() - t0
        dtau0 = warm / (B * T)
        seed_clocks(CK, a.d, dtau0, gen)
        measure_lam0()
        carry = new_carry(B, a.d, CK)
        step, sched = 0, None
        clock = {'sec': warm, 'ticks': B * T, 'ent': math.log(256), 'unitH': 1.0, 'unitR': 1.0}
        ent_prev = math.log(256)
        log(type='birth', dtau0=dtau0, warm_s=warm, params=nparams(), width_eff=width_eff(), lam0=LAM0, cfg=CFG, corpus=meta)
        snapshot(os.path.join(HERE, '出生.pt'), carry, clock, ls, -1, None, ids0.cpu().numpy())
        log(type='eval', step=-1, name='出生', ev=evaluate(evals, dtau0, ent_prev / ((CK + 1) * B * T)))
    t_start = time.perf_counter()
    nxt = None
    if a.resume and ck.get('pending') is not None:   # 已取出、尚未训练的窗口：续跑从它开始
        nxt = torch.tensor(ck['pending'], device=DEV)
    while True:
        dom = 'zh' if sched is None or step < sched['s1'] else ('code' if step < sched['s2'] else 'en')
        ids = nxt if nxt is not None else torch.tensor(fetch(lanes, ls, B, T, dom), device=DEV)
        nxt = torch.tensor(fetch(lanes, ls, B, T, dom), device=DEV)
        dtau = clock['sec'] / clock['ticks']
        cpos = ent_prev / ((CK + 1) * B * T)
        t0 = time.perf_counter()
        S, info = train_step(ids, nxt, carry, dtau, cpos)
        t_step = time.perf_counter() - t0
        clock['sec'] += t_step; clock['ticks'] += B * T; clock['ent'] = info['ent']
        carry = carry_from(S)
        ent_prev = info['ent']
        log(type='step', step=step, tokens=(step + 1) * B * T, dom=dom, dtau=dtau, step_s=t_step, tok_s=B * T / t_step,
            cpos=cpos, width_eff=width_eff(), params=nparams(), **info)
        if step % a.eval_every == 0:
            ev = evaluate(evals, dtau, cpos)
            log(type='eval', step=step, ev=ev)
            print(step, round(info['ce'], 4), round(info['alpha'], 6), {k: round(v['ce_byte'], 4) for k, v in ev.items()},
                  {k: round(v['exec_per_pred'], 3) for k, v in ev.items()}, flush=True)
        if sched is None and step + 1 >= a.probe_steps:
            sps = (step + 1) / (time.perf_counter() - t_start)
            total = int(a.budget * sps)
            sched = {'total': total, 's1': int(total * 0.5), 's2': int(total * 0.8), 'steps_per_sec': sps}
            log(type='schedule', **sched)
        if (step + 1) % a.snap_every == 0:
            log(type='snapshot', step=step, bytes_equal=snapshot(os.path.join(HERE, '最新.pt'), carry, clock, ls, step, sched, nxt.cpu().numpy()))
        if (sched is not None and step + 1 >= sched['total']) or (a.steps > 0 and step + 1 >= a.steps) \
                or time.perf_counter() - t_start > a.budget * 1.05:
            break
        step += 1
    ok = snapshot(os.path.join(HERE, '最新.pt'), carry, clock, ls, step, sched, nxt.cpu().numpy())
    log(type='eval', step=step, name='终点', ev=evaluate(evals, clock['sec'] / clock['ticks'], ent_prev / ((CK + 1) * B * T)))
    log(type='end', step=step, bytes_equal=ok, elapsed=time.perf_counter() - t_start, tokens=(step + 1) * B * T)
    print('end', step, flush=True)


if __name__ == '__main__':
    main()
