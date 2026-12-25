"""主线算验：统一 life emb 键空间，统计+知识两族关联进 PKM，取回率/碰撞/幅度/D4门控。

不划区、不手写坐标：半键=统一 emb 键的两个随机正交半投影 kmeans（corpus 已证机制）。
统计族 k=词emb, v=右邻词emb；知识族 k=read末词emb, v=write首词emb（同空间）。
D4：同键两值（续写vs问答）靠 PKM 多头房间门 wg(x) 输入依赖分放，验门能否学会分。
CPU 跑（不占 DML，子代理在用）。
"""
import sys, json, time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch

sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1
from life.model.memory import PKMemory
from life.model.vocab import BPEVocab

torch.set_num_threads(4)
DEV = "cpu"
OUT = Path(r"C:\权重研究\reverse_35b\unified_keyspace_calc.json")
ROOT = Path(r"C:\权重研究")
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
D, TOP, CHAR_BUDGET, HALF = 512, 8192, 8_000_000, 64   # 8M字子集算验（全量40M已证92.6%）
CFG = replace(S1, pkm_sub=1024, pkm_heads=2, pkm_k=8, pkm_dq=128)
N = CFG.pkm_sub
t0 = time.time()

vocab = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
# ---- 统计族：共现→PPMI→SVD emb（统一键空间=此 emb）----
docs, chars = [], 0
with CORPUS.open("r", encoding="utf-8", errors="replace") as f:
    for line in f:
        t = json.loads(line)["text"]; docs.append(t); chars += len(t)
        if chars >= CHAR_BUDGET: break
tok = [vocab.encode(t) for t in docs]
train = [i for i in tok if len(i) > 1]
flat = torch.tensor([t for i in train for t in i], dtype=torch.long)
uni = torch.zeros(vocab.size); uni.index_add_(0, flat, torch.ones(flat.numel()))
freq = torch.topk(uni, TOP).indices
slot = torch.full((vocab.size,), -1, dtype=torch.long); slot[freq] = torch.arange(TOP)
L, R = slot[flat[:-1]], slot[flat[1:]]
keep = (L >= 0) & (R >= 0)
cooc = torch.zeros(TOP * TOP); cooc.index_add_(0, L[keep] * TOP + R[keep], torch.ones(int(keep.sum())))
cooc = cooc.reshape(TOP, TOP)
tot, rs, cs = cooc.sum(), cooc.sum(1, keepdim=True), cooc.sum(0, keepdim=True)
ppmi = torch.clamp(torch.log(torch.clamp(cooc * tot / (rs * cs + 1e-9), min=1e-9)), min=0)
best_right = cooc.argmax(1)
torch.manual_seed(0)
om = torch.randn(TOP, D + 32); s = ppmi @ om
for _ in range(2): s = ppmi @ (ppmi.T @ s)
q, _ = torch.linalg.qr(s)
small = (q.T @ ppmi) @ (ppmi.T @ q)
ev, evec = np.linalg.eigh(small.numpy().astype(np.float64))
order = np.argsort(ev)[::-1][:D]; sing = np.sqrt(np.maximum(ev[order], 1e-12))
vec = (ppmi.T @ (q @ torch.tensor(evec[:, order], dtype=torch.float32))) / torch.tensor(sing, dtype=torch.float32)
emb = torch.zeros(vocab.size, D); emb[freq] = torch.nn.functional.normalize(vec, dim=1)
print(f"统计 emb 完成 {time.time()-t0:.0f}s", flush=True)

# ---- 知识族：complete_program read→write，键=统一emb[read末token]，值=统一emb[write首token] ----
prog = json.load(open(ROOT / "reverse_35b/complete_program.json", encoding="utf-8"))
kp, vp = [], []
for L_, exps in prog.items():
    for eid, e in exps.items():
        rids = []
        for t in e.get("read", []):
            if not t.startswith("[PAD"):
                ids = vocab.encode(t.strip())
                if ids: rids += ids
        wt = [t for t in e.get("write", []) if not t.startswith("[PAD")]
        if rids and wt:
            wids = vocab.encode(wt[0].strip())
            if wids and rids[-1] < vocab.size and wids[0] < vocab.size:
                kp.append(emb[rids[-1]].numpy()); vp.append(emb[wids[0]].numpy())
kp = np.stack(kp); vp = np.stack(vp)
print(f"知识对 {len(kp)}", flush=True)

# ---- 统一键空间 PKM：两族同 emb 键，半键随机正交投影 kmeans ----
ks = emb[freq].numpy(); vs = emb[freq[best_right]].numpy()
allk = np.concatenate([ks, kp]); allv = np.concatenate([vs, vp])
fam = np.concatenate([np.zeros(len(ks)), np.ones(len(kp))])  # 0统计 1知识（仅记账,不进权重）
g = torch.Generator().manual_seed(0)
p0 = torch.linalg.qr(torch.randn(D, HALF, generator=g))[0].T.numpy()
p1 = torch.linalg.qr(torch.randn(D, HALF, generator=g))[0].T.numpy()
p2 = torch.linalg.qr(torch.randn(D, HALF, generator=g))[0].T.numpy()
p3 = torch.linalg.qr(torch.randn(D, HALF, generator=g))[0].T.numpy()


def _norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


h0, h1 = _norm(allk @ p0.T), _norm(allk @ p1.T)


def kmeans(X, k, it=25):
    cc = X[np.random.default_rng(0).choice(len(X), k, replace=False)].copy()
    for _ in range(it):
        lab = (X @ cc.T).argmax(1)
        for c in range(k):
            mm = lab == c
            if mm.sum(): cc[c] = X[mm].mean(0)
        cc /= np.linalg.norm(cc, axis=1, keepdims=True) + 1e-9
    return (X @ cc.T).argmax(1), cc


r0, c0 = kmeans(h0, N); r1, c1 = kmeans(h1, N)
r2, c2 = kmeans(_norm(allk @ p2.T), N); r3, c3 = kmeans(_norm(allk @ p3.T), N)
cell = r0 * N + r1
coll = len(cell) - len(np.unique(cell))
print(f"统一格 碰撞 {coll}/{len(cell)}", flush=True)

# ---- 写值表 + 用 life PKM 自己的 lookup 读回 ----
cfg = CFG
pkm = PKMemory(cfg, None)
# 手工装：wq=两半投影, k1/k2=聚类中心, 值表=格平均
V = np.zeros((N * N, D)); cnt = np.zeros(N * N)
for i in range(len(allk)):
    V[cell[i]] += allv[i]; cnt[cell[i]] += 1
occ = int((cnt > 0).sum()); cnt[cnt == 0] = 1; V /= cnt[:, None]
import torch.nn as nn
pkm.values = [nn.Embedding(N * N, D)]
pkm.values[0].weight.data = torch.tensor(V, dtype=torch.float32)
pkm.wq.weight.data = torch.tensor(np.concatenate([p0, p1, p2, p3], 0), dtype=torch.float32)
pkm.k1.data = torch.tensor(np.stack([c0, c2]), dtype=torch.float32)
pkm.k2.data = torch.tensor(np.stack([c1, c3]), dtype=torch.float32)
pkm.qn.weight.data = torch.ones(cfg.pkm_dq // 2)
pkm.eval()
# 读回：lookup 取格→值→与目标余弦
q = torch.tensor(allk, dtype=torch.float32)
with torch.no_grad():
    idx, w, gg = pkm.lookup(q)
with torch.no_grad():
    read = (w[..., None] * pkm.values[0].weight[idx.reshape(-1)].reshape(len(allk), cfg.pkm_heads, cfg.pkm_k, D)).sum(2)
read = (gg[..., None] * read).sum(1).detach().numpy()
cos = (read * allv).sum(1) / (np.linalg.norm(read, axis=1) * np.linalg.norm(allv, axis=1) + 1e-9)
res = dict(n_stat=len(ks), n_know=len(kp), collisions=int(coll), occupied=occ,
           stat_cos_median=float(np.median(cos[fam == 0])), know_cos_median=float(np.median(cos[fam == 1])),
           stat_cos_mean=float(cos[fam == 0].mean()), know_cos_mean=float(cos[fam == 1].mean()),
           seconds=round(time.time() - t0, 1))
print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)

# ---- 分族变体：两个独立 PKM（各自值表），统计/知识不共格 ----
def build_pkm(keys, vals, seed):
    c = replace(CFG, pkm_heads=1)
    pk = PKMemory(c, None)
    gg_ = torch.Generator().manual_seed(seed)
    a0 = torch.linalg.qr(torch.randn(D, HALF, generator=gg_))[0].T.numpy()
    a1 = torch.linalg.qr(torch.randn(D, HALF, generator=gg_))[0].T.numpy()
    b0, b1 = _norm(keys @ a0.T), _norm(keys @ a1.T)
    ra, ca = kmeans(b0, N); rb, cb = kmeans(b1, N)
    ce = ra * N + rb
    Vv = np.zeros((N * N, D)); cc = np.zeros(N * N)
    for i in range(len(keys)):
        Vv[ce[i]] += vals[i]; cc[ce[i]] += 1
    oc = int((cc > 0).sum()); cc[cc == 0] = 1; Vv /= cc[:, None]
    pk.values = [nn.Embedding(N * N, D)]
    pk.values[0].weight.data = torch.tensor(Vv, dtype=torch.float32)
    pk.wq.weight.data = torch.tensor(np.concatenate([a0, a1], 0), dtype=torch.float32)
    pk.k1.data = torch.tensor(ca[None], dtype=torch.float32)
    pk.k2.data = torch.tensor(cb[None], dtype=torch.float32)
    pk.qn.weight.data = torch.ones(c.pkm_dq // 2)
    pk.eval()
    return pk, ce, oc

pk_s, ce_s, oc_s = build_pkm(ks, vs, 1)
pk_k, ce_k, oc_k = build_pkm(kp, vp, 2)
def readback(pk, keys, vals):
    with torch.no_grad():
        i_, w_, g_ = pk.lookup(torch.tensor(keys, dtype=torch.float32))
        rd = (w_[..., None] * pk.values[0].weight[i_.reshape(-1)].reshape(len(keys), 1, pk.k, D)).sum(2)
        rd = (g_[..., None] * rd).sum(1).numpy()
    cs = (rd * vals).sum(1) / (np.linalg.norm(rd, axis=1) * np.linalg.norm(vals, axis=1) + 1e-9)
    return cs
cs_s = readback(pk_s, ks, vs); cs_k = readback(pk_k, kp, vp)
res2 = dict(separate_families=True,
            stat_collisions=int(len(ce_s) - len(np.unique(ce_s))), stat_occupied=oc_s,
            know_collisions=int(len(ce_k) - len(np.unique(ce_k))), know_occupied=oc_k,
            stat_cos_median=float(np.median(cs_s)), stat_cos_mean=float(cs_s.mean()),
            know_cos_median=float(np.median(cs_k)), know_cos_mean=float(cs_k.mean()))
print(json.dumps(res2, ensure_ascii=False, indent=1), flush=True)
res.update(res2)
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(saved2, flush=True)
