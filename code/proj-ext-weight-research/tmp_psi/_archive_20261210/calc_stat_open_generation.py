"""主线：统计层接进开放生成。键=life 前向 PKM 查询（带上下文），值=右邻词 emb，
读出 tied = read@emb.T。装进 life 一个 PKM 块，开放贪心生成验"说人话"。

不划区不手写坐标：半键=前向查询两随机正交半投影 kmeans（corpus 机制）。
先小语料(8M字)算验通路，再扩。CPU。
"""
import sys, json, time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"D:\研究\life")
from life.model.config import Config
from life.model.model import LifeModel
from life.model.memory import PKMemory
from life.model.lib import TorchLibrary
from life.model.vocab import BPEVocab
from life.model import vocab as V

torch.set_num_threads(4)
DEV = "cpu"
OUT = Path(r"C:\权重研究\reverse_35b\stat_open_generation.json")
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
D, TOP, CHAR_BUDGET, HALF = 512, 8192, 8_000_000, 64
NSUB = 1024
t0 = time.time()
vocab = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")

# ---- 统计 emb（PPMI+SVD）----
docs, chars = [], 0
with CORPUS.open(encoding="utf-8", errors="replace") as f:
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
print(f"emb {time.time()-t0:.0f}s", flush=True)

# ---- life 模型：emb=统计emb（tied读出锚），一个 PKM 块(5)装统计 ----
cfg = Config(vocab_size=vocab.size, d=D, heads=1, dk=D, dv=D, ffn=D, card_dim=D, chunk=8,
             window_max=128, pkm_layers=(5,), pkm_sub=NSUB, pkm_heads=1, pkm_k=8, pkm_dq=128, n_sink=1)
m = LifeModel(cfg, vocab.end_ids)
m.emb.weight.data = emb.clone()
# 其余块置零（GDN wo/wb/wg/conv 等），让残差=emb 直通，PKM 加统计增量
for li in [0, 1, 2, 4, 6]:
    g = m.blocks[li].mix
    g.wo.weight.data.zero_(); g.wb.weight.data.zero_()
    g.wb.bias = nn.Parameter(torch.full((1,), -10.0))
    g.wg.weight.data.zero_(); g.A_log.data = torch.full((1,), -10.0)
    g.conv.weight.data.zero_(); g.conv.weight.data[:, 0, -1] = 1.0
for blk in m.blocks:
    if hasattr(blk.ffn, "w3"): blk.ffn.w3.weight.data.zero_()
# A层(3,7)注意力置零（本步只验统计层）
for li in [3, 7]:
    sw = m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
m.fnorm.weight.data = torch.ones(D)
m.eval()

# ---- 捕获前向 PKM 查询作键：对每个 frequent 词，喂 [词] 捕获 pkm.lookup 的 q ----
pkm = m.blocks[5].ffn
# 先装 wq=两随机正交半投影（查询=emb 的半投影），k1/k2 待 kmeans
g = torch.Generator().manual_seed(0)
p0 = torch.linalg.qr(torch.randn(D, HALF, generator=g))[0].T
p1 = torch.linalg.qr(torch.randn(D, HALF, generator=g))[0].T
pkm.wq.weight.data = torch.cat([p0, p1], 0)
pkm.qn.weight.data = torch.ones(cfg.pkm_dq // 2)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data = torch.full((1,), 10.0)
pkm.w1.weight.data.zero_(); pkm.w1.bias = nn.Parameter(torch.full((D,), 3.0))
# w2 写回：读回值直接进残差（K区=全维，因统计值=全维emb）⇒ w2=I*silu(3)增益
gv = float(torch.nn.functional.silu(torch.tensor(3.0)))
import os
ALPHA = float(os.environ.get("ALPHA", "1"))
pkm.w2.weight.data = torch.eye(D) * ALPHA / gv
keys = emb[freq]
vals = emb[freq[best_right]]
with torch.no_grad():
    qq = pkm.qn(pkm.wq(keys).view(-1, 1, 2, cfg.pkm_dq // 2))
q1 = qq[:, 0, 0, :].numpy(); q2 = qq[:, 0, 1, :].numpy()
q1 /= np.linalg.norm(q1, axis=1, keepdims=True) + 1e-9
q2 /= np.linalg.norm(q2, axis=1, keepdims=True) + 1e-9


def kmeans(X, k, it=25):
    cc = X[np.random.default_rng(0).choice(len(X), k, replace=False)].copy()
    for _ in range(it):
        lab = (X @ cc.T).argmax(1)
        for c in range(k):
            mm = lab == c
            if mm.sum(): cc[c] = X[mm].mean(0)
        cc /= np.linalg.norm(cc, axis=1, keepdims=True) + 1e-9
    return (X @ cc.T).argmax(1), cc


r0, c0 = kmeans(q1, NSUB); r1, c1 = kmeans(q2, NSUB)
cell = r0 * NSUB + r1
Vt = np.zeros((NSUB * NSUB, D)); cnt = np.zeros(NSUB * NSUB)
kn = keys.numpy(); vn = vals.numpy()
for i in range(len(kn)):
    Vt[cell[i]] += vn[i]; cnt[cell[i]] += 1
cnt[cnt == 0] = 1; Vt /= cnt[:, None]
pkm.values[0].weight.data = torch.tensor(Vt, dtype=torch.float32)
pkm.k1.data = torch.tensor(c0[None], dtype=torch.float32)
pkm.k2.data = torch.tensor(c1[None], dtype=torch.float32)
print(f"PKM 装填 {time.time()-t0:.0f}s", flush=True)

# ---- 开放贪心生成：logits=fnorm(h)@emb.T ----
allowed = list(vocab.end_ids) + list(range(V.N_SPECIAL, vocab.size))


def gen(prefix, n=16):
    ids = vocab.encode(prefix)
    lib = TorchLibrary(D); ctx = m.new_ctx(1, [lib], identity=[[]]); ctx.write = False
    with torch.no_grad():
        lg = m(torch.tensor([ids]), ctx, window=128)["logits"][0, -1]
        out = []
        for _ in range(n):
            sel = torch.full_like(lg, float("-inf")); sel[allowed] = lg[allowed]
            t = int(sel.argmax())
            if t in vocab.end_ids: break
            out.append(t); lg = m(torch.tensor([[t]]), ctx, window=128)["logits"][0, -1]
    return vocab.decode(out)


samples = {p: gen(p) for p in ["今天天气", "我们一起去", "中国的首都是", "他说的话", "我喜欢"]}
for p, o in samples.items(): print(f"{p} → {o!r}", flush=True)
# bigram top1（held-out）作说人话指标
held = [i for i in tok[int(len(tok)*0.8):] if len(i) > 1]
pos = [(i[j], i[j+1]) for i in held for j in range(len(i)-1)]
written = {int(a): int(b) for a, b in zip(freq.tolist(), freq[best_right].tolist())}
cov = [(a, b) for a, b in pos if a in written]
cap = sum(1 for a, b in cov if written[a] == b) / max(len(cov), 1)
res = dict(samples=samples, bigram_top1_on_covered=cap, covered=len(cov),
           seconds=round(time.time()-t0, 1))
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("bigram top1", round(cap, 4), "saved", OUT, flush=True)